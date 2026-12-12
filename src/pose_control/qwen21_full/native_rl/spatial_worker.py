"""Persistent, local SpatialReward-8B worker with a JSON-lines protocol."""

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

from PIL import Image

from ..native_v5.conditioning import verified
from ..native_v62.training.io import file_sha
from .spatial_reward import (
    DEFAULT_MODE, FACE_ID_HAND_MODE, FACE_PQ_PROMPT, FACE_SC_PROMPT, FUSION_MODES, HAND_CONTEXT_PROMPT, HAND_PQ_PROMPT,
    INTERACTION_PQ_PROMPT, MIN_VLM_HAND_DIAGONAL, PQ_PROMPT, REGIONAL_MODES, ROI_POLICY, SC_PROMPT, SCORE_VERSION,
    STRUCTURE_PROMPT, UPSTREAM, checked_crop, parse_region_response, parse_response, region_score, spatial_score,
)

RETRY_REMINDER = '\nReturn ONLY one valid JSON object matching the exact requested keys and ranges, with no extra prose.'


def ordered_results(rows, count, mode, *, region_ids=()):
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError('SpatialReward returned an incomplete candidate group')
    by_id = {}
    for row in rows:
        candidate = row.get('id') if isinstance(row, dict) else None
        if type(candidate) is not int or not 0 <= candidate < count or candidate in by_id:
            raise ValueError('SpatialReward returned an invalid or duplicate candidate ID')
        if mode in REGIONAL_MODES:
            by_id[candidate] = {'id': candidate, **region_score(row.get('regions'), region_ids, mode=mode)}
            if 'structure' in row:
                by_id[candidate]['structure'] = row['structure']
        else:
            by_id[candidate] = {'id': candidate, **spatial_score(row.get('sc'), row.get('pq'), mode),
                                'sc_evidence': row.get('sc_evidence', {}), 'pq_evidence': row.get('pq_evidence', {})}
    return [by_id[i] for i in range(count)]


def model_identity(model_path, mode=DEFAULT_MODE, *, structure_audit=False, dual_scale_hand=False,
                   interaction_crop=False):
    root = Path(model_path).resolve()
    index = json.loads((root / 'model.safetensors.index.json').read_text(encoding='utf8'))
    shards = set(index['weight_map'].values())
    if not shards or any(Path(name).name != name or not name.endswith('.safetensors') for name in shards):
        raise ValueError('SpatialReward requires a complete local safetensors index')
    required = {'config.json', 'model.safetensors.index.json', 'tokenizer.json', 'preprocessor_config.json'} | shards
    assets = {p.name for p in root.iterdir() if p.is_file() and p.suffix in ('.json', '.jinja', '.txt')}
    files = {name: file_sha(root / name) for name in sorted(required | assets)}
    regional = mode in REGIONAL_MODES
    if mode == FACE_ID_HAND_MODE:
        prompts = (FACE_SC_PROMPT, HAND_PQ_PROMPT)
    elif regional:
        prompts = (FACE_SC_PROMPT, FACE_PQ_PROMPT, HAND_PQ_PROMPT)
    else:
        prompts = (SC_PROMPT, PQ_PROMPT)
    if dual_scale_hand:
        prompts += (HAND_CONTEXT_PROMPT,)
    if interaction_crop:
        prompts += (INTERACTION_PQ_PROMPT,)
    if structure_audit:
        prompts += (STRUCTURE_PROMPT,)
    return {'model_path': str(root), 'files': files, 'upstream_code': UPSTREAM,
            'score_version': SCORE_VERSION if regional else 'spatialreward_native_v2',
            'roi_policy': ROI_POLICY if regional else None,
            'structure_audit': structure_audit,
            'dual_scale_hand': dual_scale_hand,
            'interaction_crop': interaction_crop,
            'template_sha256': sha256('\n'.join(prompts).encode('utf8')).hexdigest()}


class SpatialWorker:
    @classmethod
    def from_args(cls, args):
        return cls(args.spatial_model, python=args.spatial_python, device=args.spatial_device,
                   mode=args.spatial_mode, references=args.spatial_references, batch_size=args.spatial_batch_size,
                   max_pixels=args.spatial_max_pixels, timeout=args.spatial_timeout,
                   structure_audit=args.spatial_structure_audit,
                   dual_scale_hand=getattr(args, 'spatial_dual_scale_hand', False),
                   interaction_crop=getattr(args, 'spatial_interaction_crop', False),
                   min_hand_px=getattr(args, 'spatial_min_hand_px', MIN_VLM_HAND_DIAGONAL),
                   min_face_px=getattr(args, 'spatial_min_face_px', 0.),
                   parse_retries=getattr(args, 'spatial_parse_retries', 2))

    def __init__(self, model, *, python=None, device='cpu', mode=DEFAULT_MODE, references='rgb',
                 batch_size=2, max_pixels=262144, max_new_tokens=512, timeout=900, structure_audit=False,
                 dual_scale_hand=False, interaction_crop=False, min_hand_px=MIN_VLM_HAND_DIAGONAL,
                 min_face_px=0., parse_retries=2):
        if min(batch_size, max_pixels, max_new_tokens, timeout) < 1 or parse_retries < 0:
            raise ValueError('SpatialReward worker limits must be positive')
        if (structure_audit or dual_scale_hand or interaction_crop) and mode not in REGIONAL_MODES:
            raise ValueError('SpatialReward regional audits require face-hand or face-id-hand mode')
        self.model = Path(model).resolve()
        self.python = str(Path(python or sys.executable).absolute())
        self.device, self.mode, self.references = device, mode, references
        self.structure_audit = structure_audit
        self.dual_scale_hand = dual_scale_hand
        self.interaction_crop = interaction_crop
        self.min_hand_px = float(min_hand_px)
        self.min_face_px = float(min_face_px)
        self.parse_retries = int(parse_retries)
        self.batch_size, self.max_pixels, self.max_new_tokens, self.timeout = batch_size, max_pixels, max_new_tokens, timeout

    def __enter__(self):
        repo = Path(__file__).resolve().parents[4]
        env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')}
        env.setdefault('PYTHONNOUSERSITE', '1')
        command = [self.python, '-u', '-m', __name__, '--model', str(self.model),
                   '--device', self.device, '--batch-size', str(self.batch_size),
                   '--max-pixels', str(self.max_pixels), '--max-new-tokens', str(self.max_new_tokens),
                   '--mode', self.mode, '--parse-retries', str(self.parse_retries)]
        if self.structure_audit:
            command.append('--structure-audit')
        if self.dual_scale_hand:
            command.append('--dual-scale-hand')
        if self.interaction_crop:
            command.append('--interaction-crop')
        self.process = subprocess.Popen(command,
                                        cwd=repo, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.replies = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.identity = {**self._response('ready')['identity'], 'mode': self.mode, 'references': self.references,
                             'min_hand_px': self.min_hand_px, 'min_face_px': self.min_face_px,
                             'parse_retries': self.parse_retries}
        except Exception:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def _read(self):
        for line in self.process.stdout:
            self.replies.put(line)
        self.replies.put(None)

    def _response(self, status):
        try:
            line = self.replies.get(timeout=self.timeout)
        except Empty as exc:
            self.process.kill()
            raise RuntimeError(f'SpatialReward worker timed out waiting for {status}') from exc
        if line is None:
            raise RuntimeError('SpatialReward worker exited before replying; inspect worker stderr')
        result = json.loads(line)
        if result.get('status') != status:
            raise RuntimeError(f"SpatialReward worker failed: {result.get('error', 'unexpected reply')}")
        return result

    def score_group(self, target, candidates):
        regional = self.mode in REGIONAL_MODES
        if regional and target.region_plan is None:
            raise ValueError('SpatialReward face-hand mode requires a fixed region plan')
        regions = sorted(target.region_plan['target_rois']) if regional else []
        files = []
        for i, candidate in enumerate(candidates):
            path = Path(candidate['path'] if isinstance(candidate, dict) else candidate).resolve()
            digest = candidate['sha256'] if isinstance(candidate, dict) else file_sha(path)
            entry = {'id': i, 'path': str(path), 'sha256': digest, **target.candidate_canvas}
            if regional:
                rois = candidate.get('spatial_rois') if isinstance(candidate, dict) else None
                if not isinstance(rois, dict) or set(rois) - set(regions):
                    raise ValueError('SpatialReward requires detector ROIs for the fixed regions')
                entry['rois'] = {key: checked_crop(box, entry['crop']) for key, box in rois.items()}
                if self.dual_scale_hand:
                    ctx_rois = candidate.get('spatial_hand_context_rois') or {}
                    if not isinstance(ctx_rois, dict) or set(ctx_rois) - set(entry['rois']):
                        raise ValueError('SpatialReward hand context ROIs must belong to candidate hand ROIs')
                    entry['hand_context_rois'] = {key: checked_crop(box, entry['crop']) for key, box in ctx_rois.items()}
            files.append(entry)
        if not files:
            raise ValueError('SpatialReward requires a nonempty candidate group')
        request = {'instruction': target.instruction, 'references': target.references, 'candidates': files}
        if regional:
            request.update(region_ids=regions, face_references=target.face_references)
        try:
            self.process.stdin.write((json.dumps(request, allow_nan=False) + '\n').encode('utf8'))
            self.process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError('SpatialReward worker stopped before receiving the candidate group') from exc
        reply = self._response('ok')
        output = ordered_results(reply['results'], len(files), self.mode, region_ids=regions)
        retries = reply.get('parse_retries', 0)
        if regional:
            for row, file in zip(output, files, strict=True):
                if ('structure' in row) != self.structure_audit:
                    raise ValueError('SpatialReward structure audit differs from its configuration')
                if {key: region['crop'] for key, region in row['regions'].items() if 'crop' in region} != file['rois']:
                    raise ValueError('SpatialReward returned different candidate crops')
                if self.dual_scale_hand:
                    returned_ctx = {key: region['context_crop'] for key, region in row['regions'].items()
                                    if 'context_crop' in region}
                    if returned_ctx != file.get('hand_context_rois', {}):
                        raise ValueError('SpatialReward returned different hand context crops')
                if retries:
                    row['parse_retries'] = retries
        return output

    def __exit__(self, *_):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=2)
        self.process.stdout.close()


def _image(ref):
    from .rewards import rendered_rgb

    with Image.open(verified(ref)) as image:
        if image.size != tuple(ref['size']):
            raise ValueError('SpatialReward image differs from its bound Canvas size')
        if ref.get('crop'):
            image = image.crop(ref['crop'])
        return rendered_rgb(image)


class _Model:
    def __init__(self, args):
        import torch
        import transformers
        from qwen_vl_utils import process_vision_info

        self.identity = model_identity(
            args.model, args.mode, structure_audit=args.structure_audit,
            dual_scale_hand=getattr(args, 'dual_scale_hand', False),
            interaction_crop=getattr(args, 'interaction_crop', False),
        )
        self.device = torch.device(args.device)
        self.processor = transformers.AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        self.processor.tokenizer.padding_side = 'left'
        self.model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={'': str(self.device)}, local_files_only=True,
            use_safetensors=True, trust_remote_code=False).eval().requires_grad_(False)
        self.vision_info = process_vision_info
        self.args, self.torch = args, torch
        self.last_parse_retries = 0
        self.identity.update(python=sys.version, executable=sys.executable, environment=sys.prefix, torch=str(torch.__version__),
                             transformers=transformers.__version__, device=str(self.device), dtype='bfloat16',
                             qwen_vl_utils=metadata.version('qwen-vl-utils'),
                             batch_size=args.batch_size, max_pixels=args.max_pixels, max_new_tokens=args.max_new_tokens)

    def _decode_batch(self, images, prompt, *, max_pixels=None, max_new_tokens=None):
        messages = [[{'role': 'user', 'content': [
            *({'type': 'image', 'image': image, 'max_pixels': max_pixels or self.args.max_pixels} for image in group),
            {'type': 'text', 'text': prompt}]}] for group in images]
        texts = [self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
        inputs, _ = self.vision_info(messages)
        batch = self.processor(text=texts, images=inputs, padding=True, return_tensors='pt').to(self.device)
        tokens = max_new_tokens or self.args.max_new_tokens
        with self.torch.inference_mode():
            generated = self.model.generate(**batch, do_sample=False, max_new_tokens=tokens)
        text = self.processor.batch_decode(generated[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        if len(text) != len(images):
            raise ValueError('SpatialReward model returned an incomplete batch')
        return text

    def _predict(self, images, prompt, *, stream, max_pixels=None):
        parser = parse_region_response if stream == 'region' else lambda out: parse_response(out, stream=stream)
        text = self._decode_batch(images, prompt, max_pixels=max_pixels)
        retries_allowed = int(getattr(self.args, 'parse_retries', 2))
        parsed = []
        for group, out in zip(images, text, strict=True):
            try:
                parsed.append(parser(out))
                continue
            except ValueError as first_exc:
                last_exc = first_exc
            recovered = None
            for attempt in range(1, retries_allowed + 1):
                self.last_parse_retries = getattr(self, 'last_parse_retries', 0) + 1
                retry_prompt = prompt + RETRY_REMINDER
                extra_tokens = getattr(self.args, 'max_new_tokens', 512) + (128 if attempt >= 2 else 0)
                retry_out = self._decode_batch([group], retry_prompt, max_pixels=max_pixels,
                                               max_new_tokens=extra_tokens)[0]
                try:
                    recovered = parser(retry_out)
                    break
                except ValueError as retry_exc:
                    last_exc = retry_exc
            if recovered is None:
                raise last_exc
            parsed.append(recovered)
        return parsed

    def _score_regions(self, request):
        source = {key: _image(ref) for key, ref in request['face_references'].items()}
        results = []
        audits = []
        dual_scale = getattr(self.args, 'dual_scale_hand', False)
        jobs = {
            'sc': (FACE_SC_PROMPT, []),
            'face': (FACE_PQ_PROMPT, []),
            'hand': (HAND_PQ_PROMPT, []),
            'hand_context': (HAND_CONTEXT_PROMPT, []),
            'interaction': (INTERACTION_PQ_PROMPT, []),
        }
        for candidate in request['candidates']:
            row = dict.fromkeys(request['region_ids'])
            results.append({'id': candidate['id'], 'regions': row})
            image = _image({**candidate, 'crop': None})
            if getattr(self.args, 'structure_audit', False):
                audits.append([image.crop(candidate['crop'])])
            ctx_rois = candidate.get('hand_context_rois') or {}
            for key, box in candidate['rois'].items():
                if key not in row:
                    raise ValueError('Unexpected SpatialReward candidate ROI')
                crop = image.crop(checked_crop(box, candidate['crop']))
                region = row[key] = {'crop': box}
                if key in source:
                    jobs['sc'][1].append((region, [source[key], crop]))
                    if self.args.mode != FACE_ID_HAND_MODE:
                        jobs['face'][1].append((region, [crop]))
                elif key.endswith(':interaction'):
                    jobs['interaction'][1].append((region, [crop]))
                else:
                    jobs['hand'][1].append((region, [crop]))
                    if dual_scale and key in ctx_rois:
                        ctx_box = checked_crop(ctx_rois[key], candidate['crop'])
                        region['context_crop'] = ctx_box
                        jobs['hand_context'][1].append((region, [image.crop(ctx_box)]))
        for kind, (prompt, batches) in jobs.items():
            for offset in range(0, len(batches), self.args.batch_size):
                batch = batches[offset:offset + self.args.batch_size]
                scores = self._predict([images for _, images in batch], prompt, stream='region')
                field = 'sc' if kind == 'sc' else 'context_pq' if kind == 'hand_context' else 'pq'
                for (region, _), score in zip(batch, scores, strict=True):
                    region[field] = score
        for offset in range(0, len(audits), self.args.batch_size):
            images = audits[offset:offset + self.args.batch_size]
            scores = self._predict(images, STRUCTURE_PROMPT, stream='region', max_pixels=min(self.args.max_pixels, 65536))
            for row, score in zip(results[offset:offset + len(images)], scores, strict=True):
                row['structure'] = score
        return results

    def score(self, request):
        self.last_parse_retries = 0
        if self.args.mode in REGIONAL_MODES:
            return self._score_regions(request)
        refs = [_image(entry) for entry in request['references']]
        items = request['candidates']
        results = []
        for begin in range(0, len(items), self.args.batch_size):
            chunk = items[begin:begin + self.args.batch_size]
            edited = [_image(entry) for entry in chunk]
            sc = self._predict([refs + [image] for image in edited], SC_PROMPT + '\n' + request['instruction'], stream='sc')
            pq = self._predict([[image] for image in edited], PQ_PROMPT, stream='pq')
            results.extend({'id': row['id'], 'sc': a['score'], 'pq': b['score'],
                            'sc_evidence': a['evidence'], 'pq_evidence': b['evidence']}
                           for row, a, b in zip(chunk, sc, pq, strict=True))
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-pixels', type=int, default=262144)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--mode', choices=FUSION_MODES, default=DEFAULT_MODE)
    parser.add_argument('--structure-audit', action='store_true')
    parser.add_argument('--dual-scale-hand', action='store_true')
    parser.add_argument('--interaction-crop', action='store_true')
    parser.add_argument('--parse-retries', type=int, default=2)
    args = parser.parse_args()
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf8') as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(record):
            print(json.dumps(record, allow_nan=False), file=reply, flush=True)

        try:
            model = _Model(args)
            send({'status': 'ready', 'identity': model.identity})
            for line in sys.stdin.buffer:
                results = model.score(json.loads(line))
                send({'status': 'ok', 'results': results, 'parse_retries': model.last_parse_retries})
        except Exception as exc:
            send({'status': 'error', 'error': f'{type(exc).__name__}: {exc}'})
            raise


if __name__ == '__main__':
    main()
