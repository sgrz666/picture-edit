#!/usr/bin/env python3
"""Full-scale Q4_K_M hand-description writer for the XHS two-person RL dataset.

Production single-process rules (v2.1, hardened after 9,973-pair full audit):
- Server: --mmproj-offload -ngl 99 -c 8192 --parallel 1 -fa on --image-min-tokens 1024
          --no-context-shift --spec-type draft-mtp --spec-draft-n-max 2
          --reasoning off --reasoning-format deepseek --no-webui
- Request: unmodified shared instruction (NO negative-word system prompt),
           chat_template_kwargs={'enable_thinking': False}, stop=['\n'], max_tokens=340,
           repeat_penalty=1.05, adaptive retry temperatures [0.2, 0.35, 0.5, 0.65, 0.8]
- Hard rejection gates (auto-retry on hit):
  1. Strict + extended gender/age words == 0
  2. Inline thinking / self-doubt / meta-commentary / word-count echo == 0
  3. Non-ASCII CJK / Hangul / Kana characters == 0 (English only)
  4. Single paragraph, terminal sentence punctuation, balanced quotes, no truncation, no repetition
  5. Post-cleaning word count in [min_words, max_words] (default 50-240)
- Surgical boilerplate stripper: removes PE-I2I non-hand preservation tails,
  "Do not describe ..." leaked constraints, and on-screen subtitle/watermark preservation sentences.
- Target-image (target_rgb_path) deduplication cache + atomic writes + HTTP circuit breaker.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request

DATASET = Path('/data/shangguanrz/datasets/xiaohognshu(two-rl)')
JSONL = DATASET / 'pairs' / 'pairs.jsonl'
OUT_DIR = DATASET / 'q4km_prompts_v2'
RESULTS = OUT_DIR / 'results'
Q4_INSTRUCTION = Path('/data/shangguanrz/pic-edit-experiments/two/workflow-v2/prompts/q4km_hand_instruction.txt')
QWEN_TEMPLATE = Path('/data/shangguanrz/pic-edit-experiments/two/workflow-v2/prompts/qwen_template.txt')


def two_reference_template():
    """Keep the shared four-reference workflow file intact when producing RL prompts."""
    import sys
    for root in (Path(__file__).resolve().parents[2], Path('/home/shangguanrz/project/pic-edit')):
        if (root / 'src/pose_control/qwen21_semantic_rl/correspondence.py').is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            break
    from src.pose_control.qwen21_semantic_rl.correspondence import two_image_prompt
    return two_image_prompt(QWEN_TEMPLATE.read_text(encoding='utf-8'))

LLAMA_RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
Q4_MODEL_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')
Q4_GGUF = Q4_MODEL_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf'
Q4_MMPROJ = Q4_MODEL_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf'

MODEL_TAG = 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M'
INFERENCE_MODE = 'q4km_opt_gpu_mmproj_1024_nothink_stop_p1_v22_geom'
GEOM_CHECK_VERSION = 'sdpose_geom_v22'
RETRY_TEMPS = [0.2, 0.35, 0.5, 0.65, 0.8]

try:
    import sys as _sys
    for _cand in (
        Path(__file__).resolve().parent,
        Path('/home/shangguanrz/project/pic-edit/scripts/audit'),
    ):
        if _cand.is_dir() and str(_cand) not in _sys.path:
            _sys.path.insert(0, str(_cand))
    import sdpose_prompt_geom_audit as geom_audit
except Exception:
    geom_audit = None

# Extended zero-tolerance gender/age word gate
GENDER_RE = re.compile(
    r'\b(he|she|his|her|him|himself|herself|man|woman|men|women|male|female|'
    r'older|younger|gentleman|lady|boy|girl|guy|guys|masculine|feminine|'
    r'husband|wife|boyfriend|girlfriend)\b',
    re.I,
)

# Inline thinking / self-doubt / meta-commentary / instruction-echo gate
THINK_LEAK_RE = re.compile(
    r'('
    r'\bwait\b|'
    r'\blet\s+me\b|'
    r'\bre-?examine\b|'
    r'\bre-?check\b|'
    r'\bre-?derive\b|'
    r'\blook(?:ing)?\s+(?:again|closely|carefully)\b|'
    r'\bactually,|'
    r'\bword\s+counts?\b|'
    r'\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)|'
    r'\bfinal\s+paragraph\b|'
    r'</?think>|'
    r'\bdraft\s+versions?\b|'
    r'\bi\s+(?:will|should|need\s+to)\b|'
    r'\bmust\s+be\s+english\s+only\b|'
    r'\bthe\s+output\s+must\s+contain\s+only\b|'
    r'\bthe\s+entire\s+response\s+is\b|'
    r'\bkeep\s+it\s+concise\b|'
    r'\bno\s+forbidden\s+words\b|'
    r'\bno\s+gendered\s+pronouns\b|'
    r'\bfocus\s+on\s+the\s+hands:|'
    r'\bdescribe\s+only\s+the\s+hands?\b|'
    r'\bkeep\s+the\s+description\s+limited\b|'
    r'\bkeep\s+focus\s+on\s+hands\s+only\b|'
    r'\bso\s+nothing\s+to\s+describe\b|'
    r'\bbut\s+the\s+instruction\s+says\b|'
    r'\?\s*$|\?\s+[A-Z]'
    r')',
    re.I,
)

# CJK / Korean Hangul / Japanese Kana characters (must not appear in English image prompts)
NON_EN_SCRIPT_RE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af\u3040-\u30ff]')

HAND_WORD_RE = re.compile(
    r'\b(hand|hands|finger|fingers|palm|palms|wrist|wrists|thumb|thumbs|'
    r'grip|gripping|clasp|clasped|fist|salut\w*|heart|knuckle\w*|fingertip\w*)\b',
    re.I,
)

# Standalone PE-I2I non-hand boilerplate sentences
# Each tuple: (compiled_regex, bypass_hand_word_guard)
BOILERPLATE_SENT_RULES: list[tuple[re.Pattern[str], bool]] = [
    # Leaked prompt instruction: "Do not describe faces, clothing, ... beyond the local spatial relationships around the hands."
    (re.compile(r'^Do\s+not\s+(?:describe|mention|include)\b.*$', re.I), True),
    # "Keep every/all other element(s)/region(s)/body... unchanged" (handles em-dash lists too)
    (re.compile(r'^(?:Keep|Leave)\s+(?:all|every)\s+(?:other|non-hand|remaining)\b.*\b(?:unchanged|identical|the\s+same|intact|as\s+in\s+the\s+input|exactly\s+as)\b\.?$', re.I), True),
    (re.compile(r'^Keep\s+(?:the\s+)?exact\s+(?:crop|cropping|zoom|framing|camera|composition|aspect\s+ratio|lighting|background|original)\b.*$', re.I), True),
    (re.compile(r'^Keep\s+unchanged\.?$', re.I), True),
    # "Preserve every/all other body region/element/facial..."
    (re.compile(r'^Preserve\s+(?:all|every)\s+(?:other|non-hand)\b.*$', re.I), True),
    (re.compile(r'^Preserve\s+(?:all|every|the)\s+(?:facial|face|body|garment|clothing|hair|background|scene|element|region|feature|identity|lighting|composition|exact\s+crop)\b.*$', re.I), False),
    # "Do not alter/change/modify any other element / clothing / faces / background..."
    (re.compile(r'^Do\s+not\s+(?:alter|change|modify|edit|touch|affect)\s+(?:any\s+)?(?:other|non-hand|clothing|faces?|garments?|background|scene|element|part|body|region)\b.*$', re.I), True),
    (re.compile(r'^Do\s+not\s+(?:alter|change|modify)\.?$', re.I), True),
    # "Only the (described) hand poses may differ..."
    (re.compile(r'^Only\s+the\s+(?:described\s+)?hand\s+poses?\b.*\bdiffer\b.*$', re.I), True),
    (re.compile(r'^Nothing\s+else\b.*\b(?:change|altered|modified|differ)\b.*$', re.I), True),
    (re.compile(r'^All\s+(?:other|remaining)\s+(?:body\s+(?:parts?|regions?)|limbs?|elements?|aspects?|details?|features?)\b.*\b(?:remain\s+unchanged|unchanged|identical|stay\s+.*?(?:input|original|current\s+positions?))\b\.?$', re.I), True),
    (re.compile(r'^Maintain\s+(?:the\s+)?(?:exact|original|same)\s+(?:background|lighting|clothing|identity|face|crop|composition|scene|framing)\b.*$', re.I), False),
    # On-screen text / subtitle / caption / watermark preservation sentences (must NEVER enter image-gen prompt!)
    (re.compile(r'^(?:The\s+)?(?:bottom\s+|top\s+|on-screen\s+|on-image\s+|overlaid\s+|floating\s+|white\s+)?(?:caption|subtitle|text|watermark|overlay|logo)s?\b.*\b(?:remains?\s+(?:unchanged|visible|intact|exactly)|unchanged|as\s+(?:it|they)\s+appears?|exactly\s+as\s+in\s+the\s+input)\b.*$', re.I), True),
    (re.compile(r'^(?:Keep|Leave|Preserve)\s+(?:the\s+)?(?:on-screen|on-image|overlaid|bottom|top)?\s*(?:text|subtitle|caption|watermark|overlay)s?\b.*$', re.I), True),
    (re.compile(r'^["“][^"”]{1,24}["”]\s+(?:["“][^"”]{1,24}["”]\s+)?(?:text\s+)?overlays?\s+remain\s+unchanged\.?$', re.I), True),
    # Degenerate trailing word-count or format echoes
    (re.compile(r'^\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)\.?$', re.I), True),
    (re.compile(r'^The\s+(?:output\s+must\s+contain\s+only|entire\s+response\s+is)\b.*$', re.I), True),
]

# Trailing non-hand boilerplate clauses tacked onto the end of an otherwise valid hand sentence
TRAILING_CLAUSE_RES = [
    re.compile(r'[,;—–-]\s*(?:and\s+|while\s+)?(?:leave|leaving|keep|keeping|preserve|preserving)\s+(?:all|every)\s+(?:other|non-hand)\s+[^.]*?\b(?:unchanged|identical|intact|as\s+in\s+the\s+input(?:\s+image)?)\.?$', re.I),
    re.compile(r'[,;—–-]\s*(?:and\s+|while\s+)?(?:all|every)\s+(?:other|remaining)\s+(?:body\s+(?:parts?|regions?)|limbs?|faces?|clothing|garments?|elements?|regions?|[^.]*?background)[^.]*?\b(?:remain\s+unchanged|stay\s+exactly\s+as\s+in\s+the\s+input(?:\s+image)?|stay\s+in\s+their\s+current\s+positions?)\.?$', re.I),
    re.compile(r',?\s+and\s+render\s+only\s+the\s+hands\s+and\s+their\s+immediate\s+contact\s+regions?\s+without\s+altering\s+any\s+other\s+part\s+of\s+the\s+(?:scene|image)\.?$', re.I),
    re.compile(r',?\s+without\s+altering\s+(?:any\s+)?other\s+(?:parts?|elements?|regions?)\s+of\s+the\s+(?:scene|image)\.?$', re.I),
    re.compile(r'\s*\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)\s*$', re.I),
]

OPENING_PREFIX_RE = re.compile(r'^(?:Focus\s+on\s+the\s+hands\s*:\s*)', re.I)


def http_json(url, payload=None, timeout=180, api_key='', max_net_retries=3):
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    if api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    last_err = None
    for net_try in range(max_net_retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = e
            if net_try + 1 < max_net_retries:
                time.sleep(2.0 * (net_try + 1))
    raise last_err


def image_part(path: Path) -> dict:
    ext = path.suffix.lower().lstrip('.') or 'jpg'
    mime = 'jpeg' if ext in ('jpg', 'jpeg') else ext
    b64 = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': f'data:image/{mime};base64,{b64}'}}


def extract_plain(content: str) -> str:
    s = (content or '').strip()
    if s.startswith('{'):
        try:
            obj = json.loads(s)
            for k in ('output', 'rewritten_prompt', 'description', 'hand_description'):
                if isinstance(obj.get(k), str):
                    s = obj[k].strip()
                    break
            else:
                first = next(iter(obj))
                s = obj[first].strip() if isinstance(obj[first], str) else first.strip()
        except (ValueError, TypeError, StopIteration):
            s = s.strip('{}').strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    s = OPENING_PREFIX_RE.sub('', s)
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    s = re.sub(r'[ \t]+', ' ', s).strip()
    return s


def strip_boilerplate(text: str) -> tuple[str, bool]:
    """Surgically remove PE-I2I non-hand boilerplate, leaked negative constraints, and subtitle preservation."""
    if not text:
        return text, False
    original = text
    # First strip any trailing "(68 words)" before sentence splitting
    work = re.sub(r'\s*\(\s*\d+(?:\s*[-–]\s*\d+)?\s*words?\s*\)\s*$', '', text.strip())
    sents = re.split(r'(?<=[.!?])\s+', work.strip())
    kept: list[str] = []
    stripped = (work != original)

    for s in sents:
        st = s.strip()
        if not st:
            continue
        is_bp = False
        for pat, bypass_guard in BOILERPLATE_SENT_RULES:
            if pat.match(st):
                if bypass_guard or not HAND_WORD_RE.search(st):
                    is_bp = True
                    break
        if is_bp:
            stripped = True
            continue
        cleaned = st
        for cpat in TRAILING_CLAUSE_RES:
            new_c = cpat.sub('.', cleaned)
            if new_c != cleaned:
                cleaned = re.sub(r'\.\.+', '.', new_c).strip()
                stripped = True
        if cleaned and cleaned != '.':
            kept.append(cleaned)

    out = ' '.join(kept).strip()
    out = re.sub(r'\s+([.,;!?])', r'\1', out)
    out = re.sub(r'\.\.+', '.', out)
    return out, (stripped or out != original)


def has_ngram_repetition(text: str, n: int = 8, max_count: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n * max_count:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        ng = tuple(words[i:i + n])
        c = counts.get(ng, 0) + 1
        if c >= max_count:
            return True
        counts[ng] = c
    return False


def validate_description(
    cleaned: str,
    finish_reason: str = 'stop',
    min_words: int = 50,
    max_words: int = 240,
) -> tuple[list[str], list[str]]:
    """Return (rejection_reasons, gender_hits). Empty rejection_reasons == accepted."""
    wc = len(cleaned.split())
    gh = GENDER_RE.findall(cleaned)
    reasons: list[str] = []
    if not (min_words <= wc <= max_words):
        reasons.append(f'words={wc}')
    if '\n' in cleaned:
        reasons.append('multiline')
    if gh:
        reasons.append(f'gender={len(gh)}')
    if THINK_LEAK_RE.search(cleaned):
        reasons.append('think_leak')
    if NON_EN_SCRIPT_RE.search(cleaned):
        reasons.append('non_en_script')
    if not cleaned.endswith(('.', '!', '?')):
        reasons.append('no_terminal_punct')
    if cleaned.count('"') % 2 == 1:
        reasons.append('unbalanced_quotes')
    if finish_reason == 'length' and not cleaned.endswith(('.', '!', '?')):
        reasons.append('truncated')
    if has_ngram_repetition(cleaned):
        reasons.append('repetition')
    return reasons, gh


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def pick_free_port(start=18970):
    import socket
    for p in range(start, start + 40):
        with socket.socket() as s:
            try:
                s.bind(('127.0.0.1', p))
                return p
            except OSError:
                continue
    raise RuntimeError('no free port')


def start_server(port: int, log_path: Path, gpu: int):
    server_bin = LLAMA_RUNTIME / 'llama-b11617' / 'llama-server'
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['LD_LIBRARY_PATH'] = ':'.join([
        str(LLAMA_RUNTIME / 'llama-b11617'),
        str(LLAMA_RUNTIME / 'cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64'),
        env.get('LD_LIBRARY_PATH', ''),
    ])
    cmd = [
        str(server_bin),
        '-m', str(Q4_GGUF),
        '--mmproj', str(Q4_MMPROJ),
        '--mmproj-offload',
        '-ngl', '99',
        '-c', '8192',
        '--parallel', '1',
        '-fa', 'on',
        '--image-min-tokens', '1024',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--no-context-shift',
        '--spec-type', 'draft-mtp',
        '--spec-draft-n-max', '2',
        '--reasoning', 'off',
        '--reasoning-format', 'deepseek',
        '--no-webui',
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open('w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.perf_counter()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited early: {log_path.read_text(errors="replace")[-1500:]}')
        try:
            if http_json(f'http://127.0.0.1:{port}/health', timeout=5, max_net_retries=1).get('status') == 'ok':
                break
        except (OSError, urllib.error.URLError):
            pass
        if time.perf_counter() - t0 > 900:
            raise TimeoutError('server health timeout')
        time.sleep(1.0)
    print(f'Q4KM_SERVER_READY port={port} gpu={gpu} load_seconds={time.perf_counter()-t0:.1f}', flush=True)
    return proc, log


def preload_target_cache(results_dir: Path, min_words: int = 50, max_words: int = 240) -> dict[str, tuple[str, str, str]]:
    """Scan existing validated Q4_K_M outputs -> {target_rgb_path: (desc, source_pair_id, target_sha)}."""
    cache: dict[str, tuple[str, str, str]] = {}
    if not results_dir.is_dir():
        return cache
    for d in sorted(results_dir.iterdir()):
        pdir = d / 'prompt'
        gp = pdir / 'generation_prompt.txt'
        hd = pdir / 'hand_description.txt'
        mf = pdir / 'prompt_meta.json'
        if not (gp.is_file() and hd.is_file() and mf.is_file()):
            continue
        try:
            meta = json.loads(mf.read_text(encoding='utf-8'))
        except Exception:
            continue
        tpath = meta.get('target_rgb_path')
        if not tpath or tpath in cache:
            continue
        model_name = meta.get('model', '')
        if '4b' in model_name.lower():
            continue
        if not model_name:
            atts = meta.get('attempts') or []
            last_s = atts[-1].get('seconds', 999) if atts else 999
            if last_s < 5.0 and meta.get('hand_description_words', 0) < 95:
                continue
        desc = hd.read_text(encoding='utf-8').strip()
        reasons, _ = validate_description(desc, finish_reason='stop', min_words=min_words, max_words=max_words)
        if not reasons:
            src_pid = meta.get('reused_from_pair_id') or meta.get('pair_id') or d.name
            cache[tpath] = (desc, src_pid, meta.get('target_sha256', ''))
    return cache


def write_pair_artifacts(
    pdir: Path,
    rec: dict,
    b_path: Path,
    desc: str,
    template: str,
    instr_sha: str,
    tmpl_sha: str,
    attempts: list[dict],
    raw_words: int,
    boilerplate_stripped: bool,
    reused_from: str | None = None,
    cached_target_sha: str = '',
    geom_meta: dict | None = None,
) -> None:
    prompt = template.replace('{hand_interaction_description}', desc)
    t_sha = cached_target_sha or hashlib.sha256(b_path.read_bytes()).hexdigest()
    atomic_write(pdir / 'hand_description.txt', desc + '\n')
    atomic_write(pdir / 'generation_prompt.txt', prompt + '\n')
    meta = {
        'pair_id': rec.get('pair_id'),
        'note_id': rec.get('note_id'),
        'source_tag': rec.get('source_tag'),
        'model': MODEL_TAG,
        'inference_mode': INFERENCE_MODE,
        'target_rgb_path': str(b_path),
        'target_sha256': t_sha,
        'q4km_instruction_sha256': instr_sha,
        'qwen_template_sha256': tmpl_sha,
        'raw_words': raw_words,
        'boilerplate_stripped': boilerplate_stripped,
        'hand_description_words': len(desc.split()),
        'prompt_words': len(prompt.split()),
        'prompt_sha256': hashlib.sha256((prompt + '\n').encode('utf-8')).hexdigest(),
        'cache_hit': reused_from is not None,
        'reused_from_pair_id': reused_from,
        'attempts': attempts,
    }
    if geom_meta:
        meta.update(geom_meta)
    atomic_write(pdir / 'prompt_meta.json', json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    stale_fail = pdir / 'FAILED.txt'
    if stale_fail.is_file():
        stale_fail.unlink()


def infer_single_target(
    port: int,
    b_path: Path,
    instruction: str,
    api_key: str,
    retries: int,
    max_tokens: int,
    min_words: int,
    max_words: int,
    log_prefix: str = '',
    pose_facts: dict | None = None,
    reject_medium_geom: bool = False,
) -> tuple[str | None, int, bool, list[dict], bool]:
    """Run up to `retries` attempts on one image with optional SDPose geometric consistency gate.
    On geometric conflict, subsequent retries automatically inject factual SDPose geometric anchors
    and omit low-evidence/occluded hand details.
    Returns (desc, raw_wc, bp_stripped, attempts, hit_http_err).
    """
    img_obj = image_part(b_path)
    attempts: list[dict] = []
    any_http_err = False
    active_anchor: str | None = None
    for attempt in range(retries):
        temp = RETRY_TEMPS[min(attempt, len(RETRY_TEMPS) - 1)]
        prompt_text = instruction if active_anchor is None else (instruction + '\n\n' + active_anchor)
        payload = {
            'messages': [{'role': 'user', 'content': [
                img_obj, {'type': 'text', 'text': prompt_text},
            ]}],
            'seed': 42 + attempt,
            'temperature': temp,
            'top_p': 0.9,
            'top_k': 20,
            'min_p': 0.0,
            'presence_penalty': 0.0,
            'repeat_penalty': 1.05,
            'max_tokens': max_tokens,
            'stop': ['\n'],
            'chat_template_kwargs': {'enable_thinking': False},
        }
        t0 = time.perf_counter()
        try:
            body = http_json(
                f'http://127.0.0.1:{port}/v1/chat/completions',
                payload,
                timeout=180,
                api_key=api_key,
            )
        except Exception as e:
            elapsed = time.perf_counter() - t0
            any_http_err = True
            attempts.append({
                'attempt': attempt + 1, 'seed': 42 + attempt, 'temp': temp,
                'seconds': round(elapsed, 2), 'status': 'http_error', 'error': str(e),
            })
            print(f'{log_prefix} try={attempt+1} HTTP_ERROR {e}', flush=True)
            time.sleep(3.0)
            continue

        any_http_err = False
        elapsed = time.perf_counter() - t0
        choice = body['choices'][0]
        fin = choice.get('finish_reason', '')
        content = (choice['message'].get('content') or '').strip()
        plain = extract_plain(content)
        raw_wc = len(plain.split())
        cleaned, bp_stripped = strip_boilerplate(plain)
        wc = len(cleaned.split())
        reasons, gh = validate_description(cleaned, finish_reason=fin, min_words=min_words, max_words=max_words)
        geom_status = 'no_geometry'
        if pose_facts is not None and geom_audit is not None:
            geom_res = geom_audit.check_prompt_geometry(cleaned, pose_facts)
            geom_status = geom_res['status']
            geom_rejs = [f"geom_high:{c['code']}" for c in geom_res['conflicts'] if c['severity'] == 'HIGH']
            if reject_medium_geom:
                geom_rejs.extend([f"geom_med:{c['code']}" for c in geom_res['conflicts'] if c['severity'] == 'MEDIUM'])
            if geom_rejs:
                reasons.extend(geom_rejs)
                active_anchor = geom_audit.build_geometry_anchor_block(pose_facts, prior_conflicts=geom_res['conflicts'])

        status = 'accepted' if not reasons else 'rejected:' + ','.join(reasons)
        attempts.append({
            'attempt': attempt + 1,
            'seed': 42 + attempt,
            'temp': temp,
            'geom_anchored': active_anchor is not None,
            'geom_status': geom_status,
            'seconds': round(elapsed, 2),
            'finish_reason': fin,
            'raw_words': raw_wc,
            'words': wc,
            'boilerplate_stripped': bp_stripped,
            'gender_hits': gh,
            'status': status,
        })
        print(
            f'{log_prefix} try={attempt+1} t={temp} rw={raw_wc}->w={wc} '
            f'bp={int(bp_stripped)} g={len(gh)} geom={geom_status} fin={fin} {status} {elapsed:.2f}s',
            flush=True,
        )
        if status == 'accepted':
            return cleaned, raw_wc, bp_stripped, attempts, False
    return None, 0, False, attempts, any_http_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='0 = all')
    ap.add_argument('--start', type=int, default=0, help='start index (0-based)')
    ap.add_argument('--port', type=int, default=0, help='reuse existing server; 0=start own')
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--retries', type=int, default=5)
    ap.add_argument('--min-words', type=int, default=50)
    ap.add_argument('--max-words', type=int, default=240)
    ap.add_argument('--max-tokens', type=int, default=340)
    ap.add_argument('--no-dedup', action='store_true', help='disable target_rgb_path dedup cache')
    ap.add_argument('--no-geom-check', action='store_true', help='disable SDPose geometric consistency gate')
    ap.add_argument('--reject-med-geom', action='store_true', help='also reject MEDIUM geometric conflicts')
    ap.add_argument('--api-key-file', type=str, default='', help='bearer key file if server requires auth')
    args = ap.parse_args()

    api_key = Path(args.api_key_file).read_text(encoding='utf-8').strip() if args.api_key_file else ''
    instruction = Q4_INSTRUCTION.read_text(encoding='utf-8').strip()
    template = two_reference_template()
    if '{hand_interaction_description}' not in template:
        raise ValueError('template missing placeholder')
    instr_sha = hashlib.sha256((instruction + '\n').encode('utf-8')).hexdigest()
    tmpl_sha = hashlib.sha256((template + '\n').encode('utf-8')).hexdigest()

    records = []
    with JSONL.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    total = len(records)
    end = total if args.limit == 0 else min(args.start + args.limit, total)
    subset = records[args.start:end]
    unique_in_subset = len({r.get('target_rgb_path') for r in subset})
    print(
        f'DATASET pairs={total} range=[{args.start},{end}) subset={len(subset)} '
        f'unique_targets={unique_in_subset} words=[{args.min_words},{args.max_words}] mode={INFERENCE_MODE}',
        flush=True,
    )

    target_cache = {} if args.no_dedup else preload_target_cache(RESULTS, args.min_words, args.max_words)
    print(f'PRELOADED_TARGET_CACHE entries={len(target_cache)}', flush=True)

    kp_by_rgb = {}
    kp_fallback_dir = Path('/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry/skeleton/sdpose_2d_kp')
    if not args.no_geom_check and geom_audit is not None:
        kp_by_rgb = geom_audit._build_kp_map(DATASET)
        print(f'SDPOSE_GEOM_GATE enabled kp_index_entries={len(kp_by_rgb)}', flush=True)

    port = args.port
    proc = log = None
    if port == 0:
        port = pick_free_port()
        proc, log = start_server(port, OUT_DIR / 'logs' / 'llama_server.log', args.gpu)
    try:
        health = http_json(f'http://127.0.0.1:{port}/health', timeout=10)
        print(f'Q4KM_SERVER port={port} health={health}', flush=True)

        ok_new = ok_cached = skipped = failed = 0
        consec_http_errors = 0
        infer_sec_sum = 0.0
        t_run0 = time.perf_counter()

        for idx, rec in enumerate(subset, start=args.start + 1):
            pid = rec.get('pair_id') or f'idx_{idx}'
            b_path = Path(rec['target_rgb_path'])
            tkey = str(b_path)
            pdir = RESULTS / pid / 'prompt'
            pdir.mkdir(parents=True, exist_ok=True)
            prompt_path = pdir / 'generation_prompt.txt'
            if prompt_path.is_file():
                skipped += 1
                continue
            if not b_path.is_file():
                atomic_write(pdir / 'FAILED.txt', f'missing target image: {b_path}\n')
                failed += 1
                print(f'[{idx}/{total}] FAIL {pid} missing image', flush=True)
                continue

            if not args.no_dedup and tkey in target_cache:
                c_desc, c_src_pid, c_tsha = target_cache[tkey]
                write_pair_artifacts(
                    pdir, rec, b_path, c_desc, template, instr_sha, tmpl_sha,
                    attempts=[], raw_words=len(c_desc.split()), boilerplate_stripped=False,
                    reused_from=c_src_pid, cached_target_sha=c_tsha,
                )
                ok_cached += 1
                continue

            pose_facts = None
            kpp = None
            if not args.no_geom_check and geom_audit is not None:
                kpp = geom_audit.resolve_kp_path(tkey, kp_by_rgb, kp_fallback_dir)
                if kpp is not None and kpp.is_file():
                    try:
                        pose_facts = geom_audit.extract_pose_facts(json.loads(kpp.read_text(encoding='utf-8')))
                    except Exception:
                        pose_facts = None

            desc, raw_wc, bp_stripped, attempts, had_http_err = infer_single_target(
                port=port, b_path=b_path, instruction=instruction, api_key=api_key,
                retries=args.retries, max_tokens=args.max_tokens,
                min_words=args.min_words, max_words=args.max_words,
                log_prefix=f'[{idx}/{total}] {pid}',
                pose_facts=pose_facts,
                reject_medium_geom=args.reject_med_geom,
            )
            if had_http_err:
                consec_http_errors += 1
                if consec_http_errors >= 10:
                    raise RuntimeError(f'aborting after {consec_http_errors} consecutive HTTP errors')
            else:
                consec_http_errors = 0

            if desc is None:
                atomic_write(pdir / 'FAILED.txt', json.dumps(attempts, ensure_ascii=False, indent=2) + '\n')
                failed += 1
                print(f'[{idx}/{total}] FAIL {pid}', flush=True)
                continue

            t_sha = hashlib.sha256(b_path.read_bytes()).hexdigest()
            geom_meta = {
                'geom_check_version': GEOM_CHECK_VERSION,
                'geom_status': attempts[-1].get('geom_status', 'no_geometry') if attempts else 'no_geometry',
                'geom_anchored_retry': any(a.get('geom_anchored') for a in attempts),
                'keypoints_json': str(kpp) if kpp is not None else None,
            }
            write_pair_artifacts(
                pdir, rec, b_path, desc, template, instr_sha, tmpl_sha,
                attempts=attempts, raw_words=raw_wc, boilerplate_stripped=bp_stripped,
                reused_from=None, cached_target_sha=t_sha, geom_meta=geom_meta,
            )
            if not args.no_dedup:
                target_cache[tkey] = (desc, pid, t_sha)
            ok_new += 1
            if attempts:
                infer_sec_sum += attempts[-1].get('seconds', 0.0)
            if (ok_new + ok_cached) % 50 == 0:
                elapsed_all = time.perf_counter() - t_run0
                avg_u = infer_sec_sum / ok_new if ok_new else 0.0
                print(
                    f'PROGRESS idx={idx}/{total} new={ok_new} cached={ok_cached} skip={skipped} '
                    f'fail={failed} avg_infer={avg_u:.2f}s elapsed={elapsed_all/60:.1f}m',
                    flush=True,
                )

        total_elapsed = time.perf_counter() - t_run0
        print(
            f'ALL_DONE new={ok_new} cached={ok_cached} skipped_existing={skipped} failed={failed} '
            f'range=[{args.start},{end}) elapsed={total_elapsed/60:.2f}m',
            flush=True,
        )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            if log is not None:
                log.close()
            print('Q4KM_SERVER_STOPPED', flush=True)


if __name__ == '__main__':
    main()
