#!/usr/bin/env python3
"""Qwen-Image-2.1-PE-I2I: rewrite our A/B edit instruction, then generate with the base model.

Step 1 (PE-I2I): short edit instruction + <image1>=A, <image2>=B  ->  {rewritten_prompt, wh_ratio, ratio_follow}
Step 2 (base)  : feed rewritten_prompt to Qwen-Image-2.1 with the same references.

Official sampling params (do not change): max_new_tokens=24000, do_sample=True,
temperature=1.0, top_p=0.95, top_k=20, enable_thinking=True, NO presence_penalty.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path('/home/shangguanrz/project/pic-edit')
TEST = ROOT / 'experiments/16-test'
PE_MODEL = '/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I'
GEN_MODEL = ROOT / 'models/Qwen-Image-2.1'

QW, QH = 640, 1088
STEPS, CFG, SEED = 40, 1.0, 42

INSTRUCTION_ZH = ('把 <image1> 中人物的姿态改为 <image2> 中人物的姿态，'
                  '严格保留 <image1> 中人物的身份、外貌、服装和背景')
INSTRUCTION_EN = ('Change the pose of the person in <image1> to match the pose of the person '
                  'in <image2>, strictly preserving the identity, appearance, clothing and '
                  'background of the person in <image1>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(TEST / 'stage6_pei2i'))
    ap.add_argument('--gen', action='store_true', help='重写后是否直接用基座出图')
    ap.add_argument('--max-new-tokens', type=int, default=24000)
    args = ap.parse_args()

    out = Path(args.out); (out / 'images').mkdir(parents=True, exist_ok=True)
    A = Image.open(next((TEST / 'source/p-A').glob('*.jpg'))).convert('RGB')
    B = Image.open(next((TEST / 'source/p-B').glob('*.jpg'))).convert('RGB')

    from transformers import AutoModelForImageTextToText, AutoProcessor
    print(f'[load] {PE_MODEL}', flush=True)
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(PE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        PE_MODEL, dtype=torch.bfloat16, device_map='auto').eval()
    print(f'[load] 完成 {time.perf_counter()-t0:.0f}s', flush=True)

    sysp = (Path(PE_MODEL) / 'system_prompt.txt').read_text().strip()
    results = []
    for tag, instr in (('zh', INSTRUCTION_ZH), ('en', INSTRUCTION_EN)):
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': sysp}]},
            {'role': 'user', 'content': [
                {'type': 'image', 'image': A},      # <image1>
                {'type': 'image', 'image': B},      # <image2>
                {'type': 'text', 'text': instr},
            ]},
        ]
        inputs = proc.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors='pt', enable_thinking=True,
        ).to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=True, temperature=1.0, top_p=0.95, top_k=20,
            )
        text = proc.tokenizer.decode(gen_ids[0, inputs['input_ids'].shape[1]:],
                                     skip_special_tokens=True)
        thinking, _, answer = text.partition('</think')
        answer = answer.lstrip('>\n ').strip()
        try:
            parsed = json.loads(answer)
        except Exception:
            m = re.search(r'\{.*\}', answer, re.S)
            parsed = json.loads(m.group(0)) if m else {}
        print(f'[{tag}] 耗时 {time.perf_counter()-t0:.0f}s', flush=True)
        print(f'  ratio_follow = {parsed.get("ratio_follow")!r}   wh_ratio = {parsed.get("wh_ratio")!r}', flush=True)
        print(f'  rewritten 长度 = {len(parsed.get("rewritten_prompt",""))}', flush=True)
        (out / f'rewrite_{tag}.txt').write_text(
            f'### instruction\n{instr}\n\n### thinking\n{thinking}\n\n### answer\n{answer}\n')
        results.append({'tag': tag, 'instruction': instr,
                        'rewritten_prompt': parsed.get('rewritten_prompt', ''),
                        'wh_ratio': parsed.get('wh_ratio', ''),
                        'ratio_follow': parsed.get('ratio_follow', ''),
                        'raw_answer': answer})

    (out / 'rewrites.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))

    if args.gen:
        del model
        torch.cuda.empty_cache()
        from diffusers import QwenImage21Pipeline
        pipe = QwenImage21Pipeline.from_pretrained(str(GEN_MODEL), dtype=torch.bfloat16).to('cuda')
        pipe.set_progress_bar_config(disable=True)
        for r in results:
            prompt = r['rewritten_prompt']
            if not prompt:
                continue
            t0 = time.perf_counter()
            gen = torch.Generator('cpu').manual_seed(SEED)
            with torch.no_grad():
                img = pipe(prompt=prompt, image=[A.resize((QW, QH)), B.resize((QW, QH))],
                           width=QW, height=QH, output_resolution=max(QW, QH),
                           num_inference_steps=STEPS, true_cfg_scale=CFG,
                           use_kv_cache=True, generator=gen).images[0]
            img.save(out / 'images' / f'pei2i_{r["tag"]}.png')
            r['gen_seconds'] = round(time.perf_counter() - t0, 1)
            print(f'[gen] pei2i_{r["tag"]}  {r["gen_seconds"]}s', flush=True)
        (out / 'rewrites.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
