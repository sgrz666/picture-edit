#!/usr/bin/env python3
"""Pilot Test of Plan A (Slot-Filling / Modular Assembly) on Hi4D Dual-Person with Q4_K_M GGUF.

Evaluates 4 diverse interaction samples from Hi4D test split:
  - hug00 (frontal mutual embrace)
  - backhug02 (back hug / rear wrap)
  - dance02 (ballroom dancing hold)
  - taichi00 (taichi push hands / sparring)

Features:
  - 5-Image PE input -> 4-Image Downstream Qwen contract (Purges target GT)
  - Measures full-speed Q4 inference speed (latency, tokens/sec)
  - Extracts focused dual-person interaction semantics and contact topology
  - Assembles high-information-density downstream prompts (~140-170 words)
  - Stitches 5-column horizontal panels [Source RGB | Combined DWPose | Person 1 DWPose | Person 2 DWPose | Target GT]
"""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

# Path configuration
REPO_DIR = Path('/home/shangguanrz/project/pic-edit')
EXP_DIR = Path(__file__).resolve().parents[1]
RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
Q4_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')
SYSTEM_PROMPT_PATH = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I/system_prompt.txt')

OUTPUT_DIR = EXP_DIR / 'output' / 'slot_filling_q4_hi4d_pilot'

# Modular Plan A Templates for Downstream Qwen (Dual-Person)
TEMPLATE_INFERENCE = (
    "Edit the two existing people in <image1> to match the interaction pose guided by the skeletons. "
    "<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left and <image4> guides person 2 on the right. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)

TEMPLATE_TRAINING = (
    "Edit the two existing people in the source photograph to match the interaction pose described in this instruction. "
    "The combined dual-person skeleton defines their mutual spatial layout, while person 1's isolated skeleton guides the person on the left and person 2's isolated skeleton guides the person on the right. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from the source photograph without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)

SYSTEM_SUFFIX_PLAN_A_DUAL = (
    '\n\nHI4D DUAL-PERSON POSE-TRANSFER SLOT-FILLING CONTRACT. '
    'You receive five images: '
    '<image1> is the source photograph with two people. '
    '<image2> is the combined dual-person skeleton showing interaction layout. '
    '<image3> is person 1\'s isolated skeleton (the person on the left). '
    '<image4> is person 2\'s isolated skeleton (the person on the right). '
    'and the 5th image is the target reference photograph. '
    'Your goal is to extract ONLY the mutual interaction topology and each person\'s action kinematics. '
    'CRITICAL LANGUAGE REQUIREMENT: Write the entire description strictly in ENGLISH. '
    'In rewritten_prompt, describe in 45-80 English words ONLY the physical interaction: '
    '- The mutual interaction type (e.g. mutual embrace, back hug, dancing hold, martial arts sparring) and interpersonal distance/contact '
    '- Person 1\'s posture, facing direction, and arm action (referencing <image3>) '
    '- Person 2\'s posture, facing direction, and arm action (referencing <image4>) '
    '- Head tilt, gaze direction, and leg stances '
    'CRITICAL RULES: '
    '1. NEVER mention <image5> or "target photograph" or "target image". Refer only to <image1>, <image2>, <image3>, <image4>. '
    '2. DO NOT describe clothing colors, sock stripes, shoes, identity, background rigs, or negative preservation clauses. '
    '3. Focus 100% on interaction geometry, contact topology, and limb kinematics. '
    'Return standard JSON: {"rewritten_prompt": "...", "wh_ratio": "", "ratio_follow": "<image1>"}.'
)

INSTRUCTION_PLAN_A_DUAL = (
    'Write strictly in English. Analyze the dual-person interaction transfer from source <image1> to the target interaction represented in skeletons (<image2>, <image3>, <image4>) and target photo (<image5>). '
    'In 45-80 English words, describe ONLY the mutual interaction type, contact topology, person 1\'s arm/body posture, and person 2\'s arm/body posture. '
    'Do not mention <image5>, and do not mention clothes or background.'
)


def image_to_base64_url(path: str) -> str:
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    ext = os.path.splitext(path)[1].lower().lstrip('.') or 'png'
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
    return f'data:{mime};base64,{b64}'


def parse_answer(raw: str) -> dict:
    match = re.search(r'\{.*\}', raw, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            cleaned = re.sub(r'[\x00-\x1f]', ' ', match.group(0))
            try:
                return json.loads(cleaned)
            except Exception:
                pass
    # Fallback regex extraction for unclosed JSON
    m = re.search(r'"rewritten_prompt"\s*:\s*"(.*?)(?:"\s*,\s*"wh_ratio"|"$)', raw, flags=re.DOTALL)
    if m:
        # Unescape escaped quotes/newlines
        text = m.group(1).replace('\\"', '"').replace('\\n', ' ')
        return {'rewritten_prompt': text}
    raise ValueError('no JSON or rewritten_prompt found in output')


def clean_pose_semantics(raw_text: str) -> str:
    """Clean the pose semantics extracted by Q4 into a pure kinematic description."""
    candidate = raw_text.strip()
    try:
        ans = parse_answer(candidate)
        candidate = ans.get('rewritten_prompt', '') or candidate
    except Exception:
        pass

    # Strip any leaked image5 references
    candidate = re.sub(r'\b(?:from|in|of|with|into|at)\s+(?:the\s+)?(?:target\s+photograph\s+)?<image[_\s]*5>', 'from the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'<image[_\s]*5>', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bimage[_\s]*5\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bthe target photograph\b', 'the target interaction', candidate, flags=re.I)
    candidate = re.sub(r'\bthe target photo\b', 'the target interaction', candidate, flags=re.I)

    # Split off any boilerplate preservation or negative clauses at the end
    split_pattern = r'\b(?:Preserve\b|Retain\b|Do not\b|Keep\s+(?:the\s+)?(?:person[\'s]*|both|individuals|identity|clothing|appearance|background|facial|original))'
    candidate = re.split(split_pattern, candidate, maxsplit=1, flags=re.I)[0].strip()

    # Strip introductory lead-in phrases
    candidate = re.sub(r'^(?:Perform\s+(?:a\s+)?pose\s+transfer\s+on\s+<image1>[^.:]*[.:]\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:Transfer\s+the\s+dual-person\s+interaction\s+from\s+<image1>\s+onto\s+[^.]*\.\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:On <image1>[^.:]*:\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:re-pose|reconfigure|transition|change|edit)\s+the\s+two\s+people\s+(?:in\s+<image1>\s+)?to\s+match\s+[^.:]*[.:]\s*', '', candidate, flags=re.I)

    # Strip intro lead-in before a colon if present
    intro_match = re.search(r'^(?:.*?)(?:match|re-pose|transform|reconfigure|transition|change|edit|configuration)[^:]*:\s*', candidate, flags=re.I)
    if intro_match and intro_match.end() < 120:
        candidate = candidate[intro_match.end():].strip()

    candidate = candidate.strip(' ".,;:\n')
    if candidate:
        candidate = candidate[0].upper() + candidate[1:]
    if candidate and not candidate.endswith('.'):
        candidate += '.'
    return ' '.join(candidate.split())


def wait_server_ready(port: int, proc: subprocess.Popen, timeout: int = 120) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        if proc.poll() is not None:
            return False
        time.sleep(2)
    return False


def start_server_if_needed(port: int, log_dir: Path) -> subprocess.Popen | None:
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as resp:
            if resp.status == 200:
                print(f'[Port {port}] Server already running and healthy.')
                return None
    except Exception:
        pass

    server_bin = RUNTIME / 'llama-b11617/llama-server'
    model_path = Q4_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mtp.Q4_K_M.gguf'
    mmproj_path = Q4_DIR / 'qwen3.5_9b_qwen_image_2.1_pe_i2i.mmproj.bf16.gguf'

    env = dict(os.environ)
    lib_paths = [
        str(RUNTIME / 'cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64'),
        str(RUNTIME / 'llama-b11617'),
    ]
    env['LD_LIBRARY_PATH'] = ':'.join(lib_paths) + ':' + env.get('LD_LIBRARY_PATH', '')

    log_file = log_dir / f'server_port_{port}.log'
    cmd = [
        str(server_bin),
        '-m', str(model_path),
        '--mmproj', str(mmproj_path),
        '-ngl', '99',
        '-c', '16384',
        '-fa', 'on',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--reasoning', 'off',
        '--reasoning-budget', '-1',
        '--spec-type', 'draft-mtp',
        '--spec-draft-n-max', '2',
        '--no-context-shift',
    ]

    print(f'[Port {port}] Launching dedicated llama-server...')
    proc = subprocess.Popen(cmd, stdout=open(log_file, 'w'), stderr=subprocess.STDOUT, env=env)
    if not wait_server_ready(port, proc):
        proc.kill()
        raise RuntimeError(f'Server on port {port} failed to start! Check {log_file}')
    print(f'[Port {port}] Dedicated llama-server is ready!')
    return proc


def stitch_5col_row(sample: dict, out_path: Path):
    """Horizontally stitches [Image 1: Source RGB | Image 2: Combined DWPose | Image 3: Person 1 DWPose | Image 4: Person 2 DWPose | Image 5: Target GT RGB]."""
    im1 = Image.open(sample['source_rgb']).convert('RGB')
    im2 = Image.open(sample['target_pose_combined']).convert('RGB')
    im3 = Image.open(sample['target_pose_A']).convert('RGB')
    im4 = Image.open(sample['target_pose_B']).convert('RGB')
    im5 = Image.open(sample['target_rgb']).convert('RGB')

    target_size = 512
    im1_r = im1.resize((target_size, target_size), Image.Resampling.LANCZOS)
    im2_r = im2.resize((target_size, target_size), Image.Resampling.LANCZOS)
    im3_r = im3.resize((target_size, target_size), Image.Resampling.LANCZOS)
    im4_r = im4.resize((target_size, target_size), Image.Resampling.LANCZOS)
    im5_r = im5.resize((target_size, target_size), Image.Resampling.LANCZOS)

    margin = 16
    banner_h = 56
    total_w = target_size * 5 + margin * 6
    total_h = target_size + banner_h + margin * 2

    canvas = Image.new('RGB', (total_w, total_h), (24, 25, 28))
    draw = ImageDraw.Draw(canvas)

    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    try:
        font_col = ImageFont.truetype(font_path, 18)
        font_sub = ImageFont.truetype(font_path, 13)
    except Exception:
        font_col = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    cols = [
        (im1_r, "Image 1: Source RGB", f"Frame {sample['source_frame_id']:06d}"),
        (im2_r, "Image 2: Combined 3D DWPose", "Target Interaction Layout"),
        (im3_r, "Image 3: Person 1 (A) DWPose", "Left Individual Guide"),
        (im4_r, "Image 4: Person 2 (B) DWPose", "Right Individual Guide"),
        (im5_r, "Image 5: Target Ground Truth", f"Frame {sample['target_frame_id']:06d} (GT)"),
    ]

    curr_x = margin
    for img, title, sub in cols:
        col_w = img.width
        draw.rectangle([curr_x, margin, curr_x + col_w, margin + banner_h], fill=(36, 38, 44))
        draw.text((curr_x + 10, margin + 8), title, fill=(240, 240, 245), font=font_col)
        draw.text((curr_x + 10, margin + 32), sub, fill=(160, 165, 175), font=font_sub)
        canvas.paste(img, (curr_x, margin + banner_h))
        draw.rectangle([curr_x, margin + banner_h, curr_x + col_w, margin + banner_h + target_size], outline=(60, 65, 75), width=2)
        curr_x += col_w + margin

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=95)
    print(f"Saved stitched 5-col panel: {out_path} ({total_w}x{total_h})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=18795)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = EXP_DIR / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 4 diverse samples across actions
    selected_pairs = [
        {
            "pair_id": "test_pair00_hug00_cam4_000109_000026",
            "pair": "pair00",
            "action": "hug00",
            "action_desc": "正面紧密相拥 (Frontal Mutual Embrace)",
            "camera_id": 4,
            "source_frame_id": 109,
            "target_frame_id": 26,
            "source_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000109.png",
            "target_pose_combined": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose_dwpose/combined/000026.png",
            "target_pose_A": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose_dwpose/A/000026.png",
            "target_pose_B": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/pose_dwpose/B/000026.png",
            "target_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/hug00/rgb/000026.png",
        },
        {
            "pair_id": "test_pair02_backhug02_cam64_000101_000001",
            "pair": "pair02",
            "action": "backhug02",
            "action_desc": "背后拥抱缠绕 (Back Hug / Rear Wrap)",
            "camera_id": 64,
            "source_frame_id": 101,
            "target_frame_id": 1,
            "source_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/rgb/000101.png",
            "target_pose_combined": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose_dwpose/combined/000001.png",
            "target_pose_A": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose_dwpose/A/000001.png",
            "target_pose_B": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/pose_dwpose/B/000001.png",
            "target_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/backhug02/rgb/000001.png",
        },
        {
            "pair_id": "test_pair02_dance02_cam4_000150_000011",
            "pair": "pair02",
            "action": "dance02",
            "action_desc": "交谊舞步牵手搭肩 (Ballroom Dance Hold)",
            "camera_id": 4,
            "source_frame_id": 150,
            "target_frame_id": 11,
            "source_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/rgb/000150.png",
            "target_pose_combined": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose_dwpose/combined/000011.png",
            "target_pose_A": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose_dwpose/A/000011.png",
            "target_pose_B": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/pose_dwpose/B/000011.png",
            "target_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair02/dance02/rgb/000011.png",
        },
        {
            "pair_id": "test_pair00_taichi00_cam4_000102_000003",
            "pair": "pair00",
            "action": "taichi00",
            "action_desc": "太极推手接触对峙 (Taichi Push Hands / Sparring)",
            "camera_id": 4,
            "source_frame_id": 102,
            "target_frame_id": 3,
            "source_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/taichi00/rgb/000102.png",
            "target_pose_combined": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/taichi00/pose_dwpose/combined/000003.png",
            "target_pose_A": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/taichi00/pose_dwpose/A/000003.png",
            "target_pose_B": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/taichi00/pose_dwpose/B/000003.png",
            "target_rgb": "/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/processed_512_1500/pair00/taichi00/rgb/000003.png",
        },
    ]

    for p in selected_pairs:
        for k in ('source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb'):
            if not Path(p[k]).is_file():
                raise FileNotFoundError(f"Missing file for {p['pair_id']}: {p[k]}")

    server_proc = start_server_if_needed(args.port, logs_dir)

    system_base = SYSTEM_PROMPT_PATH.read_text(encoding='utf-8')
    effective_system = system_base + SYSTEM_SUFFIX_PLAN_A_DUAL

    results = []

    try:
        print("\n" + "="*80)
        print("STARTING PLAN A (SLOT-FILLING) Q4 INFERENCE ON 4 HI4D DUAL-PERSON SAMPLES")
        print("="*80)

        for idx, sample in enumerate(selected_pairs, 1):
            pair_id = sample['pair_id']
            print(f"\n[{idx}/4] Processing {pair_id} ({sample['action']}, Cam{sample['camera_id']})...")

            # 5-Image PE input
            content_parts = [{'type': 'text', 'text': INSTRUCTION_PLAN_A_DUAL}]
            for k in ('source_rgb', 'target_pose_combined', 'target_pose_A', 'target_pose_B', 'target_rgb'):
                b64 = image_to_base64_url(sample[k])
                content_parts.append({'type': 'image_url', 'image_url': {'url': b64}})

            payload = {
                'messages': [
                    {'role': 'system', 'content': effective_system},
                    {'role': 'user', 'content': content_parts}
                ],
                'max_tokens': 512,
                'temperature': 0.7,
                'top_p': 0.9,
                'top_k': 20,
                'seed': 42 + idx * 10,
            }

            req = urllib.request.Request(
                f'http://127.0.0.1:{args.port}/v1/chat/completions',
                data=json.dumps(payload).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST'
            )

            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120) as resp:
                res_json = json.loads(resp.read().decode('utf-8'))
            t_cost = time.perf_counter() - t0

            raw_text = res_json['choices'][0]['message']['content'].strip()
            comp_tokens = res_json.get('usage', {}).get('completion_tokens', 0)
            prompt_tokens = res_json.get('usage', {}).get('prompt_tokens', 0)
            tok_s = comp_tokens / t_cost if t_cost > 0 else 0

            # Clean and extract pose semantics
            pose_semantics = clean_pose_semantics(raw_text)
            pose_words = len(pose_semantics.split())

            # Assemble Plan A downstream prompts
            compiled_inference = TEMPLATE_INFERENCE.format(pose_semantics=pose_semantics)
            compiled_training = TEMPLATE_TRAINING.format(pose_semantics=pose_semantics)
            total_infer_words = len(compiled_inference.split())

            # Stitch 5-column horizontal panel
            panel_path = OUTPUT_DIR / f"{pair_id}_panel.png"
            stitch_5col_row(sample, panel_path)

            res_record = {
                "sample_index": idx,
                "pair_id": pair_id,
                "pair": sample['pair'],
                "action": sample['action'],
                "action_desc": sample['action_desc'],
                "camera_id": sample['camera_id'],
                "source_frame_id": sample['source_frame_id'],
                "target_frame_id": sample['target_frame_id'],
                "speed": {
                    "latency_seconds": round(t_cost, 2),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "tokens_per_second": round(tok_s, 1),
                },
                "raw_q4_response": raw_text,
                "extracted_pose_semantics": pose_semantics,
                "pose_words": pose_words,
                "compiled_prompt_inference": compiled_inference,
                "compiled_prompt_training": compiled_training,
                "total_words_inference": total_infer_words,
                "panel_image": str(panel_path),
            }
            results.append(res_record)

            print(f"    -> Latency: {t_cost:.2f}s | Speed: {tok_s:.1f} tok/s | Completion Tokens: {comp_tokens}")
            print(f"    -> Extracted Semantics ({pose_words} words): {pose_semantics}")
            print(f"    -> Compiled Prompt ({total_infer_words} words)")

        summary_path = OUTPUT_DIR / 'pilot_results.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nAll 4 dual-person samples completed successfully! Results saved to {summary_path}")

    finally:
        pass

if __name__ == '__main__':
    main()
