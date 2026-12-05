#!/usr/bin/env python3
"""Pilot Test of the Remediation Pipeline for Hi4D Dual-Person Prompt Rewrite.
Tests on the 4 problematic samples identified in the audit:
1. test_pair00_hug00_cam4_000109_000031 (Separated 296px, A is on right)
2. test_pair00_taichi00_cam4_000102_000003 (Separated 271px, arms down, A is on right)
3. test_pair02_backhug02_cam64_000101_000029 (Person B in front, A behind)
4. test_pair02_dance02_cam4_000150_000011 (Dance posture)
"""

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request
import numpy as np
from PIL import Image

REPO_DIR = Path('/home/shangguanrz/project/pic-edit')
EXP_DIR = Path(__file__).resolve().parents[1]
PAIRS_ROOT = REPO_DIR / 'datasets/Hi4D_pilot_v1/final_manifests'
RUNTIME = Path('/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8')
Q4_DIR = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-MTP-Q4_K_M')
SYSTEM_PROMPT_PATH = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1-PE-I2I/system_prompt.txt')

PORT = 18791

TEMPLATE_INFERENCE = (
    "Edit the two existing people in <image1> to match the interaction pose guided by the skeletons. "
    "<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> "
    "and <image4> guides person 2 on the right in <image1>. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)

SYSTEM_SUFFIX_PLAN_A_DUAL = (
    '\n\nHI4D DUAL-PERSON POSE-TRANSFER GROUNDED CONTRACT. '
    'You receive five images: '
    '<image1> is the source photograph with two people. '
    '<image2> is the combined dual-person skeleton showing interaction layout. '
    '<image3> is person 1\'s isolated skeleton (the person on the left in <image1>). '
    '<image4> is person 2\'s isolated skeleton (the person on the right in <image1>). '
    'and <image5> is the target reference photograph. '
    'Your goal is to extract ONLY the target physical interaction kinematics and contact topology. '
    'CRITICAL LANGUAGE REQUIREMENT: Write strictly in ENGLISH. '
    'CRITICAL GROUNDING RULES: '
    '1. Describe ONLY the target pose encoded in the skeletons (<image2>, <image3>, <image4>). '
    '2. DO NOT copy postures, embrace, or contacts from source <image1> if the target skeletons show separation! '
    '3. NEVER mention <image5>, "target photograph", or "target image". Refer only to <image1>, <image2>, <image3>, <image4>. '
    '4. DO NOT describe clothing, colors, shoes, identities, or background. '
    '5. In rewritten_prompt, describe in 45-80 English words: '
    '- Mutual interaction state and interpersonal distance/separation '
    '- Person 1\'s posture and arm action (referencing <image3>, left person in <image1>) '
    '- Person 2\'s posture and arm action (referencing <image4>, right person in <image1>) '
    '- Head tilts and leg stances '
    'Return standard JSON: {"rewritten_prompt": "...", "wh_ratio": "", "ratio_follow": "<image1>"}.'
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
    m = re.search(r'"rewritten_prompt"\s*:\s*"(.*?)(?:"\s*,\s*"wh_ratio"|"$)', raw, flags=re.DOTALL)
    if m:
        text = m.group(1).replace('\\"', '"').replace('\\n', ' ')
        return {'rewritten_prompt': text}
    raise ValueError('no JSON or rewritten_prompt found in output')

def side_from_mask(path):
    if not os.path.exists(path):
        return None
    array = np.array(Image.open(path).convert('L'))
    ys, xs = np.nonzero(array > 10)
    if xs.size < 30:
        return None
    return float(xs.mean())

def side_from_npy(path):
    if not os.path.exists(path):
        return None
    array = np.load(path)
    if array.ndim == 3:
        array = array.reshape(-1, array.shape[-1])
    body = array[:18]
    body = body[~(body == 0).all(axis=1)]
    all_pts = array[~(array == 0).all(axis=1)]
    core = body if len(body) >= 3 else all_pts
    if len(core) < 3:
        return None
    return float(core[:, 0].mean())

def min_keypoint_distance(a_path, b_path):
    if not os.path.exists(a_path) or not os.path.exists(b_path):
        return None
    a = np.load(a_path)
    b = np.load(b_path)
    if a.ndim == 3:
        a = a.reshape(-1, a.shape[-1])
    if b.ndim == 3:
        b = b.reshape(-1, b.shape[-1])
    pa = a[:, :2]
    pb = b[:, :2]
    pa = pa[~(pa == 0).all(axis=1)]
    pb = pb[~(pb == 0).all(axis=1)]
    if len(pa) == 0 or len(pb) == 0:
        return None
    d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    return float(d.min())

def clean_pose_semantics(raw_text: str) -> str:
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

    # Strip meta-instruction leaks
    candidate = re.sub(r'\bDescribe only this interaction[^.]*\.\s*', '', candidate, flags=re.I)
    candidate = re.sub(r'\bOutput strictly in English[^.]*\.\s*', '', candidate, flags=re.I)
    candidate = re.sub(r'\bOutput standard JSON[^.]*\.\s*', '', candidate, flags=re.I)
    candidate = re.sub(r'\bRender only this interaction geometry[^.]*\.\s*', '', candidate, flags=re.I)

    # Split off any boilerplate preservation or negative clauses at the end
    split_pattern = r'\b(?:Preserve\b|Retain\b|Do not\b|Keep\s+(?:the\s+)?(?:person[\'s]*|both|individuals|identity|clothing|appearance|background|facial|original))'
    candidate = re.split(split_pattern, candidate, maxsplit=1, flags=re.I)[0].strip()

    # Strip introductory lead-in phrases
    candidate = re.sub(r'^(?:Perform\s+(?:a\s+)?pose\s+transfer\s+on\s+<image1>[^.:]*[.:]\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:Transfer\s+the\s+[^.]*?\s+interaction\s+from\s+<image1>\s+onto\s+[^.]*\.\s*)', '', candidate, flags=re.I)
    candidate = re.sub(r'^(?:Transfer\s+the\s+dual-person\s+[^.]*\.\s*)', '', candidate, flags=re.I)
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

    log_file = log_dir / f'pilot_server_port_{port}.log'
    cmd = [
        str(server_bin),
        '-m', str(model_path),
        '--mmproj', str(mmproj_path),
        '-ngl', '99',
        '-c', '8192',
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
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as resp:
                if resp.status == 200:
                    print(f'[Port {port}] Dedicated llama-server is ready!')
                    return proc
        except Exception:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f'Server on port {port} died early!')
        time.sleep(2)
    proc.kill()
    raise RuntimeError(f'Server on port {port} failed to start!')

def main():
    logs_dir = EXP_DIR / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    server_proc = start_server_if_needed(PORT, logs_dir)

    system_base = SYSTEM_PROMPT_PATH.read_text(encoding='utf-8')
    effective_system = system_base + SYSTEM_SUFFIX_PLAN_A_DUAL

    # 4 Test Cases:
    target_pair_ids = [
        'test_pair00_hug00_cam4_000109_000031',
        'test_pair00_taichi00_cam4_000102_000003',
        'test_pair02_backhug02_cam64_000101_000029',
        'test_pair02_dance02_cam4_000150_000011',
    ]

    manifest_path = PAIRS_ROOT / 'pairs_1500_test.jsonl'
    all_rows = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines() if line.strip()]

    selected_rows = []
    for r in all_rows:
        pid = f"test_{r['pair']}_{r['action']}_cam{r['camera_id']}_{r['source_frame_id']:06d}_{r['target_frame_id']:06d}"
        if pid in target_pair_ids:
            r['pair_id'] = pid
            selected_rows.append(r)

    print(f"\nFound {len(selected_rows)} target pilot rows.\n")

    results = []

    for idx, row in enumerate(selected_rows, 1):
        pair_id = row['pair_id']
        print(f"\n=======================================================")
        print(f"PILOT SAMPLE {idx}: {pair_id} (Action: {row['action']})")
        print(f"=======================================================")

        # Step 1: Ground-truth Side & Distance Calculation
        src_A_cx = side_from_mask(row['source_person_mask_A'])
        src_B_cx = side_from_mask(row['source_person_mask_B'])
        if src_A_cx is None or src_B_cx is None:
            src_A_cx = side_from_npy(row['target_pose_A_npy'])
            src_B_cx = side_from_npy(row['target_pose_B_npy'])

        if src_A_cx < src_B_cx:
            left_actor = 'A'
            right_actor = 'B'
            left_src_cx = src_A_cx
            right_src_cx = src_B_cx
        else:
            left_actor = 'B'
            right_actor = 'A'
            left_src_cx = src_B_cx
            right_src_cx = src_A_cx

        # Assign strictly:
        # <image3> = Person 1 (left person in <image1>)
        # <image4> = Person 2 (right person in <image1>)
        p1_pose_path = row[f'target_pose_{left_actor}']
        p2_pose_path = row[f'target_pose_{right_actor}']
        p1_npy_path = row[f'target_pose_{left_actor}_npy']
        p2_npy_path = row[f'target_pose_{right_actor}_npy']

        # Measure target separation and positions
        min_dist = min_keypoint_distance(p1_npy_path, p2_npy_path)
        p1_tgt_cx = side_from_npy(p1_npy_path)
        p2_tgt_cx = side_from_npy(p2_npy_path)

        is_crossed = (p1_tgt_cx is not None and p2_tgt_cx is not None and p1_tgt_cx > p2_tgt_cx)

        if min_dist is not None:
            if min_dist > 45.0:
                contact_fact = f"The two persons are standing apart with a clear separation of {min_dist:.1f} pixels (NO physical contact). Both persons maintain independent separate postures without touching or holding."
            elif min_dist > 20.0:
                contact_fact = f"The two persons stand in close proximity ({min_dist:.1f} pixels distance) without direct arm-wrapping contact."
            else:
                contact_fact = f"The two persons are in direct physical contact ({min_dist:.1f} pixels distance). Mutual contact topology: direct physical contact/touch."
        else:
            contact_fact = "Analyze the exact distance and contact topology directly from the skeletons."

        if is_crossed:
            layout_fact = "In the target pose, Person 1 (originally on the left in <image1>) has crossed over to the right side, while Person 2 has moved to the left side."
        else:
            layout_fact = "In the target pose, Person 1 remains on the left side, and Person 2 remains on the right side."

        print(f"Geometry Grounding:")
        print(f"  Source Left Actor: {left_actor} (cx={left_src_cx:.1f}), Right Actor: {right_actor} (cx={right_src_cx:.1f})")
        print(f"  Target Min Keypoint Distance: {min_dist:.1f}px -> {contact_fact}")
        print(f"  Target Layout: {layout_fact}")
        print(f"  <image3> (Person 1) maps to: target_pose_{left_actor}")
        print(f"  <image4> (Person 2) maps to: target_pose_{right_actor}")

        # Step 2: Build Multi-Image Input
        # Five images:
        # <image1> = source RGB
        # <image2> = target pose combined
        # <image3> = Person 1 (left person in <image1>)
        # <image4> = Person 2 (right person in <image1>)
        # <image5> = target GT RGB
        prompt_instruction = (
            f"Analyze the dual-person interaction transfer from source <image1> to the target interaction represented in skeletons (<image2>, <image3>, <image4>) and target photo (<image5>).\n"
            f"<image3> is Person 1 (the person on the left in <image1>).\n"
            f"<image4> is Person 2 (the person on the right in <image1>).\n"
            f"GROUND-TRUTH TARGET GEOMETRY:\n"
            f"- {layout_fact}\n"
            f"- {contact_fact}\n"
            f"CRITICAL INSTRUCTIONS:\n"
            f"1. Describe ONLY the target interaction shown in the skeletons. DO NOT copy any hug, hold, or contact from <image1> if the target geometry indicates they are separated!\n"
            f"2. In 45-80 English words, describe Person 1's posture/arms (referencing <image3>) and Person 2's posture/arms (referencing <image4>).\n"
            f"3. Do not mention <image5>, and do not mention clothing or background."
        )

        content_parts = [{'type': 'text', 'text': prompt_instruction}]
        content_parts.append({'type': 'image_url', 'image_url': {'url': image_to_base64_url(row['source_rgb'])}})
        content_parts.append({'type': 'image_url', 'image_url': {'url': image_to_base64_url(row['target_pose_combined'])}})
        content_parts.append({'type': 'image_url', 'image_url': {'url': image_to_base64_url(p1_pose_path)}})
        content_parts.append({'type': 'image_url', 'image_url': {'url': image_to_base64_url(p2_pose_path)}})
        content_parts.append({'type': 'image_url', 'image_url': {'url': image_to_base64_url(row['target_rgb'])}})

        t0 = time.perf_counter()
        payload = {
            'messages': [
                {'role': 'system', 'content': effective_system},
                {'role': 'user', 'content': content_parts}
            ],
            'max_tokens': 512,
            'temperature': 0.6,
            'top_p': 0.9,
            'top_k': 20,
            'seed': 42 + idx * 7,
        }

        req = urllib.request.Request(
            f'http://127.0.0.1:{PORT}/v1/chat/completions',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=120) as resp:
            res_json = json.loads(resp.read().decode('utf-8'))
        raw_text = res_json['choices'][0]['message']['content'].strip()
        latency = time.perf_counter() - t0

        pose_semantics = clean_pose_semantics(raw_text)
        compiled_inference = TEMPLATE_INFERENCE.format(pose_semantics=pose_semantics)

        print(f"\n[Raw Q4 Output]:\n{raw_text}")
        print(f"\n[Cleaned Pose Semantics ({len(pose_semantics.split())} words, {latency:.2f}s)]:\n{pose_semantics}")
        print(f"\n[Compiled Inference Prompt ({len(compiled_inference.split())} words)]:\n{compiled_inference}")

        results.append({
            'pair_id': pair_id,
            'left_actor': left_actor,
            'right_actor': right_actor,
            'min_dist': min_dist,
            'cleaned_semantics': pose_semantics,
            'compiled_inference': compiled_inference,
        })

    # Save pilot results
    out_file = EXP_DIR / 'report' / 'pilot_remediation_results_20261027.json'
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\nPilot test completed! Results saved to {out_file}")

if __name__ == '__main__':
    main()
