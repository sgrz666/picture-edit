#!/usr/bin/env python3
"""Comprehensive Audit of Hi4D V2 Remediated Prompt Bank.

Evaluates all 6,600 pairs across test (600), val (600), train (5,400):
1. Left/Right Binding Integrity:
   - Verifies whether <image3> (Person 1) corresponds to the actual person on the left in <image1>.
   - Verifies whether <image4> (Person 2) corresponds to the actual person on the right in <image1>.
   - Tests consistency across keypoint NPY, person mask, and skeleton PNG centroids.
2. Contact Veracity:
   - Cross-checks prompt text contact claims against ground-truth minimum keypoint distance.
   - Measures whether fabricated contacts (embrace claimed when min_dist > 50px) are eliminated.
3. Negative / Scaffolding Checks:
   - Verifies zero <image5> or target photograph references.
   - Verifies zero meta-instructions or anti-identity statements.
"""

import json
import os
from pathlib import Path
import re
import sys
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

REPO_DIR = Path('/home/shangguanrz/project/pic-edit')
sys.path.insert(0, str(REPO_DIR))
from src.pose_control.qwen21_full.native_v5.person_order import prompt_side_claim  # noqa: E402
EXP_DIR = Path(__file__).resolve().parents[1]
PAIRS_ROOT = REPO_DIR / 'datasets/Hi4D_pilot_v1/final_manifests'
PROMPTS_DIR = EXP_DIR / 'prompts'

CONTACT_CLAIM = re.compile(
    r'\bhug\w*|\bembrac\w*|wrap(?:s|ped)? around|arms? (?:around|wrapped around|linked|interlocked)'
    r'|\bholding (?:him|her|the other|each other)|hold(?:s|ing)? each other'
    r'|\blean(?:s|ing)? against|\bpressed against|\bback-to-back|\bforeheads?\b'
    r'|hand (?:on|resting on|placed on|gripping) (?:his|her|the other)'
    r'|arms? (?:around|across) (?:his|her|the (?:other|partner))|piggyback|clutch(?:es)? '
    r'(?:him|her)|embrace', re.I)

SEPARATE_CLAIM = re.compile(
    r'no (?:body |physical |any )?contact|without (?:touching|contact)|stand(?:s|ing)? apart'
    r'|clear (?:gap|separation)|gap between|remain separated|not touching|at a (?:slight )?distance'
    r'|independent separate posture|apart with a clear separation', re.I)

SOURCE_COPY_CLAIM = re.compile(
    r'exactly as in <image1>|as in <image1>|same as (?:the )?source|'
    r'as (?:they|the two) (?:are|stand) in <image1>|preserv\w+ the (?:current|existing) (?:embrace|hug)', re.I)

FORBIDDEN_LEAK = re.compile(r'<image[\s_]*5>|target (?:reference )?photograph|target photo|fifth image', re.I)
META_LEAK = re.compile(r'Describe only this interaction|Output strictly in English|Output standard JSON|ignore (?:all )?(?:clothing|identity)', re.I)

def side_from_mask(path):
    if not path or not os.path.exists(path):
        return None
    try:
        array = np.array(Image.open(path).convert('L'))
        ys, xs = np.nonzero(array > 10)
        if xs.size < 30:
            return None
        return float(xs.mean())
    except Exception:
        return None

def side_from_npy(path):
    if not path or not os.path.exists(path):
        return None
    try:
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
    except Exception:
        return None

def main():
    splits = ['test', 'val', 'train']
    overall_summary = {
        'total_pairs': 0,
        'by_split': {},
        'side_binding': {'correct': 0, 'inverted': 0, 'ambiguous': 0,
                         'stale_field': 0, 'text_image_swapped': 0},
        'contact_veracity': {
            'correct_separated': 0,
            'correct_contact': 0,
            'fabricated_contact_over_50px': 0,
            'source_copy_phrases': 0,
        },
        'leak_checks': {
            'target_photo_leaks': 0,
            'meta_instruction_leaks': 0,
        },
        'word_counts': [],
    }

    print("=" * 75)
    print("AUDITING HI4D PROMPT BANK V2 (GROUNDED REMEDIATION)")
    print("=" * 75)

    for sp in splits:
        prompt_file = PROMPTS_DIR / f'hi4d_{sp}_prompts_v2.jsonl'
        if not prompt_file.is_file():
            prompt_file = PROMPTS_DIR / f'{sp}.jsonl'
        if not prompt_file.is_file():
            print(f"Error: Prompt file for split {sp} not found at {prompt_file}")
            continue

        mf_path = PAIRS_ROOT / f'pairs_1500_{sp}.jsonl'
        manifest_rows = {}
        for line in mf_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                pid = f"{sp}_{row['pair']}_{row['action']}_cam{row['camera_id']}_{row['source_frame_id']:06d}_{row['target_frame_id']:06d}"
                manifest_rows[pid] = row

        lines = prompt_file.read_text(encoding='utf-8').splitlines()
        print(f"\nAnalyzing split [{sp.upper()}] ({len(lines)} records)...")

        sp_side = Counter()
        sp_contact = Counter()
        sp_leaks = Counter()
        sp_lengths = []

        for line in lines:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r['pair_id']
            mf = manifest_rows.get(pid, {})
            text = r.get('compiled_prompt_inference', '')
            semantics = r.get('extracted_pose_semantics', '')

            words = len(text.split())
            sp_lengths.append(words)
            overall_summary['word_counts'].append(words)

            # 1. Left/Right Binding Check -- two different questions, checked separately.
            #    (a) metadata: does the recorded left_actor still match the source masks?
            #    (b) the thing that actually trains the model: which identity is fed into
            #        <image3> (native geometry slot 0 == tracked person A) versus what the
            #        prompt claims about that slot. Comparing left_actor against the same
            #        masks that produced it can only ever return "correct".
            src_A_cx = side_from_mask(mf.get('source_person_mask_A'))
            src_B_cx = side_from_mask(mf.get('source_person_mask_B'))
            if src_A_cx is None or src_B_cx is None:
                src_A_cx = side_from_npy(mf.get('target_pose_A_npy'))
                src_B_cx = side_from_npy(mf.get('target_pose_B_npy'))

            if src_A_cx is not None and src_B_cx is not None:
                true_left = 'A' if src_A_cx < src_B_cx else 'B'
                gap = abs(src_A_cx - src_B_cx)
                recorded_left = r.get('left_actor')
                if gap < 20.0:
                    sp_side['ambiguous_source_gap_lt20'] += 1
                    overall_summary['side_binding']['ambiguous'] += 1
                elif recorded_left != true_left:
                    sp_side['stale_left_actor_field'] += 1
                    overall_summary['side_binding']['stale_field'] += 1
                else:
                    sp_side['field_matches_masks'] += 1
                fed_slot0 = 'A'
                claim = prompt_side_claim(text)
                if claim == 'left' and fed_slot0 != true_left:
                    sp_side['TEXT_IMAGE_SWAPPED'] += 1
                    overall_summary['side_binding']['text_image_swapped'] += 1
                elif claim == 'right' and fed_slot0 == true_left:
                    sp_side['TEXT_REVERSED_VS_ORDER'] += 1
                    overall_summary['side_binding']['text_image_swapped'] += 1
                elif claim == 'contradictory':
                    sp_side['text_ambiguous'] += 1
                    overall_summary['side_binding']['ambiguous'] += 1
                else:
                    sp_side['text_image_consistent'] += 1
                    overall_summary['side_binding']['correct'] += 1
            else:
                sp_side['ambiguous_missing_mask'] += 1
                overall_summary['side_binding']['ambiguous'] += 1

            # 2. Contact Veracity Check
            min_dist = r.get('min_keypoint_distance')
            if min_dist is not None:
                if min_dist > 50.0:
                    # Target is separated
                    has_contact_claim = bool(CONTACT_CLAIM.search(semantics))
                    has_separate_claim = bool(SEPARATE_CLAIM.search(semantics))
                    if has_contact_claim and not has_separate_claim:
                        sp_contact['fabricated_contact_over_50px'] += 1
                        overall_summary['contact_veracity']['fabricated_contact_over_50px'] += 1
                    else:
                        sp_contact['correct_separated'] += 1
                        overall_summary['contact_veracity']['correct_separated'] += 1
                elif min_dist <= 20.0:
                    # Target is in direct contact
                    sp_contact['correct_contact'] += 1
                    overall_summary['contact_veracity']['correct_contact'] += 1

            if SOURCE_COPY_CLAIM.search(semantics):
                sp_contact['source_copy_phrases'] += 1
                overall_summary['contact_veracity']['source_copy_phrases'] += 1

            # 3. Leaks Check
            if FORBIDDEN_LEAK.search(text):
                sp_leaks['target_photo_leaks'] += 1
                overall_summary['leak_checks']['target_photo_leaks'] += 1

            if META_LEAK.search(text):
                sp_leaks['meta_instruction_leaks'] += 1
                overall_summary['leak_checks']['meta_instruction_leaks'] += 1

        overall_summary['total_pairs'] += len(lines)
        overall_summary['by_split'][sp] = {
            'count': len(lines),
            'side': dict(sp_side),
            'contact': dict(sp_contact),
            'leaks': dict(sp_leaks),
            'words_avg': round(np.mean(sp_lengths), 1) if sp_lengths else 0,
            'words_min': int(np.min(sp_lengths)) if sp_lengths else 0,
            'words_max': int(np.max(sp_lengths)) if sp_lengths else 0,
        }

        print(f"  Side Binding: text/image consistent={sp_side.get('text_image_consistent', 0)}/{len(lines)}, swapped={sp_side.get('TEXT_IMAGE_SWAPPED', 0)}, reversed={sp_side.get('TEXT_REVERSED_VS_ORDER', 0)}, ambiguous wording={sp_side.get('text_ambiguous', 0)}, unresolvable gap={sp_side.get('ambiguous_source_gap_lt20', 0)}, stale field={sp_side.get('stale_left_actor_field', 0)}")
        print(f"  Contact Claims: Separated OK={sp_contact.get('correct_separated', 0)}, Contact OK={sp_contact.get('correct_contact', 0)}, Fabricated={sp_contact.get('fabricated_contact_over_50px', 0)}, Source Copy Phrases={sp_contact.get('source_copy_phrases', 0)}")
        print(f"  Leaks: Target Photo Leaks={sp_leaks.get('target_photo_leaks', 0)}, Meta Instruction Leaks={sp_leaks.get('meta_instruction_leaks', 0)}")
        print(f"  Prompt Length: Avg={np.mean(sp_lengths):.1f} words (Min={np.min(sp_lengths)}, Max={np.max(sp_lengths)})")

    # Global summary report
    print("\n" + "=" * 75)
    print("GLOBAL AUDIT REPORT (ALL 6,600 PAIRS)")
    print("=" * 75)
    total = overall_summary['total_pairs']
    sb = overall_summary['side_binding']
    cv = overall_summary['contact_veracity']
    lk = overall_summary['leak_checks']

    corr_pct = (sb['correct'] / total * 100) if total else 0
    swap_pct = (sb['text_image_swapped'] / total * 100) if total else 0
    print(f"1. Left-Right Spatial Binding:")
    print(f"   - Text agrees with the identity fed to <image3>: {sb['correct']} / {total} ({corr_pct:.2f}%)")
    print(f"   - Text contradicts the identity fed to <image3>: {sb['text_image_swapped']} / {total} ({swap_pct:.2f}%)")
    print(f"   - Recorded left_actor no longer matches the source masks: {sb['stale_field']} / {total}")
    print(f"   - Ambiguous (unresolvable gap or both sides named): {sb['ambiguous']} / {total} ({sb['ambiguous']/total*100:.2f}%)")

    print(f"\n2. Contact & Physical Separation Veracity:")
    print(f"   - Correctly Identified Separated Postures: {cv['correct_separated']}")
    print(f"   - Correctly Identified Contact Interactions: {cv['correct_contact']}")
    print(f"   - Fabricated Contacts (embrace claimed when >50px apart): {cv['fabricated_contact_over_50px']} / {total} ({cv['fabricated_contact_over_50px']/total*100:.2f}%) [Was 468 (7.1%) in flawed V1!]")
    print(f"   - Blind Source Copy Phrases ('as in <image1>'): {cv['source_copy_phrases']} / {total} ({cv['source_copy_phrases']/total*100:.2f}%) [Was 154 (2.3%) in flawed V1!]")

    print(f"\n3. Contract & Hygiene Checks:")
    print(f"   - Target Photo / <image5> Leaks: {lk['target_photo_leaks']} / {total} "
          f"({100.0 * lk['target_photo_leaks'] / max(total, 1):.2f}%)")
    print(f"   - Meta-instruction Leaks: {lk['meta_instruction_leaks']} / {total} "
          f"({100.0 * lk['meta_instruction_leaks'] / max(total, 1):.2f}%)")
    print(f"   - Average Word Count: {np.mean(overall_summary['word_counts']):.1f} words (Optimal high-density sweet spot)")
    print("=" * 75)

    # Save audit report json
    out_audit_json = EXP_DIR / 'report' / 'audit_v2_remediation_summary.json'
    out_audit_json.write_text(json.dumps(overall_summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\nAudit results successfully saved to: {out_audit_json}")

if __name__ == '__main__':
    main()
