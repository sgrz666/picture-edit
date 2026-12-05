"""lock() -> selection.json -> promote('hi4d'), with nothing hand-injected.

Every other probe in this audit patched one thing or another. This one is meant to be the honest
end-to-end check of the tail: the shipped `lock()` reads the shipped bank and writes a real
`selection.json`; the shipped assembler then reads THAT file and builds conditions. If `lock()`'s
output were not accepted by the fixed assembler, the plan would break after the run finishes.

Inputs are the pilot's two pairs from the v2 bank (the only pairs that have a geometry cache), so
this validates the mechanism, not the v3 content -- the v3 rows for those pairs arrive when the
train split reaches them. Everything writes into an isolated root under /data/shangguanrz/; the live
pilot tree is snapshotted before and after and must be byte-listing identical.

Known coverage gap, recorded rather than hidden: both pilot pairs have left_actor=A, so the
slot0=B render path (person_0 <- points[1]) is exercised only at the resolve/gate level here.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO = Path('/home/shangguanrz/project/pic-edit')
EXP = REPO / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
LIVE = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1')
BANK = EXP / 'prompts/hi4d_train_prompts_v2.jsonl'
PROBE = Path('/data/shangguanrz/_probe_lock_to_promote_20261028')
IDS = ('train_pair12_highfive12_cam4_000011_000082',
       'train_pair12_highfive12_cam4_000011_000112')
WRITTEN = {'native_v5_v1', 'selection.json'}
sys.path.insert(0, str(REPO))
from src.pose_control.qwen21_full.native_v5.person_order import measure_source_order  # noqa: E402


def snapshot(root: Path) -> str:
    return subprocess.run(
        ['bash', '-c', f'find "{root}" -type f -printf \'%p %T@ %s\\n\' | sort | sha1sum'],
        capture_output=True, text=True).stdout.strip()


def main() -> int:
    for path in (BANK, LIVE / 'data/geometry_v3_v3', LIVE / 'data/body_local_v41_v1',
                 LIVE / 'data/observations_direct_v2'):
        if not path.exists():
            print('missing input:', path)
            return 1
    before = snapshot(LIVE)

    (PROBE / 'data').mkdir(parents=True, exist_ok=True)
    for entry in sorted((LIVE / 'data').iterdir()):
        if entry.name in WRITTEN or (PROBE / 'data' / entry.name).exists():
            continue
        (PROBE / 'data' / entry.name).symlink_to(entry)

    prep_src = (REPO / 'scripts/data/prepare_qwen21_fixedpair_v5.py').read_text(encoding='utf-8')
    start = prep_src.index('cases=[(TROOT,')
    end = prep_src.index("'dual_4ref')]") + len("'dual_4ref')]")
    patched = prep_src[:start] + (
        "cases=[(Path('" + str(PROBE) + "'), Path('" + str(BANK) + "'),\n"
        "        (" + ', '.join(repr(i) for i in IDS) + "),\n"
        "        'hi4d_pei2i_q4_plan_a_v2', 'dual_4ref')]") + prep_src[end:]
    patched = patched.replace("HROOT=Path('" + str(LIVE) + "')",
                              "HROOT=Path('" + str(PROBE) + "')")
    assert "HROOT=Path('" + str(PROBE) + "')" in patched and 'cases=[(TROOT,' not in patched
    prep_path = PROBE / 'prep_patched.py'
    prep_path.write_text(patched, encoding='utf-8')

    spec = importlib.util.spec_from_file_location('prep_l2p', prep_path)
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    prep.lock()
    sel = json.loads((PROBE / 'data/selection.json').read_text(encoding='utf-8'))
    print('lock() wrote selection.json:', len(sel['pairs']), 'pairs,',
          'bank sha', sel['bank']['sha256'][:12])
    for p in sel['pairs']:
        print('   ', p['pair_id'], '| role', p['role'], '| left_actor',
              p['bank_record'].get('left_actor'), '| prompt_sha matches bank:',
              p['prompt_sha256'] == p['bank_record']['compiled_prompt_inference_sha256'])

    asm_src = (REPO / 'scripts/data/assemble_qwen21_fixedpair_v5.py').read_text(encoding='utf-8')
    anchor = ("def helpers():\n    spec=importlib.util.spec_from_file_location('fixedpair_preparation',"
              "ROOT/'scripts/data/prepare_qwen21_fixedpair_v5.py')")
    assert asm_src.count(anchor) == 1
    asm_path = PROBE / 'asm_patched.py'
    asm_path.write_text(asm_src.replace(
        anchor, "def helpers():\n    spec=importlib.util.spec_from_file_location('fixedpair_preparation',"
                "'" + str(prep_path) + "')"), encoding='utf-8')
    spec = importlib.util.spec_from_file_location('asm_l2p', asm_path)
    asm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(asm)
    asm.promote('hi4d')                      # the function that contains both guards

    out = PROBE / 'data/native_v5_v1'
    conditions = sorted(out.glob('*_qwen.json'))
    print('promote() built', len(conditions), 'conditions')
    ok = len(conditions) == len(IDS)
    for f in conditions:
        spec_json = json.loads(f.read_text(encoding='utf-8'))
        order = spec_json.get('person_order')
        roles = [i['role'] for i in spec_json['images']]
        pid = spec_json['pair_id']
        rec = next(p['bank_record'] for p in sel['pairs'] if p['pair_id'] == pid)
        # Independent re-measurement: the condition's declared slot 0 must match what the source
        # silhouettes say right now, not merely repeat whatever the bank recorded.
        want = (int(rec['source_frame_id']), int(rec['target_frame_id']))
        measured = None
        for line in (REPO / 'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_train.jsonl'
                     ).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (row['source_frame_id'], row['target_frame_id']) == want and \
               str(row['camera_id']) == str(rec['camera_id']) and \
               (row['pair'], row['action']) == (rec['pair'], rec['action']):
                measured = measure_source_order(row['source_person_mask_A'],
                                                row['source_person_mask_B'])
                break
        declared_gap = (order.get('evidence') or {}).get('gap')
        print('   ', pid, '| roles', roles, '| slot0', order['slot0_identity'],
              '| bank left_actor', rec.get('left_actor'), '| re-measured',
              (measured or {}).get('left_actor'),
              '| gap assembler-measured', declared_gap, '| gap manifest-measured',
              (measured or {}).get('gap'))
        # Two gaps are measured from different mask sources (the V41 pipeline's `source_masks`
        # versus the manifest's `source_person_mask_A/B`), so there is nothing principled to bound
        # their difference -- demanding equality was a category error, and inventing a tolerance to
        # make it pass would be worse. The invariant is direction: both measurements must be
        # resolvable and name the same person as being on the left. The magnitudes are printed so a
        # reader can see them, not gated on.
        ok = (ok and order['slot0_identity'] == rec.get('left_actor')
              and measured is not None and measured.get('resolvable')
              and measured['left_actor'] == order['slot0_identity']
              and declared_gap is not None
              and roles[1:] == ['combined_pose', 'person_0_pose', 'person_1_pose'])

    after = snapshot(LIVE)
    print('\nlive pilot tree unchanged:', before == after, before[:12], after[:12])
    print('LOCK->PROMOTE CHAIN OK' if ok and before == after else 'CHAIN NOT OK')
    return 0 if (ok and before == after) else 1


if __name__ == '__main__':
    sys.exit(main())
