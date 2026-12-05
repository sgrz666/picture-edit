#!/usr/bin/env python3
"""Build the next Hi4D pilot from the purged v3 bank, without touching the current pilot.

Why this script exists: `prepare_qwen21_fixedpair_v5.lock()` writes `data/selection.json` into
`HROOT`, which is hardcoded to the live pilot dir, and the assembler's `promote('hi4d')` writes
`data/native_v5_v1` there too. Re-running either in place would overwrite existing artifacts
(forbidden) -- and the selection already in the live pilot is unusable anyway because its embedded
`bank_record` predates `left_actor`, so the fixed assembler refuses it.

The procedure therefore builds a *new* pilot root whose read-only inputs are symlinks to the current
one, and re-points the two scripts at it by patching their module text in a scratch copy (the shipped
functions run, not reimplementations). The chain was verified piece by piece on 2026-10-28:

  purge -> lock  : probe_lock_chain.py -- the purged sha still passes lock's fingerprint gate,
                   and the regenerated selection carries left_actor (113 purged rows available)
  selection -> promote : probe_pixel_proof.py -- conditions built, declaration guard executes,
                   and inverting the identity->slot map is rejected

Preconditions, all enforced before anything is written: the v3 train bank exists, the finisher
recorded PURGE_EXIT=0 and GATE_EXIT=0, and the target pilot dir does not exist yet.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path('/home/shangguanrz/project/pic-edit')
EXP = REPO / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
LIVE = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1')
BANK_V3 = EXP / 'v3_plan_a/prompts/hi4d_train_prompts_v2.jsonl'
FINISHER = EXP / 'v3_plan_a/logs/finisher.log'
SCHEMA_V3 = 'hi4d_pei2i_q4_plan_a_v3'
PILOT_IDS = ('train_pair12_highfive12_cam4_000011_000082',
             'train_pair12_highfive12_cam4_000011_000112')
# entries the new root must own because they are produced there
WRITTEN = {'native_v5_v1', 'selection.json'}


def gate_status() -> dict:
    if not FINISHER.exists():
        return {'purge_exit': None, 'gate_exit': None}
    text = FINISHER.read_text(encoding='utf-8', errors='replace')
    find = lambda key: (int(re.search(key + r'=(\d+)', text).group(1))
                        if re.search(key + r'=(\d+)', text) else None)
    return {'purge_exit': find('PURGE_EXIT'), 'gate_exit': find('GATE_EXIT')}


def patch_prep(dst: Path) -> Path:
    text = (REPO / 'scripts/data/prepare_qwen21_fixedpair_v5.py').read_text(encoding='utf-8')
    start = text.index('cases=[(TROOT,')
    end = text.index("'dual_4ref')]") + len("'dual_4ref')]")
    replacement = ("cases=[(Path('" + str(dst) + "'), Path('" + str(BANK_V3) + "'),\n"
                   "        (" + ', '.join(repr(i) for i in PILOT_IDS) + "),\n"
                   "        '" + SCHEMA_V3 + "', 'dual_4ref')]")
    out = text[:start] + replacement + text[end:]
    out = out.replace("HROOT=Path('" + str(LIVE) + "')",
                      "HROOT=Path('" + str(dst) + "')")
    assert "HROOT=Path('" + str(dst) + "')" in out, 'HROOT repoint failed'
    path = dst / '_prep_patched.py'
    path.write_text(out, encoding='utf-8')
    return path


def patch_asm(dst: Path) -> Path:
    text = (REPO / 'scripts/data/assemble_qwen21_fixedpair_v5.py').read_text(encoding='utf-8')
    # the assembler reaches the pilot root only through helpers(), so patch the provider it loads
    path = dst / '_asm_patched.py'
    path.write_text(text.replace(
        "def helpers():\n    spec=importlib.util.spec_from_file_location('fixedpair_preparation',"
        "ROOT/'scripts/data/prepare_qwen21_fixedpair_v5.py')",
        "def helpers():\n    spec=importlib.util.spec_from_file_location('fixedpair_preparation',"
        "'" + str(dst / '_prep_patched.py') + "')"), encoding='utf-8')
    assert str(dst / '_prep_patched.py') in path.read_text(encoding='utf-8'), 'helper repoint failed'
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dst', default='/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/'
                                     'hi4d-fixedpair-v5_20261028_v2')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--confirm-pilot-build', action='store_true')
    args = ap.parse_args()
    dst = Path(args.dst)

    status = gate_status()
    blockers = []
    if not BANK_V3.exists():
        blockers.append(f'v3 train bank not built yet: {BANK_V3}')
    if status['purge_exit'] != 0:
        blockers.append(f'finisher did not record PURGE_EXIT=0 (got {status["purge_exit"]})')
    if status['gate_exit'] != 0:
        blockers.append(f'finisher did not record GATE_EXIT=0 (got {status["gate_exit"]})')
    if dst.exists():
        blockers.append(f'target pilot dir already exists, refusing to overwrite: {dst}')
    for path in (LIVE / 'data/geometry_v3_v3', LIVE / 'data/body_local_v41_v1',
                 LIVE / 'data/observations_direct_v2'):
        if not path.exists():
            blockers.append(f'read-only input missing: {path}')

    print('target pilot :', dst)
    print('bank         :', BANK_V3, 'exists' if BANK_V3.exists() else 'MISSING')
    print('finisher     :', status)
    print('inputs linked:', [p.name for p in sorted((LIVE / 'data').iterdir())
                             if p.name not in WRITTEN])
    if blockers:
        print('\nNOT READY:')
        for b in blockers:
            print('  -', b)
        return 1
    if not args.apply or not args.confirm_pilot_build:
        print('\ndry run: would create the root, link inputs, then run lock() and promote(\'hi4d\') '
              'against it. Add --apply --confirm-pilot-build to build it.')
        return 0

    (dst / 'data').mkdir(parents=True)
    for entry in sorted((LIVE / 'data').iterdir()):
        if entry.name in WRITTEN:
            continue
        (dst / 'data' / entry.name).symlink_to(entry)

    import importlib.util
    # The patched copies sit outside the repo, and each one derives ROOT from its own location
    # (`Path(__file__).parents[2]`), so without this the `from src...` imports inside them resolve
    # against the scratch root instead of the repository.
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location('prep_new', patch_prep(dst))
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    prep.lock()
    sel = json.loads((dst / 'data/selection.json').read_text(encoding='utf-8'))
    print('selection pairs:', [(p['pair_id'], bool(p['bank_record'].get('left_actor')))
                               for p in sel['pairs']])
    if not all(p['bank_record'].get('left_actor') for p in sel['pairs']):
        print('selection has no left_actor -- aborting before assembly')
        return 1

    spec = importlib.util.spec_from_file_location('asm_new', patch_asm(dst))
    asm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(asm)
    asm.promote('hi4d')
    conditions = sorted(p.name for p in (dst / 'data/native_v5_v1').glob('*_qwen.json'))
    print('conditions built:', len(conditions), conditions[:4])
    print('BUILT -- never reuse this directory for a second run; pick a new --dst')
    return 0


if __name__ == '__main__':
    sys.exit(main())
