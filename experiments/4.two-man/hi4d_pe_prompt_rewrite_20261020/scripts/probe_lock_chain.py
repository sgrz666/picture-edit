"""Run the real selector `lock()` against the purged v3 bank, in an isolated pilot root.

This is the tail of the plan that the audit broke: `lock()` writes `selection.json` into `HROOT`
(the live pilot dir) and the pilot selection it produced earlier carries a `bank_record` without
`left_actor`, which the fixed assembler refuses by design. So before trusting "purge -> lock ->
promote", this probe answers three things with the shipped code, not a reimplementation:

1. does the purged text still pass lock's fingerprint gate (`schema` + `compiled_prompt_inference_sha256`)?
2. does the regenerated selection carry `left_actor`, i.e. will the assembler accept it?
3. does each regenerated record also pass the ordering invariant and the text gate?

Nothing here may touch the live pilot tree or the TikTok case: the whole `cases=[...]` literal is
replaced with one Hi4D case pointed at a probe root under /data/shangguanrz/ (the repo hard-requires
new V5 assets to live there), and the live tree's file listing is snapshotted before and after.
"""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path('/home/shangguanrz/project/pic-edit')
PREP = REPO / 'scripts/data/prepare_qwen21_fixedpair_v5.py'
BANK = Path('/tmp/v3_purge_test/prompts/test.jsonl')
PROBE = Path('/data/shangguanrz/_probe_lock_chain_20261028')
MANIFESTS = REPO / 'datasets/Hi4D_pilot_v1/final_manifests'

sys.path.insert(0, str(REPO))
from src.pose_control.qwen21_full.native_v5.person_order import (  # noqa: E402
    PersonOrderError, resolve_slot_identities, verify_condition, slot_contract_problems)

START = 'cases=[(TROOT,'
END = "'dual_4ref')]"


def snapshot(root: Path) -> str:
    return subprocess.run(
        ['bash', '-c', f'find "{root}" -maxdepth 3 -type f -printf \'%p %T@ %s\\n\' | sort | sha1sum'],
        capture_output=True, text=True).stdout.strip()


def pick_rows(n=2):
    rows = [json.loads(l) for l in BANK.read_text(encoding='utf-8').splitlines() if l.strip()]
    orderable = [r for r in rows if (r.get('source_order') or {}).get('resolvable')
                 and r.get('left_actor')]
    # Rows the purge actually rewrote are the interesting case: lock() re-checks
    # sha256(compiled_prompt_inference) against compiled_prompt_inference_sha256, so if the purge's
    # recomputed sha were wrong, selection would become impossible -- picking untouched rows would
    # hide exactly that.
    purged = [r for r in orderable if r.get('text_purge')]
    chosen, pools = [], [('purged', purged), ('untouched', orderable)]
    for name, pool in pools:
        for r in pool:
            if len(chosen) < n and r not in chosen:
                chosen.append(r)
    print(f'purged-and-orderable rows available: {len(purged)}')
    return chosen, len(rows), len(orderable)


def main():
    chosen, total, orderable = pick_rows()
    print(f'bank rows {total}, orderable {orderable}, probing {len(chosen)} pairs:')
    for r in chosen:
        print('  ', r['pair_id'], 'left_actor', r['left_actor'],
              'purged', bool(r.get('text_purge')))

    live_pilot = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual')
    before = snapshot(live_pilot)

    text = PREP.read_text(encoding='utf-8')
    i, j = text.index(START), text.index(END) + len(END)
    ids = ', '.join(repr(r['pair_id']) for r in chosen)
    replacement = ("cases=[(Path('" + str(PROBE) + "'), Path('" + str(BANK) + "'),\n"
                   "        (" + ids + "),\n"
                   "        'hi4d_pei2i_q4_plan_a_v3', 'dual_4ref')]")
    patched = text[:i] + replacement + text[j:]
    assert 'TROOT' not in patched.split('def lock')[1].split('def ')[0], \
        'the TikTok case survived the patch -- would write into another pilot tree'
    (PROBE / 'data').mkdir(parents=True, exist_ok=True)
    copy = PROBE / 'prep_patched.py'
    copy.write_text(patched, encoding='utf-8')

    spec = importlib.util.spec_from_file_location('prep_lock_probe', copy)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.lock()                                   # the shipped function, not a reimplementation
    sel = json.loads((PROBE / 'data/selection.json').read_text(encoding='utf-8'))
    print('lock() wrote selection.json with', len(sel['pairs']), 'pairs; bank recorded at',
          sel['bank']['path'].split('/')[-2:], 'sha', sel['bank']['sha256'][:12])
    print('bank sha matches the purged file:',
          sel['bank']['sha256'] == hashlib.sha256(BANK.read_bytes()).hexdigest())

    index = {}
    for f in sorted(MANIFESTS.glob('pairs_1500_*.jsonl')):
        for line in f.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                index[(row['pair'], row['action'], row['camera_id'],
                       row['source_frame_id'], row['target_frame_id'])] = row

    ok = True
    for pair in sel['pairs']:
        rec = pair['bank_record']
        print('===', pair['pair_id'], '| role', pair['role'],
              '| selection carries left_actor:', bool(rec.get('left_actor')))
        if not rec.get('left_actor'):
            ok = False
            continue
        key = (rec['pair'], rec['action'], rec['camera_id'],
               int(rec['source_frame_id']), int(rec['target_frame_id']))
        row = index.get(key)
        if row is None:
            print('    manifest row missing -- cannot re-measure the order')
            ok = False
            continue
        try:
            ids = resolve_slot_identities(rec, row['source_person_mask_A'],
                                          row['source_person_mask_B'])
        except PersonOrderError as error:
            print('    assembler would REJECT this selection entry:', str(error)[:200])
            ok = False
            continue
        hard = verify_condition(pair['prompt'], ids)
        colour = slot_contract_problems(pair['prompt'])
        print('    accepted: slot0 =', ids['slot0_identity'], '| measured gap',
              ids['evidence']['gap'], '| hard', hard, '| colour', colour)
        ok = ok and not hard and not colour

    after = snapshot(live_pilot)
    print('\nlive pilot tree unchanged:', before == after)
    print('CHAIN VERIFIED' if ok and before == after else 'CHAIN NOT VERIFIED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
