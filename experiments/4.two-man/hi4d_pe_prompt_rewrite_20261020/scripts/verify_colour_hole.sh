#!/bin/bash
# Verify the appositive colour hole is closed: fresh copy from the live (unpurged) tree, purge it,
# then re-measure with the independent broad scan and check the one record that used to slip through.
set -u
cd /home/shangguanrz/project/pic-edit || exit 1
E='experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
V3="$E/v3_plan_a"
PY="$HOME/nihaochen/envs/qwen21/bin/python"
T=/tmp/v3_purge_test2

echo "=== tests (expect 17)"
"$PY" -m pytest tests/test_hi4d_person_order.py -q 2>&1 | tail -3

rm -rf "$T"; mkdir -p "$T/records" "$T/prompts"
cp -r "$V3/records/test" "$V3/records/val" "$T/records/"
cp "$V3"/prompts/hi4d_test_prompts_v2.jsonl "$V3"/prompts/hi4d_val_prompts_v2.jsonl \
   "$V3"/prompts/test.jsonl "$V3"/prompts/val.jsonl "$T/prompts/"
echo "=== fresh copy: $(ls $T/records/*/*.json | wc -l) records"

"$PY" "$E/scripts/purge_v3_text_defects.py" --exp-dir "$T" --apply > /tmp/purge2.log 2>&1
echo "PURGE_EXIT=$?"; grep -E '"rules|records_changed|residual' /tmp/purge2.log | head -8

echo "=== independent broad scan on the freshly purged copy"
"$PY" "$E/scripts/audit_contamination_20261028.py" --exp-dir "$T" \
  --out contamination_probe --expect-records 1200 > /tmp/scan2.log 2>&1
echo "SCAN_EXIT=$?"
"$PY" - <<'PY'
import json, sys
sys.path.insert(0, '/home/shangguanrz/project/pic-edit')
from src.pose_control.qwen21_full.native_v5 import person_order as po
raw = open('/tmp/scan2.log').read().split('--- examples ---')[0]
s = json.loads(raw)
print('  n=', s['n'], 'rates=', s['rates'])
bank = []
for name in ('hi4d_test_prompts_v2.jsonl', 'hi4d_val_prompts_v2.jsonl'):
    bank += [json.loads(l) for l in open('/tmp/v3_purge_test2/prompts/' + name) if l.strip()]
pid = 'val_pair22_kiss22_cam4_000054_000017'
row = next((r for r in bank if r['pair_id'] == pid), None)
if row:
    print('  previously-missed record now:', po.slot_colour_claims(row['compiled_prompt_inference']))
    i = row['compiled_prompt_inference'].find('<image3>')
    print('  snippet:', row['compiled_prompt_inference'][max(0, i - 45):i + 65])
else:
    print('  record not found in the copied banks:', pid)
PY
