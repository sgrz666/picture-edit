#!/usr/bin/env bash
# Re-run the independent audit judges against the remediated (v2) Hi4D prompt bank.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python

"$PY" scripts/audit_prompt_geometry.py --out reaudit_v2_geom || { echo STEP1_FAIL; exit 1; }
"$PY" scripts/audit_report_20261027.py --dirs reaudit_v2_geom --out reaudit_v2_scored   --review-batches 6 --review-batch 24 || { echo STEP2_FAIL; exit 1; }
"$PY" scripts/audit_claim2_20261027.py   --in report/reaudit_v2_scored/audit_items_scored.jsonl --out report/reaudit_v2_claim2   || { echo STEP3_FAIL; exit 1; }
"$PY" scripts/audit_contact_claims.py --out reaudit_v2_contact   --scored report/reaudit_v2_scored/audit_items_scored.jsonl || { echo STEP4_FAIL; exit 1; }
echo REAUDIT_V2_DONE
