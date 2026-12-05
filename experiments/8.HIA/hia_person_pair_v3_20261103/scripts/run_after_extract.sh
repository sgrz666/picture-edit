#!/usr/bin/env bash
# HIA v3: wait for full extraction, then migrate -> finalize -> verify.
set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="/data/shangguanrz/pic-edit-runtime/hia_v2_20261026/env/bin/python"
OUT="/data/shangguanrz/data(to-train)/hia"
LOG_DIR="${EXP_DIR}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/after_extract_${STAMP}.log"
DONE="${LOG_DIR}/after_extract_DONE"
ABORT="${LOG_DIR}/after_extract_ABORT"
rm -f "${DONE}" "${ABORT}"

cd "${EXP_DIR}"
export PYTHONPATH="${EXP_DIR}/scripts:${EXP_DIR}/source"
export CUDA_VISIBLE_DEVICES=0

echo "[$(date -Is)] waiting for extraction process" | tee -a "${LOG}"
while pgrep -f "v3_run.py --stage extract" >/dev/null 2>&1; do
  sleep 300
done
echo "[$(date -Is)] extraction process ended" | tee -a "${LOG}"

LATEST_SUMMARY="$(ls -t "${OUT}"/dense_pool/run_summary_*.json 2>/dev/null | head -1 || true)"
if [ -z "${LATEST_SUMMARY}" ]; then
  echo "ABORT: no run_summary found" | tee -a "${LOG}"
  touch "${ABORT}"
  exit 1
fi
echo "[$(date -Is)] run summary: ${LATEST_SUMMARY}" | tee -a "${LOG}"
"${PY}" - "${LATEST_SUMMARY}" "${OUT}" <<'PY' >> "${LOG}" 2>&1
import glob, json, sys
summary = json.load(open(sys.argv[1]))
out = sys.argv[2]
records = len(glob.glob(out + "/dense_pool/records/*.json"))
print(json.dumps({"errors": summary.get("errors"), "videos": summary.get("videos"),
                  "records": records, "elapsed_sec": summary.get("elapsed_sec")}, ensure_ascii=False))
if summary.get("errors"):
    raise SystemExit(2)
if records < 25000:
    raise SystemExit(3)
PY
STATUS=$?
if [ "${STATUS}" != "0" ]; then
  echo "ABORT: extraction errors or incomplete records (status ${STATUS})" | tee -a "${LOG}"
  touch "${ABORT}"
  exit 1
fi

echo "[$(date -Is)] migrate" | tee -a "${LOG}"
"${PY}" -u scripts/v3_run.py --stage migrate >> "${LOG}" 2>&1

echo "[$(date -Is)] finalize" | tee -a "${LOG}"
"${PY}" -u scripts/v3_run.py --stage finalize --expected-records 25000 >> "${LOG}" 2>&1

echo "[$(date -Is)] verify" | tee -a "${LOG}"
"${PY}" -u scripts/v3_run.py --stage verify >> "${LOG}" 2>&1

echo "[$(date -Is)] all stages completed" | tee -a "${LOG}"
touch "${DONE}"
