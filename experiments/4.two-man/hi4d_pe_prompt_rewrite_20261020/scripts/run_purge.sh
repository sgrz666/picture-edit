#!/bin/bash
set -e
cd /home/shangguanrz/project/pic-edit
D='experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
tr -d '\r' < /tmp/purge_v3_text_defects.py > "$D/scripts/purge_v3_text_defects.py"
python3 -c "import ast;ast.parse(open('$D/scripts/purge_v3_text_defects.py').read());print('AST_OK')"
PY=~/nihaochen/envs/qwen21/bin/python
if [ -x "$PY" ]; then :; else PY=python3; fi
"$PY" "$D/scripts/purge_v3_text_defects.py" --exp-dir "$D/v3_plan_a" ${1:-}
