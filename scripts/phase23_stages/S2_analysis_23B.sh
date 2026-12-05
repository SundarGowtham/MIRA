#!/usr/bin/env bash
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0
[ -f results/phase23/p23b.json ] && exit 0
uv run python -u research/phase23_analysis.py b 2>&1 | tee -a run_logs/phase23_analysis_b.log
exit "${PIPESTATUS[0]}"
