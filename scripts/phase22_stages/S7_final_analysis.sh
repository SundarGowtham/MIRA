#!/usr/bin/env bash
set -u
cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0
for n in a d b; do [ -f "runs/phase22/CPU_${n}.done" ] || { echo "analysis ${n} not done"; exit 4; }; done
[ -f results/phase22/p22c1.json ] || { uv run python -u research/phase22_analysis.py c1 2>&1 | tee -a run_logs/phase22_final.log; [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1; }
[ -f results/phase22/summary.json ] || { uv run python -u research/phase22_analysis.py report 2>&1 | tee -a run_logs/phase22_final.log; [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1; }
