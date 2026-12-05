#!/usr/bin/env bash
# Phase 23A (CPU): parse caches, then the 23A analysis (waits for the prereg commit). Retries 3x.
#   tmux new -d -s phase23_cpu_23A 'bash scripts/run_phase23_cpu_23A.sh'
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0
notify() { curl -s -m 10 -d "$1" "https://ntfy.sh/mira-g5x7k2-status" >/dev/null 2>&1 || true; }
for step in parse a; do
  [ -f "runs/phase23/CPU_${step}.done" ] && continue
  for i in 1 2 3; do
    if nice -n 5 uv run python -u research/phase23_analysis.py "$step" >> run_logs/phase23_cpu_23A.log 2>&1; then
      date -u > "runs/phase23/CPU_${step}.done"; break
    fi
    notify "MIRA phase23: 23A step ${step} FAILED (try $i/3), see run_logs/phase23_cpu_23A.log"
    [ "$i" -eq 3 ] && exit 1; sleep 120
  done
done
notify "MIRA phase23: 23A CPU chain done"
