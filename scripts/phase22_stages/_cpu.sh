#!/usr/bin/env bash
# Launch one CPU analysis in its own tmux session (non-blocking for the GPU chain).
# Marker runs/phase22/CPU_<name>.done on success; retries 3x; ntfy on failure.
#   bash _cpu.sh <name> <phase22_analysis.py subcommand>
set -u
cd /users/gsundar/projects/MIRA
NAME="$1"; CMD="$2"
[ -f "runs/phase22/CPU_${NAME}.done" ] && exit 0
tmux has-session -t "phase22_cpu_${NAME}" 2>/dev/null && exit 0
tmux new -d -s "phase22_cpu_${NAME}" "cd /users/gsundar/projects/MIRA && export PYTHONPATH=. PYTHONHASHSEED=0 && \
for i in 1 2 3; do uv run python -u research/phase22_analysis.py ${CMD} >> run_logs/phase22_cpu_${NAME}.log 2>&1 && { date -u > runs/phase22/CPU_${NAME}.done; curl -s -m 10 -d 'MIRA phase22: analysis ${NAME} done' https://ntfy.sh/mira-g5x7k2-status >/dev/null; break; }; \
curl -s -m 10 -d \"MIRA phase22: analysis ${NAME} FAILED (try \$i/3), see run_logs/phase22_cpu_${NAME}.log\" https://ntfy.sh/mira-g5x7k2-status >/dev/null; sleep 120; done"
exit 0
