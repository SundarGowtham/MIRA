#!/usr/bin/env bash
# run one GPU generation job of data_curation/phase22_search.py (resume-safe) in the vLLM env
set -u
cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PATH="$HOME/envs/mira-vllm/bin:$PATH"
while tmux has-session -t phase22_gate_s 2>/dev/null; do sleep 60; done   # never two vLLMs at once
python -u data_curation/phase22_search.py --job "$1" 2>&1 | tee -a "run_logs/phase22_gen_$1.log"
exit "${PIPESTATUS[0]}"
