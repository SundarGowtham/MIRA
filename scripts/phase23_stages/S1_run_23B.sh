#!/usr/bin/env bash
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0 PATH="$HOME/envs/mira-vllm/bin:$PATH"
python -u data_curation/phase23_search.py --job run 2>&1 | tee -a run_logs/phase23_gen_run.log
exit "${PIPESTATUS[0]}"
