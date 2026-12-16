#!/usr/bin/env bash
# Phase 25C full run. Launch ONLY after the user clears Gate S25. Resume-safe.
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH="$HOME/envs/mira-vllm/bin:$PATH"
python -u data_curation/phase25_search.py --job run --arms e f 2>&1 | tee -a run_logs/phase25_25C_run.log
exit "${PIPESTATUS[0]}"
