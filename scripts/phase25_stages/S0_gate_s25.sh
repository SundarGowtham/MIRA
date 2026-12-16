#!/usr/bin/env bash
# Phase 25 Gate S25 (docs/phases/PHASE25_PREREG.md). GPU, sampling only, no training.
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH="$HOME/envs/mira-vllm/bin:$PATH"
python -u data_curation/phase25_search.py --job gate --arms e f 2>&1 | tee -a run_logs/phase25_gate_s25.log
rc=${PIPESTATUS[0]}; echo "EXIT=$rc" | tee -a run_logs/phase25_gate_s25.log; exit $rc
