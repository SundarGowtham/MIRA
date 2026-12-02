#!/usr/bin/env bash
# 22C-1 n32 sampling at steps 100/200/300, ASTRAL + held-out (Phase 20's sampler, new tags/paths)
set -u
cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PATH="$HOME/envs/mira-vllm/bin:$PATH"
python -u data_curation/phase22_c1_sampling.py 2>&1 | tee -a run_logs/phase22_c1_sampling.log
exit "${PIPESTATUS[0]}"
