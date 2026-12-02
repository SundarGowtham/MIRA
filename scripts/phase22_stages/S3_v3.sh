#!/usr/bin/env bash
# 22B V3: Eureka-style program search (GPU, vLLM env); resume-safe by round
set -u
cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PATH="$HOME/envs/mira-vllm/bin:$PATH"
[ -f results/phase22/_22b_features.json ] || { PYTHONPATH=. uv run python research/phase22_verifier.py features || exit 1; }
python -u data_curation/phase22_eureka.py 2>&1 | tee -a run_logs/phase22_v3.log
exit "${PIPESTATUS[0]}"
