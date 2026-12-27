#!/usr/bin/env bash
# Phase 27 Gate S27: generation (4 compounds x 16 per arm, ON then OFF) then the gate report. No training.
#   tmux new -d -s phase27_gate 'bash scripts/run_phase27_gate.sh'
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$HOME/envs/mira-vllm/bin:$PATH
PY=$HOME/envs/mira-vllm/bin/python
notify() { curl -s -m 10 -d "$1" "https://ntfy.sh/mira-g5x7k2-status" >/dev/null 2>&1 || true; }
echo "=== gate gen start $(date -u)" | tee -a run_logs/phase27_gate.log
$PY -u data_curation/phase27_sample.py --job gate 2>&1 | tee -a run_logs/phase27_gate.log
rc=${PIPESTATUS[0]}; [ $rc -ne 0 ] && { notify "MIRA phase27 gate generation FAILED rc=$rc"; exit $rc; }
$PY -u research/phase27_gate.py 2>&1 | tee -a run_logs/phase27_gate.log
rc=${PIPESTATUS[0]}; echo "=== gate end rc=$rc $(date -u)" | tee -a run_logs/phase27_gate.log
notify "MIRA phase27 Gate S27 finished rc=$rc"
