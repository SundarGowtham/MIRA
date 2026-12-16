#!/usr/bin/env bash
# Phase 25 GPU chain, strictly sequential: 25A -> 25B -> 25C full run. No training.
#   tmux new -d -s phase25_chain 'bash scripts/run_phase25_chain.sh'
set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/envs/mira-vllm/bin/python
notify() { curl -s -m 10 -d "$1" "https://ntfy.sh/mira-g5x7k2-status" >/dev/null 2>&1 || true; }
for b in a b; do
  echo "=== 25${b^^} start $(date -u)" | tee -a run_logs/phase25_chain.log
  $PY -u research/phase25_tf.py --block $b 2>&1 | tee -a run_logs/phase25_25${b}.log
  rc=${PIPESTATUS[0]}; echo "=== 25${b^^} end rc=$rc $(date -u)" | tee -a run_logs/phase25_chain.log
  [ $rc -ne 0 ] && { notify "MIRA phase25: 25${b^^} FAILED rc=$rc; chain stopped"; exit $rc; }
done
echo "=== 25C start $(date -u)" | tee -a run_logs/phase25_chain.log
bash scripts/phase25_stages/S1_run_25C.sh
rc=$?; echo "=== 25C end rc=$rc $(date -u)" | tee -a run_logs/phase25_chain.log
notify "MIRA phase25 chain finished rc=$rc"
