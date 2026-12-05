#!/usr/bin/env bash
# Phase 23 chain (docs/phases/PHASE23_PREREG.md). Resume-safe: each stage writes
# runs/phase23/STAGE_<name>.done and is skipped on rerun. ntfy on every stage end/failure.
# Exit codes of a stage body: 0 done; 2 GATE FAILED (chain stops); else retried 3x.
#   tmux new -d -s phase23_chain 'bash scripts/run_phase23_chain.sh'
set -u
cd /users/gsundar/projects/MIRA
mkdir -p run_logs runs/phase23
LOG=run_logs/phase23_chain.log
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0
notify() { curl -s -m 10 -d "$1" "https://ntfy.sh/mira-g5x7k2-status" >/dev/null 2>&1 || true; }
STAGES=(S0_gate S1_run_23B S2_analysis_23B)
run_stage() {
  local st="$1" marker="runs/phase23/STAGE_$1.done" body="scripts/phase23_stages/$1.sh"
  [ -f "$marker" ] && { echo "[chain] skip ${st} (done)" | tee -a "$LOG"; return 0; }
  local attempt=1
  while true; do
    echo "[chain] === ${st} start (attempt ${attempt}) $(date -u) ===" | tee -a "$LOG"
    bash "$body" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then
      date -u > "$marker"; echo "[chain] === ${st} done $(date -u) ===" | tee -a "$LOG"
      notify "MIRA phase23: stage ${st} done"; return 0
    elif [ "$rc" -eq 2 ]; then
      notify "MIRA phase23: stage ${st} GATE FAILED. Chain stopped; see run_logs/phase23_chain.log"; exit 2
    else
      notify "MIRA phase23: stage ${st} FAILED rc=${rc} (attempt ${attempt}/3)"
      [ "$attempt" -ge 3 ] && { notify "MIRA phase23: stage ${st} failed 3 times. Chain stopped."; exit 1; }
      attempt=$((attempt + 1)); sleep 60
    fi
  done
}
notify "MIRA phase23: chain started"
for st in "${STAGES[@]}"; do run_stage "$st"; done
notify "MIRA phase23: chain COMPLETE"
