#!/usr/bin/env bash
# Phase 22 chain (docs/phases/PHASE22_PREREG.md). Resume-safe: each stage
# writes runs/phase22/STAGE_<name>.done and is skipped on rerun. ntfy ping at
# the end of every stage and on every failure.
#
# Each stage body is scripts/phase22_stages/<name>.sh, read fresh when the
# stage starts; a missing body is waited for (ping every 2 h), so later
# stages can be written while earlier ones run.
#
# Exit codes of a stage body: 0 done; 2 GATE FAILED (chain stops, pings, waits
# for a human); 4 HOLD (waiting for Gowtham's OK or for an input; retried every
# 30 min, ping every 2 h); anything else = error, retried up to 3 times
# (60 s apart) before the chain stops.
#
#   tmux new -d -s phase22_chain 'bash scripts/run_phase22_chain.sh'
set -u
cd /users/gsundar/projects/MIRA
mkdir -p run_logs runs/phase22
LOG=run_logs/phase22_chain.log
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0
notify() { curl -s -m 10 -d "$1" "https://ntfy.sh/mira-g5x7k2-status" >/dev/null 2>&1 || true; }

STAGES=(
  S0_gate_s
  S0_stage0
  S1_search
  S1_floor
  S1_analysis_22A
  S2_d1024
  S2_analysis_22D
  S3_v3
  S3_analysis_22B
  S4_report2_hold
  S5_rl_22C1
  S5_sample_22C1
  S6_22C2
  S7_final_analysis
)

run_stage() {
  local st="$1" marker="runs/phase22/STAGE_$1.done" body="scripts/phase22_stages/$1.sh"
  [ -f "$marker" ] && { echo "[chain] skip ${st} (done)" | tee -a "$LOG"; return 0; }
  local waited=0
  while [ ! -f "$body" ]; do
    [ $((waited % 7200)) -eq 0 ] && notify "MIRA phase22: stage ${st} waiting for its script"
    sleep 300; waited=$((waited + 300))
  done
  local attempt=1 hold=0
  while true; do
    echo "[chain] === ${st} start (attempt ${attempt}) $(date -u) ===" | tee -a "$LOG"
    bash "$body" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then
      date -u > "$marker"
      echo "[chain] === ${st} done $(date -u) ===" | tee -a "$LOG"
      notify "MIRA phase22: stage ${st} done"
      return 0
    elif [ "$rc" -eq 2 ]; then
      echo "[chain] ${st} GATE FAILED $(date -u)" | tee -a "$LOG"
      notify "MIRA phase22: stage ${st} GATE FAILED. Chain stopped; see run_logs/phase22_chain.log"
      exit 2
    elif [ "$rc" -eq 4 ]; then
      [ $((hold % 4)) -eq 0 ] && notify "MIRA phase22: stage ${st} on HOLD (needs Gowtham's OK or an input); rechecking every 30 min"
      hold=$((hold + 1)); sleep 1800
    else
      echo "[chain] ${st} FAILED rc=${rc} (attempt ${attempt}) $(date -u)" | tee -a "$LOG"
      notify "MIRA phase22: stage ${st} FAILED rc=${rc} (attempt ${attempt}/3)"
      [ "$attempt" -ge 3 ] && { notify "MIRA phase22: stage ${st} failed 3 times. Chain stopped."; exit 1; }
      attempt=$((attempt + 1)); sleep 60
    fi
  done
}

notify "MIRA phase22: chain started"
for st in "${STAGES[@]}"; do run_stage "$st"; done
notify "MIRA phase22: chain COMPLETE"
