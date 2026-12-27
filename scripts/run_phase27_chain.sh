#!/usr/bin/env bash
# Phase 27 chain, strictly sequential (prereg commit 900e66f): S1 27A ON -> S2 27A OFF -> S3 score+analyze 27A
# -> S4 27B (FILLER, only if the S3 analysis says P-27A-1,2,3,5 hold) -> S5 analyze 27B. No training.
#   tmux new -d -s phase27_chain 'bash scripts/run_phase27_chain.sh'
cd /users/gsundar/projects/MIRA
source scripts/phase27_stages/common.sh
for st in S1_on S2_off S3_analyze_a S4_filler S5_analyze_b; do
  f=scripts/phase27_stages/$st.sh
  echo "=== $st start $(date -u)" | tee -a run_logs/phase27_chain.log
  [ -f $f ] || { echo "missing $f" | tee -a run_logs/phase27_chain.log; notify "MIRA phase27: stage $st missing; chain stopped"; exit 2; }
  bash $f; rc=$?
  echo "=== $st end rc=$rc $(date -u)" | tee -a run_logs/phase27_chain.log
  [ $rc -eq 99 ] && { notify "MIRA phase27: 27B not run (gate rule); chain done after $st"; exit 0; }
  [ $rc -ne 0 ] && { notify "MIRA phase27: $st FAILED rc=$rc; chain stopped"; exit $rc; }
done
notify "MIRA phase27 chain COMPLETE"
