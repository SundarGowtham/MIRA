#!/usr/bin/env bash
# 22C-1: gdpo-e1-novelty-rssft-full. scripts/run_gdpo_e1_novelty.sh = run_gdpo_e1.sh + --novelty-bonus;
# init sft-rssft-full, SAVE_TOTAL_LIMIT=1000 (as gdpo-e1-ranker-rssft-full). Only after OK_22C1.
set -u
cd /users/gsundar/projects/MIRA
export PYTHONPATH=.
[ -f runs/phase22/OK_22C1 ] || { echo "no OK for 22C-1"; exit 4; }
TAG=gdpo-e1-novelty-rssft-full
export RS_SFT_INIT=runs/sft-qlora-sft-rssft-full/final SAVE_TOTAL_LIMIT=1000
[ -f "$RS_SFT_INIT/adapter_model.safetensors" ] || { echo "missing $RS_SFT_INIT"; exit 1; }
uv run python - <<PY || exit 1
import sys
sys.argv = ["train.py","gdpo","--adapter","qlora","--model","Qwen/Qwen3-8B","--data-dir","data/rl_run3",
            "--data-prefix","rl3","--lora-r","16","--lora-alpha","32","--kl-beta","0.0","--scorer","ranker",
            "--validator-version","2","--novelty-bonus","--use-vllm","off","--max-steps","300",
            "--save-total-limit","1000","--seed","42","--tag","$TAG","--init-from","$RS_SFT_INIT","--fresh-restart"]
import train
a = train.parse_args()
assert a.novelty_bonus and a.save_total_limit == 1000 and a.scorer == "ranker" and a.validator_version == 2
print("22C-1 argv verified: novelty bonus on, ranker, validator v2, all checkpoints kept")
PY
bash scripts/run_gdpo_e1_novelty.sh "$TAG" 42 || exit 1
for c in 100 200 300; do
  [ -f "runs/gdpo-qlora-${TAG}/checkpoint-${c}/adapter_model.safetensors" ] || { echo "checkpoint-${c} missing"; exit 1; }
  [ -f "runs/phase22/novelty_counts_step${c}.json" ] || { echo "novelty counts for step ${c} missing"; exit 1; }
done
