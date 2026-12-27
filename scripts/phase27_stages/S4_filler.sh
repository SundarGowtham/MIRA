source scripts/phase27_stages/common.sh
go=$(python3 -c "import json;print(json.load(open('results/phase27/p27a.json'))['go_27B_by_rule'])")
echo "go_27B_by_rule=$go" | tee -a run_logs/phase27_chain.log
[ "$go" = "True" ] || exit 99
for try in 1 2 3; do $PY -u data_curation/phase27_sample.py --job filler 2>&1 | tee -a run_logs/phase27_filler.log; rc=${PIPESTATUS[0]}; [ $rc -eq 0 ] && exit 0; sleep 60; done; exit $rc
