source scripts/phase27_stages/common.sh
for try in 1 2 3; do $PY -u data_curation/phase27_sample.py --job off 2>&1 | tee -a run_logs/phase27_off.log; rc=${PIPESTATUS[0]}; [ $rc -eq 0 ] && exit 0; sleep 60; done; exit $rc
