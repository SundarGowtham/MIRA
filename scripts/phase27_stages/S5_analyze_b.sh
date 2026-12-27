source scripts/phase27_stages/common.sh
$PY -u research/phase27_score.py --arm filler 2>&1 | grep -v Warning | tee -a run_logs/phase27_score.log; rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && exit $rc
$PY -u research/phase27_analysis.py --block b 2>&1 | grep -v Warning | tee -a run_logs/phase27_analysis_b.log; exit ${PIPESTATUS[0]}
