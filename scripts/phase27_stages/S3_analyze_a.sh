source scripts/phase27_stages/common.sh
for arm in on off; do
  $PY -u research/phase27_score.py --arm $arm 2>&1 | grep -v Warning | tee -a run_logs/phase27_score.log; rc=${PIPESTATUS[0]}
  [ $rc -ne 0 ] && exit $rc
done
$PY -u research/phase27_analysis.py --block a 2>&1 | grep -v Warning | tee -a run_logs/phase27_analysis_a.log; rc=${PIPESTATUS[0]}
notify "MIRA phase27 27A analysis rc=$rc: $(python3 -c "import json;d=json.load(open('results/phase27/p27a.json'));print(d['holds'],d['outcome_row'])" 2>/dev/null)"
exit $rc
