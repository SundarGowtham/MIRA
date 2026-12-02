#!/usr/bin/env bash
# Report 2 point. Waits (exit 4 = hold) until the 22A, 22D and 22B analyses are
# done AND Gowtham has replied OK (touch runs/phase22/OK_22C1). 22C-1 never
# starts without that file.
cd /users/gsundar/projects/MIRA
for n in a d b; do
  [ -f "runs/phase22/CPU_${n}.done" ] || { echo "waiting for analysis ${n}"; exit 4; }
done
[ -f runs/phase22/OK_22C1 ] || { echo "Report 2 is due; 22C-1 needs Gowtham's OK (touch runs/phase22/OK_22C1)"; exit 4; }
exit 0
