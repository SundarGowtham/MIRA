#!/usr/bin/env bash
# 22C-2 runs ONLY if P-22B-1 passes, and then needs Gowtham's OK (hold).
cd /users/gsundar/projects/MIRA
P=$(python3 -c "import json;print(json.load(open('results/phase22/p22b.json'))['P_22B_1']['passes'])")
if [ "$P" != "True" ]; then echo "22C-2 skipped: P-22B-1 did not pass (see results/phase22/p22b.json)"; exit 0; fi
echo "P-22B-1 passed: 22C-2 needs Gowtham's OK and its stage code"; exit 4
