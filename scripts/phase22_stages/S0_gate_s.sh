#!/usr/bin/env bash
# Gate S: children's parse rate on 4 targets >= 0.70, else exit 2 with 5 examples
set -u
cd /users/gsundar/projects/MIRA
bash scripts/phase22_stages/_gen.sh gate_s || exit 1
uv run python research/phase22_gate_s.py
