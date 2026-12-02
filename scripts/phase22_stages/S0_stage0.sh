#!/usr/bin/env bash
cd /users/gsundar/projects/MIRA
PYTHONPATH=. uv run python research/phase22_stage0.py 2>&1 | grep -v -i warn
exit ${PIPESTATUS[0]}
