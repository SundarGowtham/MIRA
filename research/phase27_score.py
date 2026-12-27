#!/usr/bin/env python
"""
research/phase27_score.py -- checker validity for Phase 27 samples (a measurement, not a prediction;
docs/phases/PHASE27_PREREG.md 27A item 7). Uses the 22D/25C checker, research/phase22_common.Scorer
(`valid` = parsed and all five gates pass). Run with PYTHONHASHSEED=0.

  --arm on|off|filler   reads data/novelty/phase27/{arm}_astral.jsonl
                        writes data/novelty/phase27/scores_{arm}.jsonl  (one line per sample: target, child, valid)
Resume-safe: (target, child) pairs already scored are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

DATA = Path(os.environ.get("P27_DATA", REPO_ROOT / "data" / "novelty" / "phase27"))  # override for the mock test only
_S = None


def _init():
    global _S
    import warnings
    warnings.filterwarnings("ignore")
    from research.phase22_common import Scorer
    _S = Scorer()


def _score(job):
    t, k, c = job
    try:
        v = bool(_S.score(c, t)["valid"])
        err = None
    except Exception as e:  # noqa: BLE001
        v, err = False, repr(e)[:200]
    return {"target": t, "child": k, "valid": v, "error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["on", "off", "filler"])
    ap.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) - 4))
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("set PYTHONHASHSEED=0 for checker-scored runs")
    src, out = DATA / f"{a.arm}_astral.jsonl", DATA / f"scores_{a.arm}.jsonl"
    done = set()
    if out.exists():
        done = {(r["target"], r["child"]) for r in map(json.loads, out.open()) if r}
    jobs = []
    with src.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if (r["target"], r["child"]) not in done:
                    jobs.append((r["target"], r["child"], r["completion"]))
    print(f"{a.arm}: {len(jobs)} to score ({len(done)} already)", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex, out.open("a") as fo:
        for i, res in enumerate(ex.map(_score, jobs, chunksize=16)):
            fo.write(json.dumps(res) + "\n")
            if (i + 1) % 2000 == 0:
                fo.flush()
                print(f"{a.arm}: {i + 1}/{len(jobs)}", flush=True)
    print(f"{a.arm}: scoring done", flush=True)


if __name__ == "__main__":
    main()
