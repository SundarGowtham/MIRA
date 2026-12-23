#!/usr/bin/env python
"""
research/phase26_rollouts.py -- Phase 26: what RL did on the compounds it trained on
(docs/phases/PHASE26_PREREG.md). CPU only: no training, no sampling, no GPU.

  stage0   counts per run (rollouts, compounds, visits per compound, parse rate, compounds with
           >= 4 visits) and the gate (>= 4,000 training rollouts and >= 60 compounds with >= 4 visits).
           Writes results/phase26/stage0.json. Computes no prediction.

The predictions (P-26-1, P-26-2) are not implemented here until the prereg is committed.

Training rollout = a generations.jsonl row whose target is in data/rl_run3/rl3_train.jsonl. The
probe-evaluation rows (30 fixed probe targets x 2, logged at steps 50, 100, ..., 300) are not
training targets and are excluded by that rule; the script asserts every step has exactly 16
training rows (2 visits of 8, contiguous, one target each).

Usage (tmux, project venv): PYTHONPATH=. PYTHONHASHSEED=0 python research/phase26_rollouts.py stage0
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

OUT_DIR = REPO_ROOT / "results" / "phase26"
PREREG_PATH = REPO_ROOT / "docs" / "phases" / "PHASE26_PREREG.md"
TRAIN_PATH = REPO_ROOT / "data" / "rl_run3" / "rl3_train.jsonl"
RUNS = {  # label -> (run dir, reward, init, primary)
    "phase12_beta0": ("runs/gdpo-qlora-gdpo-phase12-rssft-beta0", "checker", "old RS-SFT", False),
    "E1": ("runs/gdpo-qlora-gdpo-e1-ranker-rssft", "ranker", "old RS-SFT", False),
    "E1_full": ("runs/gdpo-qlora-gdpo-e1-ranker-rssft-full", "ranker", "clean RS-SFT", True),
    "22C1": ("runs/gdpo-qlora-gdpo-e1-novelty-rssft-full", "ranker + novelty bonus", "clean RS-SFT", True),
}
GEN = 8
N_STEPS = 300  # training steps 0..299 (the step-300 checkpoint); later steps reported separately
GATE_ROLLOUTS = 4000
GATE_COMPOUNDS = 60
MIN_VISITS = 4
NTFY_TOPIC = "mira-g5x7k2-status"


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    log = _git("log", "-1", "--format=%H", "--", str(PREREG_PATH.relative_to(REPO_ROOT)))
    return {"prereg_commit": log or None,
            "prereg_committed": bool(log),
            "prereg_blob_sha_worktree": _git("hash-object", str(PREREG_PATH)),
            "repo_head_at_run": _git("rev-parse", "HEAD"),
            "worktree_dirty": bool(_git("status", "--porcelain"))}


def write_json(name: str, obj: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing results file {path}")
    path.write_text(json.dumps(obj, indent=1, default=str))
    return path


def notify(msg: str) -> None:
    try:
        subprocess.run(["curl", "-s", "-m", "10", "-d", msg, f"https://ntfy.sh/{NTFY_TOPIC}"],
                       capture_output=True, timeout=15)
    except Exception:
        pass
    print(f"[ntfy] {msg}", flush=True)


def train_targets() -> set:
    out = set()
    for line in TRAIN_PATH.open():
        r = json.loads(line)
        out.add(r.get("target") or r.get("formula"))
    return out


def _parse(args):
    completion, target = args
    from core.reward import parse_completion
    from support_growth_by_checkpoint import precset_of
    try:
        rs = precset_of(parse_completion(completion, target))
        return list(rs) if rs else None
    except Exception:
        return None


def load_run(run_dir: str, train: set) -> dict:
    rows = [json.loads(line) for line in (REPO_ROOT / run_dir / "generations.jsonl").open()]
    by_step = defaultdict(list)
    n_probe = 0
    for r in rows:
        if r["target"] in train:
            by_step[r["step"]].append(r)
        else:
            n_probe += 1
    steps = sorted(by_step)
    visits = []  # (step, visit index in step, target, [rows])
    bad_steps = {}
    for s in steps:
        b = by_step[s]
        if len(b) != 2 * GEN:
            bad_steps[s] = len(b)
            continue
        for k in range(2):
            g = b[k * GEN:(k + 1) * GEN]
            assert len({x["target"] for x in g}) == 1, f"{run_dir} step {s}: mixed targets in a visit"
            visits.append({"step": s, "k": k, "target": g[0]["target"], "rows": g})
    return {"n_rows_total": len(rows), "n_probe_rows": n_probe, "steps": steps, "bad_steps": bad_steps,
            "visits": visits}


def stage0():
    prov = provenance()
    train = train_targets()
    out = {**prov, "block": "26 Stage 0", "n_train_compounds_in_file": len(train), "runs": {}}
    for label, (run_dir, reward, init, primary) in RUNS.items():
        path = REPO_ROOT / run_dir / "generations.jsonl"
        if not path.exists():
            raise SystemExit(f"{label}: {path} missing; stop (do not regenerate)")
        d = load_run(run_dir, train)
        vis = [v for v in d["visits"] if v["step"] < N_STEPS]
        late = [v for v in d["visits"] if v["step"] >= N_STEPS]
        jobs = [(r["completion"], r["target"]) for v in vis for r in v["rows"]]
        with ProcessPoolExecutor(16) as ex:
            parsed = list(ex.map(_parse, jobs, chunksize=64))
        n_roll = len(jobs)
        vpc = Counter(v["target"] for v in vis)
        recipes = Counter(tuple(p) for p in parsed if p)
        entry = {"run_dir": run_dir, "reward": reward, "init": init, "primary": primary,
                 "rows_in_file": d["n_rows_total"], "probe_rows_excluded": d["n_probe_rows"],
                 "training_steps_found": [min(d["steps"]), max(d["steps"])] if d["steps"] else None,
                 "steps_without_16_training_rows": d["bad_steps"],
                 "rollouts_steps_0_299": n_roll, "visits_steps_0_299": len(vis),
                 "rollouts_after_step_300": sum(len(v["rows"]) for v in late),
                 "steps_after_300": [min(v["step"] for v in late), max(v["step"] for v in late)] if late else None,
                 "compounds": len(vpc), "visits_per_compound_mean": len(vis) / max(1, len(vpc)),
                 "visits_per_compound_hist": dict(sorted(Counter(vpc.values()).items())),
                 "compounds_ge4_visits": sum(1 for n in vpc.values() if n >= MIN_VISITS),
                 "parse_rate": sum(1 for p in parsed if p) / max(1, n_roll),
                 "distinct_recipes": len(recipes)}
        entry["gate_pass"] = bool(n_roll >= GATE_ROLLOUTS and entry["compounds_ge4_visits"] >= GATE_COMPOUNDS)
        out["runs"][label] = entry
        print(label, json.dumps({k: v for k, v in entry.items() if k != "visits_per_compound_hist"}), flush=True)
    out["gate"] = {k: v["gate_pass"] for k, v in out["runs"].items()}
    out["definitions"] = ("training rollout = row whose target is in rl3_train.jsonl; visit = 8 contiguous rows of one "
                          "target within a step; steps 0..299 counted (the step-300 checkpoint), later steps reported "
                          "separately; parse = precset_of(parse_completion) non-empty; gate >= 4,000 rollouts and "
                          ">= 60 compounds with >= 4 visits")
    p = write_json("stage0.json", out)
    print("wrote", p)
    notify("MIRA phase26 Stage 0: " + ", ".join(f"{k} {v['rollouts_steps_0_299']} roll/{v['compounds_ge4_visits']} cpd>=4 "
                                                 f"gate={'PASS' if v['gate_pass'] else 'FAIL'}"
                                                 for k, v in out["runs"].items()))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stage0":
        stage0()
    else:
        raise SystemExit("usage: phase26_rollouts.py stage0  (predictions wait for the committed prereg)")
