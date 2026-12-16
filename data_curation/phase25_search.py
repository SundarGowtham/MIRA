#!/usr/bin/env python
"""
data_curation/phase25_search.py -- Phase 25C generation (docs/phases/PHASE25_PREREG.md).

23B's harness unchanged (data_curation/phase23_search.py: build_child,
SWAP_PROMPT, parent selection "R", Gen, Scorer, seeds), with two new arms:
  arm e  Y ~ uniform(pool_e): arm (c)'s pool & atoms Base writes for another ASTRAL target
  arm f  Y ~ uniform(pool_f): arm (c)'s pool & one-element periodic-neighbor analogs
Pools are read from data/novelty/phase25/pools.json (written by research/phase25_pools.py).
Generation 0 is 23B's stored data/novelty/phase23/s{seed}_gen0.jsonl, read only.
Arms that failed Gate C0 are not sampled (--arms).

Jobs:
  gate  Gate S25: seed 2311, first 2 ASTRAL targets, one child generation per arm
        -> runs/phase25/gate_s25.json; exit 2 if any arm's parse rate < 0.70.
  run   all 35 targets x seeds 2311-2313 x 8 generations x 8 children; resume-safe.

Usage (mira-vllm env, PYTHONPATH=.):  python data_curation/phase25_search.py --job gate --arms e f
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

from data_curation.phase22_search import Gen, append_rows, parent_view, pick_parents, read_rows, seed_for, slim  # noqa: E402
from data_curation.phase23_search import N_CHILDREN, N_GENS, build_child  # noqa: E402
from research.phase22_common import Scorer, astral_targets  # noqa: E402
from research.phase22_prompts import TASK_PROMPT  # noqa: E402
from research.phase25_common import DATA_DIR, P23_DATA, SEEDS_25C, STAGE_DIR, notify, provenance  # noqa: E402

ARM_OFFSET = {"e": 3000, "f": 4000}


def gen0_rows(seed: int) -> list[dict]:
    p = P23_DATA / f"s{seed}_gen0.jsonl"
    rows = read_rows(p)
    assert rows, f"missing 23B generation 0: {p}"
    return rows


def arm_path(d: Path, seed: int, arm: str) -> Path:
    return d / f"s{seed}_{arm}.jsonl"


def load_pools(arms) -> dict:
    pools = json.loads((DATA_DIR / "pools.json").read_text())["pools"]
    return {a: pools[a] for a in arms}


def run_generations(gen, scorer, targets, seeds, d: Path, arms, n_gens=N_GENS, tag="phase25 25C"):
    pools = load_pools(arms)
    all_t = astral_targets()
    g0 = {s: gen0_rows(s) for s in seeds}
    for g in range(1, n_gens + 1):
        prompts, sds, keys = [], [], []
        for seed in seeds:
            for arm in arms:
                rows_arm = read_rows(arm_path(d, seed, arm))
                if any(r["gen"] == g for r in rows_arm):
                    continue
                for t in targets:
                    i = all_t.index(t)  # same target index as 23B's seeds
                    hist = [dict(r) for r in g0[seed] if r["target"] == t] + [r for r in rows_arm if r["target"] == t]
                    for r in hist:
                        r.setdefault("arm", "gen0")
                    rng = random.Random(f"phase23|{seed}|{arm}|{t}|gen{g}")
                    parents, mode = pick_parents("R", hist, rng)
                    for c in range(N_CHILDREN):
                        if parents:
                            p, pv, swap = build_child(arm, t, parents, rng, pools)
                        else:
                            p, pv, swap = TASK_PROMPT(t), None, None
                        prompts.append(p)
                        sds.append(seed_for(seed, i, g, c) + ARM_OFFSET[arm])
                        keys.append((seed, arm, t, c, pv, mode, swap, [parent_view(x) for x in parents]))
        if not prompts:
            continue
        t0 = time.time()
        outs = gen.run(prompts, sds)
        grouped = {}
        for (seed, arm, t, c, pv, mode, swap, gp), o in zip(keys, outs):
            s = slim(scorer.score(o["completion"], t))
            row = {"target": t, "set": "astral", "seed": seed, "arm": arm, "gen": g, "child": c,
                   "prompt_kind": ("swap" if swap and not swap.get("fallback_no_swap") else
                                   ("mutation" if pv else "task")),
                   "parents": pv, "selection": mode, "generation_parents": gp, "swap": swap,
                   "kept_y": (swap["y"] in (s["recipe"] or [])) if swap and swap.get("y") else None,
                   **o, **s, "meta": gen.meta}
            grouped.setdefault((seed, arm), []).append(row)
        msg = []
        for (seed, arm), rows in sorted(grouped.items()):
            append_rows(arm_path(d, seed, arm), rows)
            msg.append(f"s{seed}{arm} parse {sum(r['parsed'] for r in rows) / len(rows):.2f} "
                       f"valid {sum(r['valid'] for r in rows) / len(rows):.2f}")
        print(f"gen {g}: {len(prompts)} calls in {(time.time() - t0) / 60:.1f} min; " + "; ".join(msg), flush=True)
        notify(f"MIRA {tag}: generation {g}/{n_gens} done ({len(prompts)} calls). " + "; ".join(msg[:4]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["gate", "run"])
    ap.add_argument("--arms", nargs="+", default=["e", "f"], choices=["e", "f"])
    a = ap.parse_args()
    prov = provenance()
    targets = astral_targets()
    gen = Gen()
    scorer = Scorer()
    if a.job == "gate":
        d = STAGE_DIR / "gate_s"
        d.mkdir(parents=True, exist_ok=True)
        tg = targets[:2]
        run_generations(gen, scorer, tg, [SEEDS_25C[0]], d, a.arms, n_gens=1, tag="phase25 Gate S25")
        res = {}
        for arm in a.arms:
            rows = [r for r in read_rows(arm_path(d, SEEDS_25C[0], arm)) if r["gen"] == 1]
            res[arm] = {"n": len(rows), "parse_rate": sum(r["parsed"] for r in rows) / len(rows),
                        "valid_rate": sum(r["valid"] for r in rows) / len(rows),
                        "kept_y": [r["kept_y"] for r in rows],
                        "kept_y_rate": sum(bool(r["kept_y"]) for r in rows) / len(rows),
                        "swaps": [[(r["swap"] or {}).get("x_shown"), (r["swap"] or {}).get("y_shown")] for r in rows],
                        "median_tokens": sorted(r["n_tokens"] for r in rows)[len(rows) // 2],
                        "clipped": sum(r["clipped"] for r in rows)}
        ok = all(v["parse_rate"] >= 0.70 for v in res.values())
        out = STAGE_DIR / "gate_s25.json"
        if out.exists():
            raise SystemExit(f"refusing to overwrite {out}")
        out.write_text(json.dumps({**prov, "pass": ok, "targets": tg, "seed": SEEDS_25C[0], "arms": res}, indent=1))
        print(json.dumps(res, indent=1))
        notify(f"MIRA phase25 Gate S25: {'PASS' if ok else 'FAIL'} " +
               ", ".join(f"{k} parse {v['parse_rate']:.2f} valid {v['valid_rate']:.2f}" for k, v in res.items()))
        sys.exit(0 if ok else 2)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    run_generations(gen, scorer, targets, list(SEEDS_25C), DATA_DIR, a.arms)
    notify("MIRA phase25 25C generation: COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        notify(f"MIRA phase25 generation CRASHED:\n{traceback.format_exc()[-1500:]}")
        raise
