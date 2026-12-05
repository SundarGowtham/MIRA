#!/usr/bin/env python
"""
data_curation/phase23_search.py -- Phase 23B generation (docs/phases/PHASE23_PREREG.md).

22A's harness (data_curation/phase22_search.py: Base Qwen3-8B, vLLM bf16,
T 0.9, top-p 0.95, 8,192 tokens, thinking on), 35 ASTRAL targets, seeds
2311-2313. Per seed: generation 0 (16 task samples per target) shared by the
three arms, then 8 generations x 8 children per arm; parents uniform over the
arm's distinct valid recipes so far (22A arm R).

  arm a  22A mutation prompt, unchanged
  arm c  one precursor X of parent A replaced by Y ~ uniform(pool_c) before the call, SWAP_PROMPT
  arm d  same, Y ~ uniform(pool_d)

Jobs:
  gate    Gate S23: seed 2311, first 2 ASTRAL targets, generation 0 + one child
          generation per arm; exit 2 if any arm's children parse rate < 0.70.
  run     the full run; resume-safe (a generation is appended only after all its
          children are scored; batches span seeds and arms).

Usage (mira-vllm env, PYTHONPATH=.):  python data_curation/phase23_search.py --job run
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

from data_curation.phase22_search import (Gen, append_rows, parent_view, pick_parents,  # noqa: E402
                                          read_rows, seed_for, slim)
from research.phase22_common import Scorer, astral_targets  # noqa: E402
from research.phase22_prompts import MUTATION_PROMPT, TASK_PROMPT  # noqa: E402
from research.phase23_common import (DATA_DIR, SEEDS_23B, STAGE_DIR, display_formula, notify,  # noqa: E402
                                     pool_for, provenance)
from research.phase23_prompts import SWAP_PROMPT  # noqa: E402

N_GEN0, N_GENS, N_CHILDREN = 16, 8, 8
ARMS = ("a", "c", "d")
ARM_OFFSET = {"a": 0, "c": 1000, "d": 2000}
MAX_REDRAW = 50


def gen0_path(d: Path, seed: int) -> Path:
    return d / f"s{seed}_gen0.jsonl"


def arm_path(d: Path, seed: int, arm: str) -> Path:
    return d / f"s{seed}_{arm}.jsonl"


def run_gen0(gen, scorer, targets, seeds, d: Path):
    prompts, sds, keys = [], [], []
    for seed in seeds:
        have = {r["target"] for r in read_rows(gen0_path(d, seed))}
        for i, t in enumerate(targets):
            if t in have:
                continue
            for c in range(N_GEN0):
                prompts.append(TASK_PROMPT(t)); sds.append(seed_for(seed, i, 0, c)); keys.append((seed, t, c))
    if not prompts:
        return
    t0 = time.time()
    outs = gen.run(prompts, sds)
    by_seed = {}
    for (seed, t, c), o in zip(keys, outs):
        by_seed.setdefault(seed, []).append({"target": t, "set": "astral", "seed": seed, "arm": "gen0", "gen": 0,
                                             "child": c, "prompt_kind": "task", "parents": None, "selection": None,
                                             **o, **slim(scorer.score(o["completion"], t)), "meta": gen.meta})
    for seed, rows in by_seed.items():
        append_rows(gen0_path(d, seed), rows)
    print(f"gen0: {len(prompts)} calls in {(time.time() - t0) / 60:.1f} min", flush=True)


def build_child(arm, t, parents, rng, pools):
    a_i, b_i = rng.sample(range(len(parents)), 2)
    pa, pb = parents[a_i], parents[b_i]
    pv = [parent_view(pa), parent_view(pb)]
    if arm == "a":
        return MUTATION_PROMPT(t, pa, pb), pv, None
    pool = pools[arm][t]
    x = rng.choice(list(pa["recipe"]))
    y = None
    for _ in range(MAX_REDRAW):
        cand = rng.choice(pool)
        if cand not in pa["recipe"]:
            y = cand
            break
    swap = {"x": x, "y": y, "pool_size": len(pool), "parent_a_recipe": pa["recipe"]}
    if y is None:  # pathological: every draw already in A; fall back to the plain mutation prompt (flagged)
        swap["fallback_no_swap"] = True
        return MUTATION_PROMPT(t, pa, pb), pv, swap
    swap["x_shown"], swap["y_shown"] = original_formula(pa, x), display_formula(y)
    return SWAP_PROMPT(t, pa, pb, swap["x_shown"], swap["y_shown"]), pv, swap


def original_formula(parent: dict, norm_atom: str) -> str:
    """The formula string the parent's JSON used for a normalized atom (shown to the model), else the atom."""
    from validator import SynthesisValidator
    try:
        for p in json.loads(parent.get("answer_json") or "{}").get("precursors", []):
            f = p.get("formula")
            if f and SynthesisValidator._normalize_formula(f) == norm_atom:
                return f
    except Exception:
        pass
    return norm_atom


def run_generations(gen, scorer, targets, seeds, d: Path, n_gens=N_GENS, arms=ARMS):
    pools = {arm: {t: pool_for(t, arm) for t in targets} for arm in ("c", "d")}
    for g in range(1, n_gens + 1):
        prompts, sds, keys = [], [], []
        for seed in seeds:
            g0 = read_rows(gen0_path(d, seed))
            for arm in arms:
                rows_arm = read_rows(arm_path(d, seed, arm))
                if any(r["gen"] == g for r in rows_arm):
                    continue
                for i, t in enumerate(targets):
                    hist = [r for r in g0 if r["target"] == t] + [r for r in rows_arm if r["target"] == t]
                    for r in hist:  # pick_parents/parent_view expect 22A's fields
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
            pr = sum(r["parsed"] for r in rows) / len(rows)
            vr = sum(r["valid"] for r in rows) / len(rows)
            msg.append(f"s{seed}{arm} parse {pr:.2f} valid {vr:.2f}")
        print(f"gen {g}: {len(prompts)} calls in {(time.time() - t0) / 60:.1f} min; " + "; ".join(msg), flush=True)
        notify(f"MIRA phase23 23B: generation {g}/{n_gens} done ({len(prompts)} calls). " + "; ".join(msg[:3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["gate", "run"])
    a = ap.parse_args()
    prov = provenance(require_commit=False)
    targets = astral_targets()
    pools = {arm: {t: len(pool_for(t, arm)) for t in targets} for arm in ("c", "d")}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pp = DATA_DIR / "pool_sizes.json"
    if not pp.exists():
        pp.write_text(json.dumps({"prereg_blob_sha": prov["prereg_blob_sha"], "pool_sizes": pools,
                                  "definition": "c: elements subset of target elements + CHON and >= 1 target "
                                                "cation; d: >= 1 target cation; MP formula set, pymatgen-parsable, "
                                                "normalized, deduplicated, target removed"}, indent=1))
    gen = Gen()
    scorer = Scorer()
    if a.job == "gate":
        d = STAGE_DIR / "gate_s"
        d.mkdir(parents=True, exist_ok=True)
        tg = targets[:2]
        run_gen0(gen, scorer, tg, [SEEDS_23B[0]], d)
        run_generations(gen, scorer, tg, [SEEDS_23B[0]], d, n_gens=1)
        res = {}
        for arm in ARMS:
            rows = [r for r in read_rows(arm_path(d, SEEDS_23B[0], arm)) if r["gen"] == 1]
            res[arm] = {"n": len(rows), "parse_rate": sum(r["parsed"] for r in rows) / len(rows),
                        "valid_rate": sum(r["valid"] for r in rows) / len(rows),
                        "kept_y": [r["kept_y"] for r in rows],
                        "median_tokens": sorted(r["n_tokens"] for r in rows)[len(rows) // 2]}
        ok = all(v["parse_rate"] >= 0.70 for v in res.values())
        (STAGE_DIR / "gate_s23.json").write_text(json.dumps({**prov, "pass": ok, "arms": res}, indent=1))
        print(json.dumps(res, indent=1))
        notify(f"MIRA phase23 Gate S23: {'PASS' if ok else 'FAIL'} " +
               ", ".join(f"{k} parse {v['parse_rate']:.2f}" for k, v in res.items()))
        sys.exit(0 if ok else 2)
    run_gen0(gen, scorer, targets, list(SEEDS_23B), DATA_DIR)
    run_generations(gen, scorer, targets, list(SEEDS_23B), DATA_DIR)
    notify("MIRA phase23 23B generation: COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        notify(f"MIRA phase23 generation CRASHED:\n{traceback.format_exc()[-1500:]}")
        raise
