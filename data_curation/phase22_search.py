#!/usr/bin/env python
"""
data_curation/phase22_search.py -- every Phase 22 generation job on Base
Qwen3-8B (no adapter), vLLM, bf16, T 0.9, top-p 0.95, 8,192 new tokens,
thinking on (docs/phases/PHASE22_PREREG.md, 22A and 22D).

Jobs:
  gate_s   Gate S: generation 0 (16 samples) + ONE child generation (8 children)
           on 4 targets; reports the children's parse rate (bar 0.70).
  search   22A on all 75 targets (ASTRAL 35 + held-out 40):
             generation 0: 16 fresh samples per target, seed base 2201, SHARED by
             both arms (so the arms differ only in parent selection);
             arms F (tournament on fitness) and R (uniform over valid recipes):
             generations 1-8, 4 parents per generation, 8 children per
             generation, each child shown a random pair of the 4. Budget
             16 + 64 = 80 calls per target per arm.
  floor    80 plain Base samples per target, seed base 2203, no parents.
  d1024    22D: 1,024 plain Base samples per ASTRAL target, seed base 2204.

Seeds: every request gets its own vLLM per-request seed, derived from the
job's seed base and the (target, generation, child) index, so no two requests
in a batch share a random stream and every draw is reproducible.

Selection details the spec leaves open (fixed here, before generation):
  - "valid recipes found so far" = distinct recipes (precset_of) among all
    calls for that target in that arm (generation 0 included); a recipe's
    fitness is the best ranker score any valid call with that recipe got, and
    the call holding that score is the one shown as the parent;
  - tournament size 2; the 4 parents are distinct recipes when >= 4 exist,
    otherwise recipes repeat;
  - fewer than 2 valid recipes: parents drawn uniformly from all parsed
    recipes; exactly 1 parsed recipe: it is shown as both parents; none
    parsed: the child is a plain task-prompt sample (flagged no_parents).

Resume-safe: a generation is written only after all its children are scored;
on restart the next missing generation is run.

Usage (mira-vllm env, PYTHONPATH=.):  python data_curation/phase22_search.py --job search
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

from research.phase22_common import (BASE_MODEL, DATA_DIR, SAMPLING, STAGE_DIR, Scorer,  # noqa: E402
                                     all_targets, astral_targets, notify)
from research.phase22_prompts import MUTATION_PROMPT, TASK_PROMPT  # noqa: E402

N_GEN0, N_GENS, N_PARENTS, N_CHILDREN, N_FLOOR, N_D = 16, 8, 4, 8, 80, 1024
SEED_GEN0, SEED_CHILD, SEED_FLOOR, SEED_D = 2201, 2202, 2203, 2204
TOURNAMENT_K = 2
GATE_S_TARGETS = None  # first 2 ASTRAL + first 2 held-out


class Gen:
    def __init__(self):
        import torch
        import vllm
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        self.SamplingParams = SamplingParams
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.llm = LLM(model=BASE_MODEL, dtype="bfloat16", gpu_memory_utilization=0.85,
                       max_model_len=4096 + SAMPLING["max_tokens"], seed=SEED_GEN0)
        self.meta = {"base_model": BASE_MODEL, "adapter": None, **SAMPLING, "vllm_version": vllm.__version__,
                     "gpu": torch.cuda.get_device_name(0), "backend": "vllm", "dtype": "bfloat16",
                     "thinking": True}

    def run(self, prompts: list[str], seeds: list[int]) -> list[dict]:
        rendered = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True) for p in prompts]
        params = [self.SamplingParams(temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                                      max_tokens=SAMPLING["max_tokens"], seed=s) for s in seeds]
        outs = self.llm.generate(rendered, params)
        res = []
        for o, s in zip(outs, seeds):
            k = len(o.outputs[0].token_ids)
            res.append({"completion": o.outputs[0].text, "n_tokens": k,
                        "clipped": k >= SAMPLING["max_tokens"], "seed": s,
                        "prompt_tokens": len(o.prompt_token_ids)})
        return res


def seed_for(base: int, t_idx: int, gen: int, child: int) -> int:
    return base * 10_000_000 + t_idx * 10_000 + gen * 100 + child


def read_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()] if path.exists() else []


def append_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def slim(score: dict) -> dict:
    bd = score["breakdown"] or {}
    return {"parsed": score["parsed"], "recipe": score["recipe"], "valid": score["valid"],
            "fitness": score["fitness"], "answer_json": score["answer_json"],
            "gates": {k: v for k, v in bd.items() if k.startswith("gate_")},
            "objectives": {k: bd.get(k) for k in bd if not k.startswith("gate_") and isinstance(bd.get(k), (int, float))
                           and not isinstance(bd.get(k), bool)}}


# ------------------------------------------------------------------ selection
def recipe_pool(rows: list[dict]):
    """-> (valid: {recipe: best row}, parsed: {recipe: row})"""
    valid, parsed = {}, {}
    for r in rows:
        if not r["recipe"]:
            continue
        key = tuple(r["recipe"])
        parsed.setdefault(key, r)
        if r["valid"]:
            if key not in valid or (r["fitness"] or 0) > (valid[key]["fitness"] or 0):
                valid[key] = r
    return valid, parsed


def pick_parents(arm: str, rows: list[dict], rng: random.Random) -> tuple[list[dict], str]:
    valid, parsed = recipe_pool(rows)
    if len(valid) >= 2:
        cands = list(valid.values())
        if arm == "R":
            mode = "uniform_valid"
            pick = lambda pool: rng.choice(pool)
        else:
            mode = "tournament_valid"

            def pick(pool):
                k = rng.sample(pool, min(TOURNAMENT_K, len(pool)))
                return max(k, key=lambda r: r["fitness"])
    elif len(parsed) >= 1:
        cands = list(parsed.values())
        mode = "uniform_parsed"
        pick = lambda pool: rng.choice(pool)
    else:
        return [], "no_parents"
    chosen, pool = [], list(cands)
    while len(chosen) < N_PARENTS:
        if not pool:
            pool = list(cands)
        c = pick(pool)
        chosen.append(c)
        pool.remove(c)
    return chosen, mode


def parent_view(r: dict) -> dict:
    return {"recipe": r["recipe"], "valid": r["valid"], "fitness": r["fitness"], "answer_json": r["answer_json"],
            "source": {"arm": r["arm"], "gen": r["gen"], "child": r["child"]}}


# ------------------------------------------------------------------ jobs
def run_gen0(gen: Gen, scorer: Scorer, targets, path: Path):
    have = {r["target"] for r in read_rows(path)}
    todo = [(i, t, s) for i, (t, s) in enumerate(targets) if t not in have]
    if not todo:
        return
    prompts, seeds, keys = [], [], []
    for i, t, s in todo:
        for c in range(N_GEN0):
            prompts.append(TASK_PROMPT(t)); seeds.append(seed_for(SEED_GEN0, i, 0, c)); keys.append((t, s, c))
    t0 = time.time()
    outs = gen.run(prompts, seeds)
    rows = [{"target": t, "set": s, "arm": "gen0", "gen": 0, "child": c, "prompt_kind": "task",
             "parents": None, "selection": None, **o, **slim(scorer.score(o["completion"], t)), "meta": gen.meta}
            for (t, s, c), o in zip(keys, outs)]
    append_rows(path, rows)
    print(f"gen0: {len(rows)} calls in {(time.time() - t0) / 60:.1f} min", flush=True)


def run_arm(gen: Gen, scorer: Scorer, arm: str, targets, gen0_path: Path, path: Path, n_gens=N_GENS):
    gen0 = read_rows(gen0_path)
    for g in range(1, n_gens + 1):
        rows_arm = read_rows(path)
        if any(r["gen"] == g for r in rows_arm):
            continue
        prompts, seeds, keys = [], [], []
        for i, (t, s) in enumerate(targets):
            hist = [r for r in gen0 if r["target"] == t] + [r for r in rows_arm if r["target"] == t]
            rng = random.Random(f"phase22|{arm}|{t}|gen{g}")
            parents, mode = pick_parents(arm, hist, rng)
            for c in range(N_CHILDREN):
                if parents:
                    a, b = rng.sample(range(len(parents)), 2)
                    pa, pb = parents[a], parents[b]
                    prompts.append(MUTATION_PROMPT(t, pa, pb))
                    pv = [parent_view(pa), parent_view(pb)]
                else:
                    prompts.append(TASK_PROMPT(t)); pv = None
                seeds.append(seed_for(SEED_CHILD + (0 if arm == "F" else 1000), i, g, c))
                keys.append((t, s, c, pv, mode, [parent_view(p) for p in parents]))
        t0 = time.time()
        outs = gen.run(prompts, seeds)
        new = [{"target": t, "set": s, "arm": arm, "gen": g, "child": c,
                "prompt_kind": "mutation" if pv else "task", "parents": pv, "selection": mode,
                "generation_parents": gp, **o, **slim(scorer.score(o["completion"], t)), "meta": gen.meta}
               for (t, s, c, pv, mode, gp), o in zip(keys, outs)]
        append_rows(path, new)
        pr = sum(r["parsed"] for r in new) / len(new)
        vr = sum(r["valid"] for r in new) / len(new)
        print(f"arm {arm} gen {g}: {len(new)} calls in {(time.time() - t0) / 60:.1f} min, "
              f"parse {pr:.3f}, valid {vr:.3f}", flush=True)
        notify(f"MIRA phase22 22A arm {arm}: generation {g}/{n_gens} done (parse {pr:.2f}, valid {vr:.2f})")


def run_plain(gen: Gen, scorer, targets, n: int, seed_base: int, path: Path, arm: str, score: bool):
    have = {}
    for r in read_rows(path):
        have[r["target"]] = have.get(r["target"], 0) + 1
    for i, (t, s) in enumerate(targets):
        if have.get(t, 0) >= n:
            continue
        start = have.get(t, 0)
        idx = list(range(start, n))
        t0 = time.time()
        outs = gen.run([TASK_PROMPT(t)] * len(idx), [seed_for(seed_base, i, 0, 0) + k for k in idx])
        rows = []
        for k, o in zip(idx, outs):
            r = {"target": t, "set": s, "arm": arm, "gen": None, "child": k, "prompt_kind": "task", **o,
                 "meta": gen.meta}
            if score:
                r.update(slim(scorer.score(o["completion"], t)))
            rows.append(r)
        append_rows(path, rows)
        print(f"{arm} {t}: {len(rows)} in {(time.time() - t0) / 60:.1f} min ({i + 1}/{len(targets)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["gate_s", "search", "floor", "d1024"])
    a = ap.parse_args()
    gen = Gen()
    scorer = Scorer() if a.job != "d1024" else None
    if a.job == "gate_s":
        ast, ho = astral_targets(), [t for t, s in all_targets() if s == "heldout"]
        targets = [(t, "astral") for t in ast[:2]] + [(t, "heldout") for t in ho[:2]]
        d = STAGE_DIR / "gate_s"
        run_gen0(gen, scorer, targets, d / "gen0.jsonl")
        run_arm(gen, scorer, "F", targets, d / "gen0.jsonl", d / "F.jsonl", n_gens=1)
    elif a.job == "search":
        targets = all_targets()
        run_gen0(gen, scorer, targets, DATA_DIR / "search_gen0.jsonl")
        for arm in ("F", "R"):
            run_arm(gen, scorer, arm, targets, DATA_DIR / "search_gen0.jsonl", DATA_DIR / f"search_{arm}.jsonl")
    elif a.job == "floor":
        run_plain(gen, scorer, all_targets(), N_FLOOR, SEED_FLOOR, DATA_DIR / "floor_n80.jsonl", "floor", True)
    else:
        run_plain(gen, None, [(t, "astral") for t in astral_targets()], N_D, SEED_D,
                  DATA_DIR / "d1024_astral.jsonl", "d1024", False)
    notify(f"MIRA phase22 generation job {a.job}: COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        notify(f"MIRA phase22 generation CRASHED:\n{traceback.format_exc()[-1500:]}")
        raise
