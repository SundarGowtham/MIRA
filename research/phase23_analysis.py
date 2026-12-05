#!/usr/bin/env python
"""
research/phase23_analysis.py -- Phase 23 analyses (docs/phases/PHASE23_PREREG.md).

  parse   parse every 23A source file into runs/phase23/cache/<name>.json
          (recipe + condition bin per row; no P-23 number; runs before the commit)
  a       23A: P-23A-1..4, novelty decomposition, Heaps curves, ASTRAL unseen sets -> p23a.json, heaps.png
  b       23B: P-23B-1, P-23B-2, (c) vs (d), secondary measurements              -> p23b.json

Analyses (a, b) wait for the prereg blob to be committed (phase23_common.provenance).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))
from research.phase23_common import (CACHE_DIR, DATA_DIR, HEAPS_SEED, N_BOOT, OUT_DIR, P20, P22,  # noqa: E402
                                     SEED, SEEDS_23B, notify, parse_one, pool_for, provenance, write_json)

ND = REPO_ROOT / "data" / "novelty"

# name -> list of source files (rows concatenated in this order)
SOURCES = {
    "ref_astral_d1024": [P22 / "d1024_astral.jsonl"],
    "ref_heldout_232": [ND / "base_reference_heldout.jsonl"],
    "base_floor": [P22 / "floor_n80.jsonl"],
    "search_F": [P22 / "search_gen0.jsonl", P22 / "search_F.jsonl"],
    "search_R": [P22 / "search_gen0.jsonl", P22 / "search_R.jsonl"],
    **{f"e1full_ckpt{c}": [P20 / f"e1full_ckpt{c}_astral_n32.jsonl", P20 / f"e1full_ckpt{c}_heldout_n32.jsonl"]
       for c in (100, 200, 300)},
    **{f"rl_novelty_ckpt{c}": [P22 / f"novelty_ckpt{c}_astral_n32.jsonl", P22 / f"novelty_ckpt{c}_heldout_n32.jsonl"]
       for c in (100, 200, 300)},
    "sft_rssft_full": [P20 / "sft_rssft_full_astral_n32.jsonl", P20 / "sft_rssft_full_heldout_n32.jsonl"],
    "sft_corpus_full": [P20 / "sft_corpus_full_astral_n32.jsonl", P20 / "sft_corpus_full_heldout_n32.jsonl"],
}
METHODS_23A = ["base_floor", "search_F", "search_R", "e1full_ckpt100", "e1full_ckpt200", "e1full_ckpt300",
               "rl_novelty_ckpt100", "rl_novelty_ckpt200", "rl_novelty_ckpt300", "sft_rssft_full", "sft_corpus_full"]
BUDGET = {"base_floor": 80, "search_F": 80, "search_R": 80, "base_d1024": 1024}
TYPES = ("new_atom", "new_combination", "new_conditions", "seen")


def astral_targets():
    from research.phase22_common import astral_targets as f
    return f()


def heldout_targets():
    from research.phase22_common import heldout_targets as f
    return f()


# ------------------------------------------------------------------ parse caches
def _parse_file(args):
    path, start, stop = args
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if i >= stop:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            rec, cb = parse_one(r["completion"], r["target"])
            out.append({"target": r["target"], "recipe": rec, "cond": cb,
                        **{k: r.get(k) for k in ("arm", "gen", "child", "seed", "swap", "kept_y", "valid",
                                                 "prompt_kind") if k in r}})
    return out


def parse_files(paths: list[Path], workers: int = max(4, (os.cpu_count() or 8) - 2), chunk: int = 500) -> list[dict]:
    jobs = []
    for p in paths:
        n = sum(1 for _ in open(p))
        jobs += [(str(p), s, min(s + chunk, n)) for s in range(0, n, chunk)]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(_parse_file, jobs):
            rows += part
    return rows


def cached(name: str, paths: list[Path]) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c = CACHE_DIR / f"{name}.json"
    sig = [[str(p), p.stat().st_size, int(p.stat().st_mtime)] for p in paths]
    if c.exists():
        d = json.loads(c.read_text())
        if d["sig"] == sig:
            return d["rows"]
    rows = parse_files(paths)
    c.write_text(json.dumps({"sig": sig, "rows": rows}))
    return rows


def cmd_parse():
    for name, paths in SOURCES.items():
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing source for {name}: {missing}")
    for name, paths in SOURCES.items():
        rows = cached(name, paths)
        print(f"{name}: {len(rows)} rows, parsed {sum(1 for r in rows if r['recipe'])}", flush=True)
    notify("MIRA phase23: 23A parse caches built")


# ------------------------------------------------------------------ references
class Reference:
    def __init__(self):
        self.atoms, self.recipes, self.rc = defaultdict(set), defaultdict(set), defaultdict(set)
        ast = set(astral_targets())
        ho = set(heldout_targets())
        for name, keep in (("ref_astral_d1024", ast), ("ref_heldout_232", ho)):
            for r in cached(name, SOURCES[name]):
                if r["target"] not in keep or not r["recipe"]:
                    continue
                y = tuple(r["recipe"])
                self.atoms[r["target"]].update(y)
                self.recipes[r["target"]].add(y)
                self.rc[r["target"]].add((y, r["cond"]))
        self.global_atoms = set().union(*self.atoms.values())
        d = json.loads((REPO_ROOT / "results/phase22/_corpus_recipe_sets.json").read_text())
        self.sft_atoms = {a for y in d["sft_v3"] for a in y}
        self.kon_atoms = {a for y in d["kononova"] for a in y}

    def classify(self, target: str, recipe, cond) -> tuple[str, bool]:
        y = tuple(recipe)
        if any(a not in self.atoms[target] for a in y):
            return "new_atom", any(a not in self.global_atoms for a in y)
        if y not in self.recipes[target]:
            return "new_combination", False
        if (y, cond) not in self.rc[target]:
            return "new_conditions", False
        return "seen", False

    def lit(self, atom: str) -> str:
        return "sft_v3" if atom in self.sft_atoms else ("kononova" if atom in self.kon_atoms else "none")


# ------------------------------------------------------------------ stats helpers
def boot_idx(n_targets: int, seed=SEED, n=N_BOOT):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_targets, size=(n, n_targets))


def ci(vals) -> list[float]:
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))])
    if not len(v):
        return [None, None]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def pooled_share(num: np.ndarray, den: np.ndarray) -> dict:
    """num, den per target; point = sum/sum; CI by cluster bootstrap."""
    point = float(num.sum() / den.sum()) if den.sum() else None
    idx = boot_idx(len(num))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = num[idx].sum(1) / den[idx].sum(1)
    return {"point": point, "ci95": ci(bs), "num": int(num.sum()), "den": int(den.sum()), "n_targets": len(num)}


def heaps_curves(rows_by_target: dict[str, list[tuple]], method: str):
    """rows_by_target: target -> recipes (parsed, file order). Returns per-target betas and D curves."""
    out = {}
    for t, ys in rows_by_target.items():
        ys = list(ys)
        random.Random(f"{HEAPS_SEED}|{method}|{t}").shuffle(ys)
        Da, Dr, sa, sr = [], [], set(), set()
        for y in ys:
            sa.update(y); sr.add(y)
            Da.append(len(sa)); Dr.append(len(sr))
        if len(ys) < 4:
            continue
        tt = np.log(np.arange(1, len(ys) + 1))
        ba = float(np.polyfit(tt, np.log(np.asarray(Da, float)), 1)[0])
        br = float(np.polyfit(tt, np.log(np.asarray(Dr, float)), 1)[0])
        out[t] = {"beta_atoms": ba, "beta_recipes": br, "n": len(ys), "Da": Da, "Dr": Dr}
    return out


def median_ci(per_target: dict, key: str, targets: list[str]) -> dict:
    ts = [t for t in targets if t in per_target]
    v = np.asarray([per_target[t][key] for t in ts])
    if not len(v):
        return {"median": None, "ci95": [None, None], "n_targets": 0}
    idx = boot_idx(len(v))
    return {"median": float(np.median(v)), "ci95": ci(np.median(v[idx], axis=1)), "n_targets": len(v)}


def median_diff_ci(pa: dict, pb: dict, key: str, targets: list[str]) -> dict:
    ts = [t for t in targets if t in pa and t in pb]
    a = np.asarray([pa[t][key] for t in ts])
    b = np.asarray([pb[t][key] for t in ts])
    idx = boot_idx(len(ts))
    bs = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return {"point": float(np.median(a) - np.median(b)), "ci95": ci(bs), "n_targets": len(ts),
            "median_a": float(np.median(a)), "median_b": float(np.median(b))}


def decompose(rows: list[dict], ref: Reference, targets: list[str]) -> dict:
    """Novelty-type shares over parsed samples, pooled, with cluster-bootstrap CIs."""
    cnt = {t: Counter() for t in targets}
    for r in rows:
        if r["target"] not in cnt:
            continue
        cnt[r["target"]]["n"] += 1
        if not r["recipe"]:
            continue
        typ, glob = ref.classify(r["target"], r["recipe"], r["cond"])
        c = cnt[r["target"]]
        c["parsed"] += 1
        c[typ] += 1
        c["global_new_atom"] += glob
    ts = [t for t in targets if cnt[t]["parsed"] > 0]
    den = np.asarray([cnt[t]["parsed"] for t in ts], float)
    out = {"n_rows": int(sum(cnt[t]["n"] for t in targets)), "n_parsed": int(den.sum()),
           "parse_rate": float(den.sum() / max(1, sum(cnt[t]["n"] for t in targets)))}
    for k in TYPES + ("global_new_atom",):
        out[k] = pooled_share(np.asarray([cnt[t][k] for t in ts], float), den)
    out["new_recipe"] = pooled_share(np.asarray([cnt[t]["new_atom"] + cnt[t]["new_combination"] for t in ts], float), den)
    return out


def new_atom_inventory(rows: list[dict], ref: Reference, targets: set) -> dict:
    pairs = set()
    for r in rows:
        if r["target"] in targets and r["recipe"]:
            for a in r["recipe"]:
                if a not in ref.atoms[r["target"]]:
                    pairs.add((r["target"], a))
    atoms = {a for _, a in pairs}
    lit = Counter(ref.lit(a) for _, a in pairs)
    return {"n_target_atom_pairs": len(pairs), "n_distinct_atoms": len(atoms),
            "literature_tier_of_pairs": dict(lit),
            "share_literature_known": (lit["sft_v3"] + lit["kononova"]) / len(pairs) if pairs else None,
            "globally_new_atoms": sorted(a for a in atoms if a not in ref.global_atoms),
            "globally_new_atoms_literature": {a: ref.lit(a) for a in sorted(atoms) if a not in ref.global_atoms}}


# ------------------------------------------------------------------ 23A
def cmd_a():
    prov = provenance()
    ref = Reference()
    ast, ho = astral_targets(), heldout_targets()
    allt = ast + ho
    data = {m: cached(m, SOURCES[m]) for m in METHODS_23A}
    data_d = cached("ref_astral_d1024", SOURCES["ref_astral_d1024"])

    # decomposition
    decomp = {m: {"heldout": decompose(data[m], ref, ho), "astral": decompose(data[m], ref, ast)} for m in METHODS_23A}

    # P-23A-1: 22A-F distinct new recipes on held-out targets
    newpairs = {}
    for r in data["search_F"]:
        if r["target"] in set(ho) and r["recipe"]:
            typ, _ = ref.classify(r["target"], r["recipe"], r["cond"])
            if typ in ("new_atom", "new_combination"):
                newpairs[(r["target"], tuple(r["recipe"]))] = typ
    n_new = len(newpairs)
    c_typ = Counter(newpairs.values())
    per_t = defaultdict(Counter)
    for (t, _), typ in newpairs.items():
        per_t[t][typ] += 1
    ts = sorted(per_t)
    num2 = np.asarray([per_t[t]["new_combination"] for t in ts], float)
    num1 = np.asarray([per_t[t]["new_atom"] for t in ts], float)
    den = num1 + num2
    s2, s1 = pooled_share(num2, den), pooled_share(num1, den)
    p1 = {"statement": "Of 22A arm F's new recipes on held-out targets, >= 80% are type 2 (new combination) and "
                       "<= 10% are type 1 (new atom).",
          "unit": "distinct (target, recipe) pairs, new vs Base's 232-sample held-out reference",
          "n_new_recipes": n_new, "type2_share": s2, "type1_share": s1,
          "sample_weighted": {"type2_over_new": (decomp["search_F"]["heldout"]["new_combination"]["num"] /
                                                 max(1, decomp["search_F"]["heldout"]["new_recipe"]["num"])),
                              "type1_over_new": (decomp["search_F"]["heldout"]["new_atom"]["num"] /
                                                 max(1, decomp["search_F"]["heldout"]["new_recipe"]["num"]))},
          "holds": bool(n_new and s2["point"] >= 0.80 and s1["point"] <= 0.10)}

    # P-23A-2
    cells = {f"{m}|{s}": decomp[m][s]["global_new_atom"]["point"] for m in METHODS_23A for s in ("heldout", "astral")}
    p2 = {"statement": "For every method, globally new atoms make up <= 1% of parsed samples.",
          "cells": cells, "max_cell": max(cells.items(), key=lambda kv: kv[1] or 0),
          "holds": all((v or 0) <= 0.01 for v in cells.values())}

    # Heaps
    heaps = {}
    for m in METHODS_23A:
        by = defaultdict(list)
        for r in data[m]:
            if r["recipe"]:
                by[r["target"]].append(tuple(r["recipe"]))
        heaps[m] = heaps_curves(by, m)
    byd = defaultdict(list)
    for r in data_d:
        if r["recipe"]:
            byd[r["target"]].append(tuple(r["recipe"]))
    heaps["base_d1024"] = heaps_curves(byd, "base_d1024")
    heaps_summary = {}
    for m, pt in heaps.items():
        heaps_summary[m] = {}
        for sname, tl in (("all", allt), ("heldout", ho), ("astral", ast)):
            heaps_summary[m][sname] = {k: median_ci(pt, k, tl) for k in ("beta_atoms", "beta_recipes")}
    p3r = median_diff_ci(heaps["search_F"], heaps["base_floor"], "beta_recipes", allt)
    p3a = median_diff_ci(heaps["search_F"], heaps["base_floor"], "beta_atoms", allt)
    p3 = {"statement": "beta_recipes(22A-F) - beta_recipes(floor) > 0 with a 95% CI excluding 0, while the CI of "
                       "beta_atoms(22A-F) - beta_atoms(floor) includes 0.",
          "beta_recipes_diff": p3r, "beta_atoms_diff": p3a,
          "per_set": {s: {"beta_recipes_diff": median_diff_ci(heaps["search_F"], heaps["base_floor"], "beta_recipes", tl),
                          "beta_atoms_diff": median_diff_ci(heaps["search_F"], heaps["base_floor"], "beta_atoms", tl)}
                      for s, tl in (("heldout", ho), ("astral", ast))},
          "holds": bool(p3r["ci95"][0] > 0 and p3a["ci95"][0] <= 0 <= p3a["ci95"][1])}
    ba = {m: heaps_summary[m]["all"]["beta_atoms"]["median"] for m in ("e1full_ckpt300", "rl_novelty_ckpt300", "sft_rssft_full")}
    p4 = {"statement": "beta_atoms for E1-full and 22C-1 at step 300 is <= beta_atoms for sft-rssft-full (point estimates).",
          "median_beta_atoms": ba,
          "diffs_with_ci": {m: median_diff_ci(heaps[m], heaps["sft_rssft_full"], "beta_atoms", allt)
                            for m in ("e1full_ckpt300", "rl_novelty_ckpt300")},
          "per_set": {s: {m: heaps_summary[m][s]["beta_atoms"]["median"]
                          for m in ("e1full_ckpt300", "rl_novelty_ckpt300", "sft_rssft_full")} for s in ("heldout", "astral")},
          "holds": bool(ba["e1full_ckpt300"] <= ba["sft_rssft_full"] and ba["rl_novelty_ckpt300"] <= ba["sft_rssft_full"])}

    # ASTRAL unseen sets: atoms Base never proposed for that target
    p22d = json.loads((REPO_ROOT / "results/phase22/p22d.json").read_text())["P_22D_1"]["per_target"]
    unseen = {}
    for t, v in p22d.items():
        if v["count"] > 0:
            continue
        s = v["astral_picked_set"]
        missing = [a for a in s if a not in ref.atoms[t]]
        unseen[t] = {"astral_set": s, "atoms_base_never_proposed_for_target": missing,
                     "of_those_proposed_by_base_for_another_target": [a for a in missing if a in ref.global_atoms],
                     "literature_tier": {a: ref.lit(a) for a in s},
                     "all_atoms_proposed_but_set_unseen": not missing}

    inv = {m: {"heldout": new_atom_inventory(data[m], ref, set(ho)), "astral": new_atom_inventory(data[m], ref, set(ast))}
           for m in METHODS_23A}
    fig = plot_heaps(heaps, "heaps.png")
    doc = {**prov, "block": "23A",
           "P_23A_1": p1, "P_23A_2": p2, "P_23A_3": p3, "P_23A_4": p4,
           "decomposition": decomp, "heaps_median_beta": heaps_summary,
           "heaps_per_target_beta": {m: {t: {k: v[k] for k in ("beta_atoms", "beta_recipes", "n")} for t, v in pt.items()}
                                     for m, pt in heaps.items()},
           "new_atom_inventory": inv,
           "astral_unseen_sets": {"n": len(unseen), "per_target": unseen,
                                  "n_needing_an_atom_base_never_proposed": sum(1 for v in unseen.values()
                                                                               if v["atoms_base_never_proposed_for_target"])},
           "reference": {"astral": "Base d1024", "heldout": "Base 232", "n_global_atoms": len(ref.global_atoms)},
           "figure": str(fig.relative_to(REPO_ROOT)) if fig.is_relative_to(REPO_ROOT) else str(fig), "definitions": "docs/phases/PHASE23_PREREG.md"}
    write_json("p23a.json", doc)
    print(json.dumps({k: {kk: vv for kk, vv in doc[k].items() if kk in ("holds", "statement")}
                      for k in ("P_23A_1", "P_23A_2", "P_23A_3", "P_23A_4")}, indent=1))
    notify("MIRA phase23 23A: " + ", ".join(f"{k} holds={doc[k]['holds']}" for k in ("P_23A_1", "P_23A_2", "P_23A_3", "P_23A_4")))


def plot_heaps(heaps: dict, name: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["base_d1024", "base_floor", "search_F", "search_R", "sft_corpus_full", "sft_rssft_full",
             "e1full_ckpt300", "rl_novelty_ckpt300"]
    order += [m for m in heaps if m not in order]
    labels = {"base_d1024": "Base (n=1,024, ASTRAL)", "base_floor": "Base floor (80)", "search_F": "22A-F search",
              "search_R": "22A-R search", "sft_corpus_full": "Corpus SFT", "sft_rssft_full": "SFT on own samples",
              "e1full_ckpt300": "RL (E1-full) @300", "rl_novelty_ckpt300": "RL paid to explore (22C-1) @300",
              "e1full_ckpt100": "RL (E1-full) @100", "e1full_ckpt200": "RL (E1-full) @200",
              "rl_novelty_ckpt100": "RL paid to explore @100", "rl_novelty_ckpt200": "RL paid to explore @200"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.get_cmap("tab10")
    for ax, key, title in ((axes[0], "Da", "distinct atoms D_a(t)"), (axes[1], "Dr", "distinct recipes D_r(t)")):
        for i, m in enumerate([m for m in order if m in heaps and not m.endswith(("ckpt100", "ckpt200"))]):
            pt = heaps[m]
            if not pt:
                continue
            L = max(v["n"] for v in pt.values())
            med = []
            for k in range(L):
                vals = [v[key][k] for v in pt.values() if v["n"] > k]
                if len(vals) < max(3, len(pt) // 2):
                    break
                med.append(np.median(vals))
            ax.plot(np.arange(1, len(med) + 1), med, label=labels.get(m, m), color=cmap(i % 10), lw=1.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("samples t (parsed, fixed random order, seed 2301)"); ax.set_ylabel("median over targets")
        ax.set_title(title); ax.grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Phase 23A: Heaps curves per method (median over targets)")
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    fig.savefig(p, dpi=130)
    return p


# ------------------------------------------------------------------ 23B
def poisson_binomial_tail(ps: list[float], k: int) -> float:
    dist = np.zeros(len(ps) + 1)
    dist[0] = 1.0
    for p in ps:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(dist[k:].sum())


def cmd_b():
    prov = provenance()
    from research.phase18_common import astral_lab
    lab = astral_lab()
    ref = Reference()
    ast = astral_targets()
    p22d = json.loads((REPO_ROOT / "results/phase22/p22d.json").read_text())["P_22D_1"]["per_target"]
    unseen = [t for t in ast if p22d[t]["count"] == 0]
    files = {}
    for s in SEEDS_23B:
        files[("gen0", s)] = DATA_DIR / f"s{s}_gen0.jsonl"
        for arm in ("a", "c", "d"):
            files[(arm, s)] = DATA_DIR / f"s{s}_{arm}.jsonl"
    miss = [str(p) for p in files.values() if not p.exists()]
    if miss:
        raise SystemExit(f"23B files missing: {miss}")
    rows = {k: cached(f"p23b_{k[0]}_s{k[1]}", [p]) for k, p in files.items()}
    hit = {t: tuple(sorted(lab[t]["phase16_hit_set"])) for t in ast}

    def recovered(rs):
        return sorted({r["target"] for r in rs if r["recipe"] and tuple(sorted(r["recipe"])) == hit[r["target"]]})

    arms = {}
    for arm in ("a", "c", "d"):
        kids = [r for s in SEEDS_23B for r in rows[(arm, s)]]
        rec_all = recovered(kids)
        rec_unseen = [t for t in rec_all if t in unseen]
        per_seed = {s: [t for t in recovered(rows[(arm, s)]) if t in unseen] for s in SEEDS_23B}
        n_children = Counter(r["target"] for r in kids)
        chance = {}
        if arm in ("c", "d"):
            for t in unseen:
                pool = set(pool_for(t, arm))
                k = len(hit[t])
                N = len(pool)
                in_pool = all(a in pool for a in hit[t])
                q = 1 / math.comb(N, k) if in_pool and N >= k else 0.0
                chance[t] = {"pool_size": N, "k": k, "all_atoms_in_pool": in_pool, "n_children": n_children[t],
                             "p_at_least_one": 1 - (1 - q) ** n_children[t]}
        sw = [r for r in kids if r.get("swap") and r["swap"].get("y")]
        need = {t: {a for a in hit[t] if a not in ref.atoms[t]} for t in unseen}
        supply = [r for r in sw if r["target"] in unseen]
        arms[arm] = {
            "n_children": len(kids), "parse_rate": sum(1 for r in kids if r["recipe"]) / len(kids),
            "validity_rate": sum(1 for r in kids if r.get("valid")) / len(kids),
            "validity_rate_by_seed": {s: sum(1 for r in rows[(arm, s)] if r.get("valid")) / max(1, len(rows[(arm, s)]))
                                      for s in SEEDS_23B},
            "recovered_unseen": rec_unseen, "n_recovered_unseen": len(rec_unseen),
            "recovered_unseen_by_seed": per_seed,
            "hits_all_35": {"n": len(rec_all), "targets": rec_all},
            "recovery_count_per_unseen_target": {t: sum(1 for r in kids if r["target"] == t and r["recipe"]
                                                        and tuple(sorted(r["recipe"])) == hit[t]) for t in unseen},
            "chance": chance,
            "swap_stats": None if arm == "a" else {
                "n_swaps": len(sw), "kept_y_share": sum(1 for r in sw if r.get("kept_y")) / max(1, len(sw)),
                "fallback_no_swap": sum(1 for r in kids if r.get("swap") and r["swap"].get("fallback_no_swap")),
                "atom_supply_rate_unseen": sum(1 for r in supply if r["swap"]["y"] in need[r["target"]]) / max(1, len(supply)),
                "atom_supply_count_unseen": sum(1 for r in supply if r["swap"]["y"] in need[r["target"]]),
                "kept_needed_atom": sum(1 for r in supply if r["swap"]["y"] in need[r["target"]] and r.get("kept_y")),
            },
            "decomposition_children": decompose(kids, ref, ast),
        }
    g0 = [r for s in SEEDS_23B for r in rows[("gen0", s)]]
    gen0_rec = [t for t in recovered(g0) if t in unseen]
    # Heaps on 240 calls/target (3 seeds x (16 gen0 + 64 children)), per arm
    heaps = {}
    for arm in ("a", "c", "d"):
        by = defaultdict(list)
        for s in SEEDS_23B:
            for r in rows[("gen0", s)] + rows[(arm, s)]:
                if r["recipe"]:
                    by[r["target"]].append(tuple(r["recipe"]))
        heaps[arm] = heaps_curves(by, f"23b_{arm}")
    heaps_sum = {arm: {k: median_ci(heaps[arm], k, ast) for k in ("beta_atoms", "beta_recipes")} for arm in heaps}
    diffs = {f"{x}_minus_{y}": {k: median_diff_ci(heaps[x], heaps[y], k, ast) for k in ("beta_atoms", "beta_recipes")}
             for x, y in (("c", "a"), ("c", "d"), ("d", "a"))}
    # new-atom share differences (children), paired over targets
    def per_target_share(arm, key):
        c = defaultdict(lambda: [0, 0])
        for s in SEEDS_23B:
            for r in rows[(arm, s)]:
                if r["recipe"]:
                    typ, glob = ref.classify(r["target"], r["recipe"], r["cond"])
                    c[r["target"]][1] += 1
                    c[r["target"]][0] += (typ == key) if key != "global" else glob
        return c
    share_diffs = {}
    for key in ("new_atom", "new_combination", "global"):
        pa = {arm: per_target_share(arm, key) for arm in ("a", "c", "d")}
        for x, y in (("c", "a"), ("c", "d"), ("d", "a")):
            ts = [t for t in ast if pa[x][t][1] and pa[y][t][1]]
            nx = np.asarray([pa[x][t][0] for t in ts], float); dx = np.asarray([pa[x][t][1] for t in ts], float)
            ny = np.asarray([pa[y][t][0] for t in ts], float); dy = np.asarray([pa[y][t][1] for t in ts], float)
            idx = boot_idx(len(ts))
            bs = nx[idx].sum(1) / dx[idx].sum(1) - ny[idx].sum(1) / dy[idx].sum(1)
            share_diffs[f"{key}|{x}_minus_{y}"] = {"point": float(nx.sum() / dx.sum() - ny.sum() / dy.sum()), "ci95": ci(bs)}
    ps = [arms["c"]["chance"][t]["p_at_least_one"] for t in unseen]
    k_obs = arms["c"]["n_recovered_unseen"]
    p_b1 = {"statement": "Arm (c) recovers >= 3 of the Base-unseen ASTRAL sets (pooled over seeds); arm (a) recovers <= 1.",
            "c": k_obs, "a": arms["a"]["n_recovered_unseen"], "d_measurement": arms["d"]["n_recovered_unseen"],
            "holds": bool(k_obs >= 3 and arms["a"]["n_recovered_unseen"] <= 1)}
    p_b2 = {"statement": "Arm (c)'s recovery rate exceeds its hypergeometric chance rate (one-sided exact test, alpha = 0.05).",
            "observed_recovered": k_obs, "n_unseen": len(unseen), "expected_under_chance": float(sum(ps)),
            "p_value_one_sided": poisson_binomial_tail(ps, k_obs) if k_obs > 0 else 1.0,
            "chance_model": "per unseen target p_t = 1 - (1 - 1/C(N_t, k))^{n_t}; X = sum Bernoulli(p_t); P(X >= observed)",
            "measurement_d": {"expected_under_chance": float(sum(arms["d"]["chance"][t]["p_at_least_one"] for t in unseen)),
                              "p_value_one_sided": poisson_binomial_tail([arms["d"]["chance"][t]["p_at_least_one"] for t in unseen],
                                                                         arms["d"]["n_recovered_unseen"])
                              if arms["d"]["n_recovered_unseen"] > 0 else 1.0}}
    p_b2["holds"] = bool(k_obs > 0 and p_b2["p_value_one_sided"] < 0.05)
    # (c) vs (d) target-level McNemar on unseen recoveries
    rc, rd = set(arms["c"]["recovered_unseen"]), set(arms["d"]["recovered_unseen"])
    n10, n01 = len(rc - rd), len(rd - rc)
    n = n10 + n01
    pm = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)
    doc = {**prov, "block": "23B", "unseen_targets": unseen,
           "P_23B_1": p_b1, "P_23B_2": p_b2,
           "c_vs_d_key_measurement": {"recovered_c": sorted(rc), "recovered_d": sorted(rd), "c_only": n10, "d_only": n01,
                                      "exact_mcnemar_p": pm, "share_diffs_children": share_diffs,
                                      "beta_diffs": diffs},
           "arms": arms, "gen0_shared": {"n": len(g0), "parse_rate": sum(1 for r in g0 if r["recipe"]) / len(g0),
                                         "recovered_unseen": gen0_rec},
           "heaps_median_beta": heaps_sum,
           "pool_sizes": json.loads((DATA_DIR / "pool_sizes.json").read_text())["pool_sizes"],
           "definitions": "docs/phases/PHASE23_PREREG.md"}
    write_json("p23b.json", doc)
    print(json.dumps({k: doc[k] for k in ("P_23B_1", "P_23B_2")}, indent=1, default=str))
    notify(f"MIRA phase23 23B: P-23B-1 holds={p_b1['holds']} (c {p_b1['c']}, a {p_b1['a']}, d {p_b1['d_measurement']}); "
           f"P-23B-2 holds={p_b2['holds']} (p {p_b2['p_value_one_sided']:.3g})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "a", "b"])
    a = ap.parse_args()
    {"parse": cmd_parse, "a": cmd_a, "b": cmd_b}[a.cmd]()


if __name__ == "__main__":
    main()
