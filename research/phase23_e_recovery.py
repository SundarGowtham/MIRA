#!/usr/bin/env python
"""
research/phase23_e_recovery.py -- [E] post-hoc detail on 23B recoveries (not pre-registered).

For arms a and c: every child that matched an unseen target's ASTRAL set (swap, kept_y, valid,
generation); for arm c: conversion from "swap supplied a needed atom" to exact-set recovery, and the
supply count expected if Y is uniform over the pool (|needed ∩ pool| / N per child, redraw ignored).
Output: results/phase23/p23b_e_recovery.json (new file).
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / "research"))
from research.phase22_common import astral_targets  # noqa: E402
from research.phase23_common import DATA_DIR, SEEDS_23B, pool_for, provenance, write_json  # noqa: E402
from research.phase23_analysis import Reference, cached  # noqa: E402


def main():
    prov = provenance()
    from research.phase18_common import astral_lab
    lab = astral_lab(); ref = Reference(); ast = astral_targets()
    p22d = json.loads((REPO_ROOT / "results/phase22/p22d.json").read_text())["P_22D_1"]["per_target"]
    unseen = [t for t in ast if p22d[t]["count"] == 0]
    hit = {t: tuple(sorted(lab[t]["phase16_hit_set"])) for t in ast}
    need = {t: {a for a in hit[t] if a not in ref.atoms[t]} for t in unseen}
    out = {**prov, "label": "[E] post-hoc, not pre-registered", "need": {t: sorted(v) for t, v in need.items()}}
    for arm in ("a", "c"):
        kids = [r for s in SEEDS_23B for r in cached(f"p23b_{arm}_s{s}", [DATA_DIR / f"s{s}_{arm}.jsonl"])]
        rec = [r for r in kids if r["target"] in unseen and r["recipe"] and tuple(sorted(r["recipe"])) == hit[r["target"]]]
        out[arm] = {"recovering_children": [
            {"target": r["target"], "seed": r["seed"], "gen": r["gen"], "valid": bool(r.get("valid")),
             "swap_x": (r.get("swap") or {}).get("x"), "swap_y": (r.get("swap") or {}).get("y"),
             "y_is_needed": bool(r.get("swap") and r["swap"].get("y") in need[r["target"]]),
             "kept_y": r.get("kept_y")} for r in rec],
            "n_recovering_children": len(rec), "n_valid": sum(1 for r in rec if r.get("valid"))}
        if arm == "c":
            sup = [r for r in kids if r["target"] in unseen and r.get("swap") and r["swap"].get("y") in need[r["target"]]]
            exp = 0.0
            nk = Counter(r["target"] for r in kids)
            for t in unseen:
                pool = pool_for(t, "c")
                exp += nk[t] * len(need[t] & set(pool)) / len(pool)
            conv = [r for r in sup if r["recipe"] and tuple(sorted(r["recipe"])) == hit[r["target"]]]
            out[arm]["supply"] = {
                "n_supplied_needed_atom": len(sup), "expected_if_y_uniform": exp,
                "n_kept": sum(1 for r in sup if r.get("kept_y")),
                "n_exact_set_after_supply": len(conv),
                "targets_recovered_via_supply": sorted({r["target"] for r in conv}),
                "n_recovering_children_without_needed_supply": sum(1 for r in rec if not (r.get("swap") and r["swap"].get("y") in need[r["target"]])),
                "by_target": {t: {"supplied": sum(1 for r in sup if r["target"] == t),
                                  "exact": sum(1 for r in conv if r["target"] == t)} for t in unseen}}
    p = write_json("p23b_e_recovery.json", out)
    print(json.dumps({k: v for k, v in out.items() if k in ("a", "c")}, indent=1, default=str)[:6000]); print(p)


if __name__ == "__main__":
    main()
