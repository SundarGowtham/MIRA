#!/usr/bin/env python
"""
research/phase25_analysis.py -- Phase 25C analysis (docs/phases/PHASE25_PREREG.md, 25C section).

  P-25C-2  (n = 18 Base-unseen sets) arms (e) and (f) each recover >= 8 of the 18.
  P-25C-3  (n = all children, 35 targets x 3 seeds) pooled validity of (e) and of (f)
           each exceeds 0.331 (23B arm (c)'s stored value), point estimate; cluster-bootstrap
           CI over targets and the paired difference vs stored (c) on the same 35 targets.
  Chance rates as P-23B-2; measurements: supply of the missing atom and completion given
  supply, Y kept, novelty vs d1024, McNemar (e)/(f) vs stored (c), the Li3Pr2(BO3)3 row.

Recovery = a child's recipe (parse_one, as 23B) equals ASTRAL's picked set exactly; validity
not required. Stored (c) rows are read from 23B's parse cache (runs/phase23/cache, read only).
Writes results/phase25/p25c.json (refuses to overwrite).

Usage (project venv, PYTHONPATH=.):  python research/phase25_analysis.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

from research.phase23_analysis import Reference, decompose, parse_files, poisson_binomial_tail  # noqa: E402
from research.phase23_common import CACHE_DIR as P23_CACHE  # noqa: E402
from research.phase25_common import (DATA_DIR, N_BOOT, SEED, SEEDS_25C, astral_order, notify,  # noqa: E402
                                     provenance, write_json)

ARMS = ("e", "f")
VALIDITY_BAR = 0.331
RECOVERY_BAR = 8
EXTRA = "Li3Pr2(BO3)3"


def ci(v) -> list:
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [None, None]


def boot_idx(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def mcnemar(a: set, b: set) -> dict:
    n10, n01 = len(a - b), len(b - a)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)
    return {"only_first": n10, "only_second": n01, "exact_mcnemar_p": p}


def main():
    prov = provenance()
    from research.phase18_common import astral_lab
    lab = astral_lab()
    ast = astral_order()
    p22d = json.loads((REPO_ROOT / "results/phase22/p22d.json").read_text())["P_22D_1"]["per_target"]
    unseen = [t for t in ast if p22d[t]["count"] == 0]
    assert len(unseen) == 18 and EXTRA in unseen, unseen
    p23b = json.loads((REPO_ROOT / "results/phase23/p23b.json").read_text())
    assert p23b["unseen_targets"] == unseen
    u23 = json.loads((REPO_ROOT / "results/phase23/p23a.json").read_text())["astral_unseen_sets"]["per_target"]
    need = {t: set(u23[t]["atoms_base_never_proposed_for_target"]) for t in unseen}
    hit = {t: tuple(sorted(lab[t]["phase16_hit_set"])) for t in ast}
    pools = json.loads((DATA_DIR / "pools.json").read_text())["pools"]

    files = {(arm, s): DATA_DIR / f"s{s}_{arm}.jsonl" for arm in ARMS for s in SEEDS_25C}
    miss = [str(p) for p in files.values() if not p.exists()]
    if miss:
        raise SystemExit(f"25C files missing: {miss}")
    rows = {}
    for arm in ARMS:
        rows[arm] = []
        for s in SEEDS_25C:  # the row "seed" field is the request seed; tag the run seed from the file
            rows[arm] += [{**r, "run_seed": s} for r in parse_files([files[(arm, s)]])]
    rows["c"] = [r for s in SEEDS_25C for r in json.loads((P23_CACHE / f"p23b_c_s{s}.json").read_text())["rows"]]
    for arm in ("e", "f"):
        n_exp = 35 * len(SEEDS_25C) * 8 * 8
        assert len(rows[arm]) == n_exp, (arm, len(rows[arm]), n_exp)
    assert len(rows["c"]) == p23b["arms"]["c"]["n_children"]

    def is_hit(r):
        return bool(r["recipe"]) and tuple(sorted(r["recipe"])) == hit[r["target"]]

    out_arms, rec_sets, valid_counts = {}, {}, {}
    for arm in ("e", "f", "c"):
        kids = rows[arm]
        n_t = Counter(r["target"] for r in kids)
        rec_all = sorted({r["target"] for r in kids if is_hit(r)})
        rec_unseen = [t for t in unseen if t in rec_all]
        rec_sets[arm] = set(rec_unseen)
        v = {t: [0, 0] for t in ast}
        for r in kids:
            v[r["target"]][1] += 1
            v[r["target"]][0] += bool(r.get("valid"))
        valid_counts[arm] = v
        entry = {"n_children": len(kids), "parse_rate": sum(1 for r in kids if r["recipe"]) / len(kids),
                 "validity_rate": sum(1 for r in kids if r.get("valid")) / len(kids),
                 "recovered_unseen": rec_unseen, "n_recovered_unseen": len(rec_unseen),
                 "recovered_unseen_by_seed": {s: sorted({r["target"] for r in kids if r["run_seed"] == s and is_hit(r)
                                                         and r["target"] in unseen}) for s in SEEDS_25C}
                 if arm != "c" else None,
                 "recovery_count_per_unseen_target": {t: sum(1 for r in kids if r["target"] == t and is_hit(r))
                                                      for t in unseen},
                 "hits_all_35": {"n": len(rec_all), "targets": rec_all}}
        if arm != "c":
            chance = {}
            for t in unseen:
                pool = set(pools[arm][t])
                k, N = len(hit[t]), len(pool)
                in_pool = all(a in pool for a in hit[t])
                q = 1 / math.comb(N, k) if in_pool and N >= k else 0.0
                chance[t] = {"pool_size": N, "k": k, "all_atoms_in_pool": in_pool, "n_children": n_t[t],
                             "p_at_least_one": 1 - (1 - q) ** n_t[t]}
            ps = [chance[t]["p_at_least_one"] for t in unseen]
            entry["chance"] = chance
            entry["chance_test"] = {"expected_under_chance": float(sum(ps)),
                                    "p_value_one_sided": poisson_binomial_tail(ps, len(rec_unseen))
                                    if rec_unseen else 1.0}
            sw = [r for r in kids if r.get("swap") and r["swap"].get("y")]
            sup = {t: [r for r in sw if r["target"] == t and r["swap"]["y"] in need[t]] for t in unseen}
            entry["swap_stats"] = {
                "n_swaps": len(sw), "kept_y_share": sum(1 for r in sw if r.get("kept_y")) / max(1, len(sw)),
                "fallback_no_swap": sum(1 for r in kids if r.get("swap") and r["swap"].get("fallback_no_swap")),
                "supply_of_missing_atom": {t: {"n_supplied": len(sup[t]),
                                               "n_kept": sum(1 for r in sup[t] if r.get("kept_y")),
                                               "n_completed_exact_set": sum(1 for r in sup[t] if is_hit(r))}
                                           for t in unseen if need[t]},
            }
            tot_s = sum(len(sup[t]) for t in unseen)
            entry["swap_stats"]["supply_total_17"] = tot_s
            entry["swap_stats"]["completion_given_supply_17"] = {
                "n_completed": sum(1 for t in unseen for r in sup[t] if is_hit(r)), "n_supplied": tot_s}
        out_arms[arm] = entry

    # P-25C-3: pooled validity with cluster bootstrap over targets, paired diff vs stored (c)
    idx = boot_idx(len(ast))
    val = {}
    for arm in ARMS:
        num = np.asarray([valid_counts[arm][t][0] for t in ast], float)
        den = np.asarray([valid_counts[arm][t][1] for t in ast], float)
        cn = np.asarray([valid_counts["c"][t][0] for t in ast], float)
        cd = np.asarray([valid_counts["c"][t][1] for t in ast], float)
        bs = num[idx].sum(1) / den[idx].sum(1)
        bd = bs - cn[idx].sum(1) / cd[idx].sum(1)
        val[arm] = {"pooled_validity": float(num.sum() / den.sum()), "ci95": ci(bs),
                    "paired_diff_vs_stored_c": {"point": float(num.sum() / den.sum() - cn.sum() / cd.sum()),
                                                "ci95": ci(bd), "stored_c_recomputed": float(cn.sum() / cd.sum())},
                    "n_children": int(den.sum()), "n_targets": len(ast)}
    p2 = {"statement": "(e) and (f) each recover >= 8 of the 18 Base-unseen ASTRAL sets (n = 18).",
          "n": 18, "e": out_arms["e"]["n_recovered_unseen"], "f": out_arms["f"]["n_recovered_unseen"],
          "stored_c_23B": p23b["arms"]["c"]["n_recovered_unseen"],
          "holds_e": out_arms["e"]["n_recovered_unseen"] >= RECOVERY_BAR,
          "holds_f": out_arms["f"]["n_recovered_unseen"] >= RECOVERY_BAR}
    p2["holds"] = bool(p2["holds_e"] and p2["holds_f"])
    p3 = {"statement": "pooled validity of (e) and of (f) each exceeds 0.331 (23B arm (c)), point estimate "
                       "(n = all children, 35 targets x 3 seeds).",
          "bar": VALIDITY_BAR, "stored_c_23B": p23b["arms"]["c"]["validity_rate"], **val,
          "holds_e": val["e"]["pooled_validity"] > VALIDITY_BAR, "holds_f": val["f"]["pooled_validity"] > VALIDITY_BAR}
    p3["holds"] = bool(p3["holds_e"] and p3["holds_f"])

    ref = Reference()
    doc = {**prov, "block": "25C", "unseen_targets": unseen, "P_25C_2": p2, "P_25C_3": p3,
           "mcnemar_vs_stored_c_18": {"e_vs_c": mcnemar(rec_sets["e"], rec_sets["c"]),
                                      "f_vs_c": mcnemar(rec_sets["f"], rec_sets["c"]),
                                      "e_vs_f": mcnemar(rec_sets["e"], rec_sets["f"])},
           "li3pr2_row": {arm: {"recovered": EXTRA in rec_sets[arm],
                                "n_exact_children": out_arms[arm]["recovery_count_per_unseen_target"][EXTRA],
                                "pool_contains": {a: a in pools[arm][EXTRA] for a in hit[EXTRA]} if arm != "c" else None}
                          for arm in ("e", "f", "c")},
           "arms": out_arms,
           "novelty_children_vs_d1024": {arm: decompose(rows[arm], ref, ast) for arm in ("e", "f", "c")},
           "definitions": "docs/phases/PHASE25_PREREG.md (25C)"}
    write_json("p25c.json", doc)
    print(json.dumps({"P_25C_2": p2, "P_25C_3": {k: v for k, v in p3.items() if k not in ("statement",)},
                      "mcnemar": doc["mcnemar_vs_stored_c_18"], "li3pr2": doc["li3pr2_row"]}, indent=1, default=str))
    notify(f"MIRA phase25 25C: P-25C-2 holds={p2['holds']} (e {p2['e']}/18, f {p2['f']}/18); "
           f"P-25C-3 holds={p3['holds']} (e {val['e']['pooled_validity']:.3f}, f {val['f']['pooled_validity']:.3f})")


if __name__ == "__main__":
    main()
