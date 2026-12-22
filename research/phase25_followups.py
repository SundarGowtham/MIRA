#!/usr/bin/env python
"""
research/phase25_followups.py -- Phase 25C follow-ups, all exploratory [E] (requested 2026-12-22,
after the 25C verdicts; not preregistered).

  F1  supply-matched comparison: per target, missing-atom supplies vs recovery for (c), (e), (f);
      completion-per-supply per arm with a cluster-bootstrap CI over the 17 blocked targets; and a
      counterfactual: recoveries predicted for (e)/(f) if each supply completed at (c)'s rate.
  F2  leave-one-target-out: (e)/(f) recovery count and exact McNemar p vs stored (c), dropping each
      of the 18 Base-unseen targets in turn.
  F3  size-matched random control (analytic): P(a random size-|e| subset of (c)'s pool contains the
      missing atom) = |e|/|c| (one atom, atom in (c)'s pool for all 17); expected coverage vs
      observed. Same for (f).
  F4  provenance of the missing atom for each target whose (e) pool covers it: the other ASTRAL
      targets Base writes the atom for in d1024 (count of parsed samples containing it).

Inputs (read only): data/novelty/phase25/{pools.json, s*_{e,f}.jsonl}, runs/phase23/cache/p23b_c_s*.json,
results/phase25/{p25c.json, p25c0.json}, results/phase22/_recipes_d1024_astral.json, p23a/p22d.
Writes results/phase25/p25c_followups.json (refuses to overwrite).

Usage (tmux, project venv): PYTHONPATH=. PYTHONHASHSEED=0 python research/phase25_followups.py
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

from research.phase23_analysis import parse_files  # noqa: E402
from research.phase23_common import CACHE_DIR as P23_CACHE  # noqa: E402
from research.phase25_common import (DATA_DIR, N_BOOT, SEED, SEEDS_25C, astral_order, blocked_17,  # noqa: E402
                                     d1024_recipes, notify, provenance, write_json)

ARMS = ("c", "e", "f")


def mcnemar(a: set, b: set) -> dict:
    n10, n01 = len(a - b), len(b - a)
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)
    return {"only_first": n10, "only_second": n01, "exact_mcnemar_p": p}


def ci(v) -> list:
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def main():
    prov = provenance()
    from research.phase18_common import astral_lab
    lab = astral_lab()
    ast = astral_order()
    p25c = json.loads((REPO_ROOT / "results/phase25/p25c.json").read_text())
    c0 = json.loads((REPO_ROOT / "results/phase25/p25c0.json").read_text())["per_target"]
    unseen = p25c["unseen_targets"]
    u23 = json.loads((REPO_ROOT / "results/phase23/p23a.json").read_text())["astral_unseen_sets"]["per_target"]
    need = {t: set(u23[t]["atoms_base_never_proposed_for_target"]) for t in unseen}  # as 23B / p25c
    blocked = blocked_17()  # normalized missing atom
    B = list(blocked)
    hit = {t: tuple(sorted(lab[t]["phase16_hit_set"])) for t in ast}
    pools = json.loads((DATA_DIR / "pools.json").read_text())["pools"]

    rows = {"c": [r for s in SEEDS_25C for r in json.loads((P23_CACHE / f"p23b_c_s{s}.json").read_text())["rows"]]}
    for arm in ("e", "f"):
        rows[arm] = parse_files([DATA_DIR / f"s{s}_{arm}.jsonl" for s in SEEDS_25C])

    def is_hit(r):
        return bool(r["recipe"]) and tuple(sorted(r["recipe"])) == hit[r["target"]]

    rec, per = {}, {}
    for arm in ARMS:
        rec[arm] = {t for t in unseen if any(is_hit(r) for r in rows[arm] if r["target"] == t)}
        assert sorted(rec[arm]) == sorted(p25c["arms"][arm]["recovered_unseen"]), arm  # matches p25c.json
        sw = [r for r in rows[arm] if r.get("swap") and r["swap"].get("y")]
        per[arm] = {}
        for t in B:
            sup = [r for r in sw if r["target"] == t and r["swap"]["y"] in need[t]]
            per[arm][t] = {"n_supplied": len(sup), "n_completed": sum(1 for r in sup if is_hit(r)),
                           "n_exact_children": sum(1 for r in rows[arm] if r["target"] == t and is_hit(r)),
                           "recovered": t in rec[arm]}
    assert sum(v["n_supplied"] for v in per["c"].values()) == 30  # 23B's stored supply count

    # ---------------- F1
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(B), size=(N_BOOT, len(B)))
    S = {a: np.array([per[a][t]["n_supplied"] for t in B], float) for a in ARMS}
    C = {a: np.array([per[a][t]["n_completed"] for t in B], float) for a in ARMS}
    R = {a: np.array([per[a][t]["recovered"] for t in B], float) for a in ARMS}
    rate, rate_bs = {}, {}
    for a in ARMS:
        rate[a] = float(C[a].sum() / S[a].sum())
        rate_bs[a] = C[a][idx].sum(1) / np.where(S[a][idx].sum(1) > 0, S[a][idx].sum(1), np.nan)
    f1 = {"targets": B, "per_target": {t: {a: per[a][t] for a in ARMS} for t in B},
          "completion_per_supply": {a: {"point": rate[a], "ci95": ci(rate_bs[a]),
                                        "n_completed": int(C[a].sum()), "n_supplied": int(S[a].sum())} for a in ARMS},
          "completion_diff_vs_c": {a: {"point": rate[a] - rate["c"], "ci95": ci(rate_bs[a] - rate_bs["c"])}
                                   for a in ("e", "f")},
          "supply_per_target_median": {a: float(np.median(S[a])) for a in ARMS},
          "recovered_17": {a: int(R[a].sum()) for a in ARMS},
          "recovered_with_zero_supply": {a: [t for t in B if per[a][t]["recovered"] and per[a][t]["n_supplied"] == 0]
                                         for a in ARMS},
          "recovery_rate_by_supply_bin": {}}
    # counterfactual: each supply completes independently at another arm's rate
    cf = {}
    for a in ("e", "f"):
        for src in ("c", a):
            for tgt in (a, "c"):
                if src == tgt:
                    continue
                pred = float(np.sum(1 - (1 - rate[src]) ** S[tgt]))
                pred_bs = np.nansum(1 - (1 - rate_bs[src][:, None]) ** S[tgt][None, :], 1)
                cf[f"{tgt}_supply_at_{src}_rate"] = {"predicted_recovered_17": pred, "ci95_over_rate": ci(pred_bs),
                                                     "observed_recovered_17": int(R[tgt].sum())}
    f1["counterfactual"] = cf
    bins = [(0, 0), (1, 5), (6, 15), (16, 10 ** 6)]
    for a in ARMS:
        f1["recovery_rate_by_supply_bin"][a] = {
            f"{lo}-{hi if hi < 10 ** 6 else 'inf'}": {"n_targets": int(((S[a] >= lo) & (S[a] <= hi)).sum()),
                                                     "n_recovered": int(R[a][(S[a] >= lo) & (S[a] <= hi)].sum())}
            for lo, hi in bins}

    # ---------------- F2
    f2 = {}
    for a in ("e", "f"):
        drops = {}
        for t in unseen:
            keep = set(unseen) - {t}
            ra, rc = rec[a] & keep, rec["c"] & keep
            drops[t] = {"n_recovered": len(ra), "n_c": len(rc), **mcnemar(ra, rc),
                        "dropped_target_status": ("both" if t in rec[a] and t in rec["c"] else
                                                  f"{a}_only" if t in rec[a] else "c_only" if t in rec["c"] else "neither")}
        ps = [d["exact_mcnemar_p"] for d in drops.values()]
        f2[f"{a}_vs_c"] = {"full": {"n_recovered": len(rec[a]), "n_c": len(rec["c"]), **mcnemar(rec[a], rec["c"])},
                          "drop_one": drops, "p_range": [min(ps), max(ps)],
                          "n_drops_p_below_0.05": sum(p < 0.05 for p in ps)}

    # ---------------- F3
    f3 = {}
    for a in ("e", "f"):
        pt = {}
        for t in B:
            atom = blocked[t]
            nc, na = len(pools["c"][t]), len(pools[a][t])
            assert atom in set(pools["c"][t])
            pt[t] = {"missing_atom": atom, "size_c": nc, f"size_{a}": na, "p_random_contains": na / nc,
                     f"observed_{a}_contains": atom in set(pools[a][t])}
        ps = [v["p_random_contains"] for v in pt.values()]
        obs = sum(v[f"observed_{a}_contains"] for v in pt.values())
        dist = np.zeros(len(ps) + 1)
        dist[0] = 1.0
        for p in ps:
            dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
            dist[0] *= 1 - p
        f3[a] = {"per_target": pt, "expected_coverage_17": float(sum(ps)), "observed_coverage_17": obs,
                 "p_value_at_least_observed": float(dist[obs:].sum())}

    # ---------------- F4
    rec_d = d1024_recipes()
    f4 = {}
    for t in B:
        atom = blocked[t]
        if atom not in set(pools["e"][t]):
            continue
        writers = {u: sum(1 for r in rec_d[u] if atom in r) for u in ast if u != t}
        writers = {u: n for u, n in sorted(writers.items(), key=lambda kv: -kv[1]) if n > 0}
        f4[t] = {"missing_atom": atom, "written_for": writers, "n_targets": len(writers),
                 "n_samples_total": sum(writers.values()),
                 "own_target_count": sum(1 for r in rec_d[t] if atom in r),
                 "f_sources_of_missing_atom": c0[t]["f_sources_of_missing_atom"],
                 "recovered_e": t in rec["e"], "recovered_f": t in rec["f"], "recovered_c": t in rec["c"]}
    by_atom = {}
    for t, v in f4.items():
        by_atom.setdefault(v["missing_atom"], {"targets_blocked": [], "written_for": v["written_for"]})
        by_atom[v["missing_atom"]]["targets_blocked"].append(t)

    doc = {**prov, "block": "25C follow-ups", "tag": "[E] exploratory, requested after the 25C verdicts",
           "F1_supply_matched": f1, "F2_leave_one_target_out": f2, "F3_size_matched_random": f3,
           "F4_provenance": {"per_target": f4, "by_atom": by_atom,
                             "n_d1024_samples_per_target": {u: len(rec_d[u]) for u in ast}},
           "F5_unlock_value": "skipped by the user (2026-12-22)"}
    write_json("p25c_followups.json", doc)
    print(json.dumps({"F1": {k: f1[k] for k in ("completion_per_supply", "completion_diff_vs_c", "recovered_17",
                                                "counterfactual", "recovery_rate_by_supply_bin",
                                                "recovered_with_zero_supply", "supply_per_target_median")},
                      "F2": {k: {kk: vv for kk, vv in v.items() if kk != "drop_one"} for k, v in f2.items()},
                      "F2_knbwo6": {k: v["drop_one"]["KNbWO6"] for k, v in f2.items()},
                      "F3": {a: {k: v for k, v in f3[a].items() if k != "per_target"} for a in f3},
                      "F4_by_atom": by_atom}, indent=1))
    for t in B:
        print(f"{t:14s} " + " ".join(f"{a}:S={per[a][t]['n_supplied']:3d} C={per[a][t]['n_completed']:2d} "
                                     f"R={int(per[a][t]['recovered'])}" for a in ARMS))
    notify("MIRA phase25 25C follow-ups done")


if __name__ == "__main__":
    main()
