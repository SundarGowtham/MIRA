#!/usr/bin/env python
"""
research/phase24/stage1_score.py -- Phase 24 Stage 1, the pre-registered test.

Scores every decisive Precursor Genome product-matched comparison
(results/phase24/stage0_comparisons.jsonl) with the three judges as they
stand at main, and with the pre-registered rules. Frozen with
docs/phases/PHASE24_PREREG.md; one run, no edits after seeing results.

Judges (identical call paths to Phase 15 / Phase 17; no judge code edited):
  checker    : 5-channel RUN3 vote, arrows_gate_scoring.gdpo_vote_and_channels
               (a side whose validate() raises counts as a gate failure; both -> uncovered)
  ranker     : ranker v2 score difference (core.ranker.Ranker, validator_version=2),
               as phase17_rf_information_bound.ranker_vote; a side that raises
               counts as a gate failure; both -> uncovered
  comparator : arrows_gate_scoring.comparator_rule (c3_fraction 0.17, scales v2)
Rules:
  carbonate  : prefer the side without a carbonate; tie -> 0.5
  thermo     : prefer the more negative paper `reaction_energy_ev_per_atom`; tie -> 0.5
  tammann    : prefer the lower mean precursor melting point (paper Table 1 values,
               ledger `melting_point_c`); tie -> 0.5 (the paper releases no onset model)
  hotter     : [descriptive, no prediction] prefer the higher dwell temperature
Arms: PRIMARY = decisive comparisons at the same dwell temperature
(spec outcome (a)); SECONDARY = all decisive comparisons, each pair at its own
Tammann-rule temperature (temperature-confounded; see the prereg).
Scoring: winner == actual -> 1, tie -> 0.5, else 0; uncovered items are excluded
for that judge (coverage reported). CIs: cluster bootstrap over product phases,
10,000 resamples, seed 20261207. Paired judge - rule differences are computed
on the items the judge covers, inside the same resample.

Usage (tmux, CPU): PYTHONHASHSEED=0 PYTHONPATH=. uv run python research/phase24/stage1_score.py
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.comparator import load_comparator  # noqa: E402
from core.ranker import Ranker, build_precursor_frequency  # noqa: E402
from core.reward import load_validator  # noqa: E402
from research.ranker_capacity_rssft import SYNTHESIS  # noqa: E402
from research.distributional.arrows_gate_scoring import (  # noqa: E402
    COMPARATOR_SCALES_PATH, comparator_rule, gdpo_vote_and_channels, score_validator,
)
from research.phase24.adapter import recipe_dict, to_route  # noqa: E402
from validator import ThermoChecker  # noqa: E402

CMP = REPO / "results/phase24/stage0_comparisons.jsonl"
OUT = REPO / "results/phase24/stage1_scores.json"
OUT_ITEMS = REPO / "results/phase24/stage1_items.jsonl"
SEED = 20261207
N_BOOT = 10000
JUDGES = ("checker", "ranker", "comparator")
RULES = ("carbonate", "thermo", "tammann", "hotter")


def sgn(x: float, eps: float = 1e-9) -> int:
    return 1 if x > eps else (-1 if x < -eps else 0)


def agree(w, actual):
    if w is None:
        return None
    if w == 0:
        return 0.5
    return 1.0 if w == actual else 0.0


def side_fail_vote(a_ok: bool, b_ok: bool):
    if not a_ok and not b_ok:
        return None
    if not a_ok:
        return -1
    if not b_ok:
        return 1
    return "both_ok"


def rule_votes(r: dict) -> dict:
    out = {}
    ca, cb = r["carbonate_a"], r["carbonate_b"]
    out["carbonate"] = 0 if ca == cb else (1 if not ca else -1)
    ea, eb = r["paper_rxnE_a"], r["paper_rxnE_b"]
    out["thermo"] = None if ea is None or eb is None else sgn(eb - ea)
    ma, mb = r["mp_a"], r["mp_b"]
    if None in ma or None in mb:
        out["tammann"] = None
    else:
        out["tammann"] = sgn(sum(mb) / len(mb) - sum(ma) / len(ma))
    out["hotter"] = sgn(r["T_a"] - r["T_b"])
    return out


def boot(items: list[dict], keys: list[str], pairs: list[tuple[str, str]], rng) -> dict:
    """Cluster bootstrap over product phases. Returns point, CI, n for each key
    and for each paired difference (k1 - k2 on items where k1 is covered)."""
    prods = sorted({it["product"] for it in items})
    idx = {p: i for i, p in enumerate(prods)}
    P = len(prods)

    def sums(k, mask_key=None):
        s = np.zeros(P); n = np.zeros(P)
        for it in items:
            v = it["agree"][k]
            if v is None or (mask_key and it["agree"][mask_key] is None):
                continue
            s[idx[it["product"]]] += v; n[idx[it["product"]]] += 1
        return s, n

    W = rng.multinomial(P, [1.0 / P] * P, size=N_BOOT).astype(float) if P else np.zeros((N_BOOT, 0))
    res = {}
    for k in keys:
        s, n = sums(k)
        pt = s.sum() / n.sum() if n.sum() else None
        bs = (W @ s) / np.maximum(W @ n, 1e-12)
        bs = bs[(W @ n) > 0]
        res[k] = {"agreement": pt, "n": int(n.sum()),
                  "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if pt is not None else None,
                  "n_products": int((n > 0).sum())}
    for k1, k2 in pairs:
        s1, n1 = sums(k1, mask_key=k2)
        s2, _ = sums(k2, mask_key=k1)
        if n1.sum() == 0:
            res[f"{k1}-{k2}"] = None; continue
        pt = (s1.sum() - s2.sum()) / n1.sum()
        den = W @ n1
        bs = ((W @ s1) - (W @ s2)) / np.maximum(den, 1e-12)
        bs = bs[den > 0]
        res[f"{k1}-{k2}"] = {"diff": pt, "n": int(n1.sum()),
                             "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
    return res


def main():
    if OUT.exists() or OUT_ITEMS.exists():
        sys.exit("refusing to overwrite stage1 outputs")
    prereg_commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", "docs/phases/PHASE24_PREREG.md"],
                                   capture_output=True, text=True, cwd=REPO).stdout.strip()
    if not prereg_commit:
        sys.exit("PHASE24_PREREG.md is not committed; refusing to score")
    print("prereg_commit", prereg_commit, "PYTHONHASHSEED", os.environ.get("PYTHONHASHSEED"), flush=True)

    rows = [json.loads(l) for l in CMP.open()]
    dec = [r for r in rows if r["decisive"]]
    print(f"decisive comparisons: {len(dec)}", flush=True)

    validator = load_validator(REPO / "data/cache/mp_formula_set.pkl", REPO / "data/cache/pd_index.json", REPO)
    comparator = load_comparator(REPO / "data/cache/mp_formula_set.pkl", REPO / "data/cache/pd_index.json", REPO)
    scales = json.loads((REPO / COMPARATOR_SCALES_PATH).read_text())["scales"]
    with open(REPO / "data/cache/mp_formula_set.pkl", "rb") as f:
        formula_set = pickle.load(f)
    thermo = ThermoChecker.from_sharded_cache(REPO / "data/cache/pd_index.json", REPO)
    ranker = Ranker(formula_set, thermo, build_precursor_frequency(SYNTHESIS), validator_version=2)

    bd_cache, rk_cache = {}, {}

    def bd(sample, X, route):
        k = (sample, X)
        if k not in bd_cache:
            bd_cache[k] = score_validator(validator, route, X)
        return bd_cache[k]

    def rk(sample, X, route):
        k = (sample, X)
        if k not in rk_cache:
            try:
                rk_cache[k] = float(ranker.score(route, X)[0])
            except Exception as e:  # noqa: BLE001
                rk_cache[k] = None
        return rk_cache[k]

    items = []
    for i, r in enumerate(dec):
        X = r["product"]
        ra, rb = to_route(recipe_dict(r, "a")), to_route(recipe_dict(r, "b"))
        votes = {}
        w, reason, per_ch = gdpo_vote_and_channels(bd(r["a"], X, ra), bd(r["b"], X, rb))
        votes["checker"] = w
        sa, sb = rk(r["a"], X, ra), rk(r["b"], X, rb)
        v = side_fail_vote(sa is not None, sb is not None)
        votes["ranker"] = sgn(sa - sb) if v == "both_ok" else v
        try:
            cw, creason = comparator_rule(comparator, scales, ra, rb, X)
        except Exception as e:  # noqa: BLE001
            cw, creason = None, f"exception:{type(e).__name__}"
        votes["comparator"] = cw
        votes.update(rule_votes(r))
        items.append({
            "product": X, "a": r["a"], "b": r["b"], "actual": r["actual"],
            "carbonate_tied": r["carbonate_tied"], "matched_T": r["matched_T"],
            "votes": votes, "agree": {k: agree(votes[k], r["actual"]) for k in votes},
            "checker_reason": reason, "comparator_reason": creason,
        })
        if (i + 1) % 25 == 0:
            print(f"  scored {i + 1}/{len(dec)}", flush=True)

    rng = np.random.default_rng(SEED)
    keys = list(JUDGES) + list(RULES)
    pairs = [(j, rl) for rl in ("carbonate", "thermo", "tammann", "hotter") for j in JUDGES]
    out = {"prereg_commit": prereg_commit, "seed": SEED, "n_boot": N_BOOT,
           "pythonhashseed": os.environ.get("PYTHONHASHSEED"), "arms": {}}
    arms = {"primary_matched_T": [it for it in items if it["matched_T"]],
            "secondary_tammann_normalized": items}
    for arm, its in arms.items():
        a = {}
        for stratum, sub in (("all", its), ("carbonate_tied", [it for it in its if it["carbonate_tied"]]),
                             ("carbonate_untied", [it for it in its if not it["carbonate_tied"]])):
            a[stratum] = boot(sub, keys, pairs, rng) if sub else None
            if sub:
                a[stratum]["n_items"] = len(sub)
                a[stratum]["coverage"] = {j: sum(it["votes"][j] is not None for it in sub) / len(sub) for j in keys}
        per = defaultdict(lambda: {"n": 0, **{k: [0.0, 0] for k in keys}})
        for it in its:
            p = per[it["product"]]; p["n"] += 1
            for k in keys:
                if it["agree"][k] is not None:
                    p[k][0] += it["agree"][k]; p[k][1] += 1
        a["per_product"] = {x: {"n": v["n"], **{k: (v[k][0] / v[k][1] if v[k][1] else None, v[k][1]) for k in keys}}
                            for x, v in sorted(per.items(), key=lambda kv: -kv[1]["n"])}
        out["arms"][arm] = a

    # pre-registered verdicts, computed identically for both arms; primary = matched_T
    above0 = lambda d: d is not None and d["ci95"][0] > 0  # noqa: E731
    out["verdicts"] = {}
    for arm in arms:
        P = out["arms"][arm]
        v = {}
        v["P-24-1"] = {"holds": not any(above0(P["all"][f"{j}-carbonate"]) for j in JUDGES),
                       "judges_beating_rule": [j for j in JUDGES if above0(P["all"][f"{j}-carbonate"])],
                       "informative": all(P["all"][f"{j}-carbonate"] is not None
                                          and P["all"][f"{j}-carbonate"]["ci95"][1] <= 0.10 for j in JUDGES)}
        v["P-24-2"] = {"holds": P["all"]["thermo"]["ci95"][0] > 0.5}
        v["P-24-3"] = {"holds": not any(above0(P["all"][f"{j}-thermo"]) for j in JUDGES),
                       "judges_beating_thermo": [j for j in JUDGES if above0(P["all"][f"{j}-thermo"])],
                       "informative": all(P["all"][f"{j}-thermo"] is not None
                                          and P["all"][f"{j}-thermo"]["ci95"][1] <= 0.10 for j in JUDGES)}
        tied = P["carbonate_tied"]
        if tied is None or tied["n_items"] < 40:
            v["P-24-4"] = {"holds": None, "status": "UNTESTABLE"}
        else:
            v["P-24-4"] = {"holds": tied["checker"]["ci95"][0] > 0.5}
        out["verdicts"][arm] = v
    OUT.write_text(json.dumps(out, indent=1, default=str))
    with OUT_ITEMS.open("w") as f:
        for it in items:
            f.write(json.dumps(it, default=str) + "\n")
    print(json.dumps(out["verdicts"], indent=1))
    for arm in arms:
        print(f"\n== {arm}")
        for st in ("all", "carbonate_tied", "carbonate_untied"):
            s = out["arms"][arm][st]
            if not s:
                continue
            print(f"  [{st}] n_items={s['n_items']}")
            for k in keys:
                print(f"    {k:11s} {s[k]['agreement']!s:.6} n={s[k]['n']} ci={s[k]['ci95']}")
            for j in JUDGES:
                for rl in ("carbonate", "thermo", "tammann", "hotter"):
                    d = s.get(f"{j}-{rl}")
                    if d:
                        print(f"    {j}-{rl}: {d['diff']:+.3f} n={d['n']} ci=[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
