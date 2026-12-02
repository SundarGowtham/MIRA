#!/usr/bin/env python
"""
research/phase22_verifier.py -- 22B, a learned lab verifier
(docs/phases/PHASE22_PREREG.md, 22B).

Pairs
  ARROWS3: within-temperature pairs of measured routes whose target weight
    fractions differ by >= 5 wt% (finding 27/34's primary threshold), loaded
    with research/distributional/arrows_gate_scoring.py; winner = higher wt%.
  ASTRAL: the within-target pair (traditional vs predicted), winner = higher
    best measured phase purity; route temperature = that route's best T;
    amounts from the same balance solver as ARROWS3.
  Tie stratum: both recipes have the same carbonate status, carbonate set
    = arrows_gate_scoring.CARBONATES (finding 34's definition).

Features per recipe (fixed): every ranker v2 objective value, every validator
v2 channel, precursor-class flags (carbonate, hydroxide, nitrate, oxide,
other), number of precursors, maximum temperature. Missing values -> 0 plus a
missing indicator. A verifier sees x_a - x_b.

Verifiers
  V1: L2 logistic regression, C = 1.0 (features standardized on the train split)
  V2: gradient boosting, depth 3, 200 trees, learning rate 0.05 (sklearn
      GradientBoostingClassifier, random_state 20261125)
  V3: Eureka-style programs written by Base Qwen3-8B (data_curation/phase22_eureka.py);
      this module scores a program's source with program_scores().
Training pairs are symmetrized (each pair also enters as (b - a, 0)).
Agreement on a test pair: 1 if the predicted winner is the lab winner, 0 if
not, 0.5 on an exact tie. CI: bootstrap over recipes
(arrows_gate_scoring.cluster_bootstrap_ci), seed 20261125, 10,000 draws.

Usage: python research/phase22_verifier.py features   (cache, not an analysis)
"""
from __future__ import annotations

import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "distributional"))
from research.phase22_common import ASTRAL_PATH, OUT_DIR, SEED, N_BOOT  # noqa: E402

THRESHOLD = 5.0
FEAT_CACHE = OUT_DIR / "_22b_features.json"
CLASSES = ("carbonate", "hydroxide", "nitrate", "oxide", "other")


def precursor_class(f: str) -> str:
    if "CO3" in f:
        return "carbonate"
    if "OH" in f:
        return "hydroxide"
    if "NO3" in f:
        return "nitrate"
    try:
        from pymatgen.core import Composition
        els = {e.symbol for e in Composition(f).elements}
        if els and "O" in els and len(els) == 2:
            return "oxide"
    except Exception:
        pass
    return "other"


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def route_features(route, target, max_T, validator, ranker, lit):
    from core.ranker import OBJECTIVE_NAMES
    f = {}
    try:
        _, rb = ranker.score(route, target, lit_T=lit.get(target, {}).get("max_T"),
                             lit_n_ops=lit.get(target, {}).get("n_ops"))
    except Exception:
        rb = {}
    for o in OBJECTIVE_NAMES:
        f[f"rk_{o}"] = _num(rb.get(o))
    f["rk_reward"] = _num(rb.get("reward"))
    try:
        _, vb = validator.validate(route, target)
    except Exception:
        vb = {}
    for k in sorted(vb):
        if k.endswith("_gradeability") or k in ("validator_version",):
            continue
        if _num(vb[k]) is not None or vb[k] is None:
            f[f"val_{k}"] = _num(vb[k])
    forms = [p.formula for p in route.precursors]
    for c in CLASSES:
        f[f"cls_{c}"] = float(any(precursor_class(x) == c for x in forms))
    f["n_precursors"] = float(len(set(forms)))
    f["max_T"] = float(max_T) if max_T is not None else None
    return f, rb


def build_features():
    """Feature dicts for every ARROWS3 entry and both routes of every ASTRAL
    target (cached). Not an analysis: no P-22 number."""
    if FEAT_CACHE.exists():
        return json.loads(FEAT_CACHE.read_text())
    import research.distributional.arrows_gate_scoring as a
    from core.reward import load_validator
    from research.phase22_common import Scorer
    sc = Scorer()
    validator = load_validator(formula_set_path=REPO_ROOT / "data/cache/mp_formula_set.pkl",
                               pd_index_path=REPO_ROOT / "data/cache/pd_index.json", project_root=REPO_ROOT,
                               validator_version=2)
    recs = []
    for name, tgt in a.CANONICAL_TARGET.items():
        es, tf = a.load_target_entries(name)
        for e in es:
            route = a.build_route(tf, e["precursors"], e["amounts"], e["temp_C"], e["atmosphere"])
            f, rb = route_features(route, tf, e["temp_C"], validator, sc.ranker, sc.lit)
            recs.append({"source": "arrows3", "group": f"{name}|{e['temp_str']}", "target": name,
                         "set": e["precursor_set"], "precursors": e["precursors"], "temp_C": e["temp_C"],
                         "outcome": e["wt_pct"], "features": f, "ranker_reward": f["rk_reward"] or 0.0})
    for t in json.loads(ASTRAL_PATH.read_text())["targets"]:
        for kind in ("traditional", "predicted"):
            pur = t.get("trad_best_purity" if kind == "traditional" else "pred_best_purity")
            T = t.get("trad_best_T" if kind == "traditional" else "pred_best_T")
            if pur is None:
                continue
            amts = a.solve_balanced_amounts(t[kind], t["target"]) or [1.0] * len(t[kind])
            route = a.build_route(t["target"], t[kind], amts, float(T) if T else 900.0, "air")
            f, rb = route_features(route, t["target"], T, validator, sc.ranker, sc.lit)
            recs.append({"source": "astral", "group": t["target"], "target": t["target"],
                         "set": f"{t['target']}|{kind}", "precursors": t[kind], "temp_C": T, "outcome": pur,
                         "features": f, "ranker_reward": f["rk_reward"] or 0.0, "amounts_solved": amts != [1.0] * len(t[kind])})
    FEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    FEAT_CACHE.write_text(json.dumps(recs))
    return recs


def is_carb(precs) -> bool:
    import research.distributional.arrows_gate_scoring as a
    return any(p in a.CARBONATES for p in precs)


def make_pairs(recs, source):
    by = defaultdict(list)
    for r in recs:
        if r["source"] == source:
            by[r["group"]].append(r)
    out = []
    for grp in by.values():
        for x, y in itertools.combinations(grp, 2):
            d = x["outcome"] - y["outcome"]
            if source == "arrows3" and abs(d) < THRESHOLD - 1e-9:
                continue
            if d == 0:
                continue
            out.append({"a": x, "b": y, "label": 1 if d > 0 else 0, "set_a": x["set"], "set_b": y["set"],
                        "tie_stratum": is_carb(x["precursors"]) == is_carb(y["precursors"]),
                        "target": x["target"]})
    return out


def feature_names(recs):
    return sorted({k for r in recs for k in r["features"]})


def vec(f, names):
    v, m = [], []
    for k in names:
        x = f.get(k)
        v.append(0.0 if x is None else float(x))
        m.append(1.0 if x is None else 0.0)
    return v + m


def diff(p, names):
    va, vb = vec(p["a"]["features"], names), vec(p["b"]["features"], names)
    return [x - y for x, y in zip(va, vb)]


def fit_predict(kind: str, train, test, names):
    import numpy as np
    X = np.array([diff(p, names) for p in train] + [[-x for x in diff(p, names)] for p in train])
    y = np.array([p["label"] for p in train] + [1 - p["label"] for p in train])
    Xt = np.array([diff(p, names) for p in test]) if test else np.zeros((0, X.shape[1]))
    if len(set(y)) < 2:
        return [0.5] * len(test)
    if kind == "V1":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler(with_mean=False).fit(X)
        m = LogisticRegression(C=1.0, penalty="l2", max_iter=5000).fit(sc.transform(X), y)
        return list(m.predict_proba(sc.transform(Xt))[:, 1]) if len(Xt) else []
    from sklearn.ensemble import GradientBoostingClassifier
    m = GradientBoostingClassifier(max_depth=3, n_estimators=200, learning_rate=0.05, random_state=SEED).fit(X, y)
    return list(m.predict_proba(Xt)[:, 1]) if len(Xt) else []


def agreement_from_prob(prob, label) -> float:
    if abs(prob - 0.5) < 1e-12:
        return 0.5
    return 1.0 if (prob > 0.5) == (label == 1) else 0.0


def agreement_from_scores(sa, sb, label) -> float:
    if sa is None or sb is None or sa == sb:
        return 0.5
    return 1.0 if (sa > sb) == (label == 1) else 0.0


def ci_agreement(pairs, key, seed=SEED):
    import research.distributional.arrows_gate_scoring as a
    rng = random.Random(seed)
    f = lambda ps: sum(p[key] for p in ps) / len(ps)
    lo, hi = a.cluster_bootstrap_ci(pairs, f, rng, n_boot=N_BOOT)
    return [lo, hi]


def ci_diff(pairs, k1, k2, seed=SEED):
    import research.distributional.arrows_gate_scoring as a
    rng = random.Random(seed)
    f = lambda ps: sum(p[k1] - p[k2] for p in ps) / len(ps)
    lo, hi = a.cluster_bootstrap_ci(pairs, f, rng, n_boot=N_BOOT)
    return [lo, hi]


# ------------------------------------------------------------- V3 programs
SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ("abs", "min", "max", "sum", "len", "range", "float", "int", "bool", "round",
                           "sorted", "any", "all", "zip", "enumerate", "isinstance", "dict", "list", "tuple")}


def compile_program(src: str):
    """Compile a model-written `def score(f): ...` with no imports and a safe
    builtin set; returns the callable or raises."""
    import math as _math
    banned = ("import", "open(", "exec", "eval", "__", "globals", "locals", "compile", "os.", "sys.")
    if any(b in src for b in banned):
        raise ValueError("program uses a banned construct")
    g = {"__builtins__": SAFE_BUILTINS, "math": _math}
    exec(compile(src, "<v3>", "exec"), g)
    fn = g.get("score")
    if not callable(fn):
        raise ValueError("no score(f) function")
    return fn


def program_scores(fn, recs):
    out = {}
    for r in recs:
        f = {k: (v if v is not None else None) for k, v in r["features"].items()}
        try:
            v = fn(dict(f))
            out[r["set"] + "|" + str(r["temp_C"])] = float(v) if v is not None and math.isfinite(float(v)) else None
        except Exception:
            out[r["set"] + "|" + str(r["temp_C"])] = None
    return out


def program_agreement(fn, pairs) -> float | None:
    vals = []
    for p in pairs:
        try:
            sa, sb = fn(dict(p["a"]["features"])), fn(dict(p["b"]["features"]))
            sa = float(sa) if sa is not None else None
            sb = float(sb) if sb is not None else None
        except Exception:
            sa = sb = None
        vals.append(agreement_from_scores(sa, sb, p["label"]))
    return sum(vals) / len(vals) if vals else None


if __name__ == "__main__":
    if sys.argv[1:] == ["features"]:
        recs = build_features()
        print(len(recs), "records;", len(feature_names(recs)), "features")
