#!/usr/bin/env python
"""
research/phase27_c.py -- Phase 27C (docs/phases/PHASE27_SPEC.md, 27C). CPU, stored data, [E].

Does the model favor the missing ingredient, or keep whatever it is offered?
Reads the stored 25C children (data/novelty/phase25/s{2311,2312,2313}_{e,f}.jsonl, read only).

Keep = the offered ingredient (swap.y) appears in the child's recipe: the stored `kept_y` field,
computed at search time by data_curation/phase25_search.py with the search's own normalization.
"Missing" = swap.y is the atom Base never proposed for that target (p23a.json,
atoms_base_never_proposed_for_target); "other" = every other offered ingredient.

  1. Reproduce the committed totals (e 196/239 vs 5421/6481; f 193/241 vs 5244/6479). Abort on mismatch.
  2. Within the 17 blocked compounds, paired by compound: keep(missing) - keep(other), mean of
     per-compound differences, 95% cluster bootstrap over compounds (10,000 draws, seed 20261227).
  3. Within the 17: validity of children that kept the missing atom vs children that kept another.
  4. Offers already present in either parent; step 2 again without them.

Writes results/phase27/p27c.json (refuses to overwrite).
Usage (project venv):  PYTHONPATH=. python research/phase27_c.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.phase25_common import DATA_DIR, SEEDS_25C, astral_order, write_json  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase27"
N_BOOT = 10_000
SEED = 20261227
EXPECTED = {"e": (196, 239, 5421, 6481), "f": (193, 241, 5244, 6479)}


def git(*a):
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), *a], text=True).strip()


def load(arm):
    rows = []
    for s in SEEDS_25C:
        with open(DATA_DIR / f"s{s}_{arm}.jsonl") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                sw = r.get("swap") or {}
                rows.append({"target": r["target"], "y": sw.get("y"), "kept": bool(r.get("kept_y")),
                             "valid": bool(r.get("valid")), "parsed": bool(r.get("recipe")),
                             "in_parent": any(sw.get("y") in (p.get("recipe") or []) for p in r.get("parents") or []),
                             "run_seed": s})
    return rows


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [None, None]


def paired(per, comps, rng_seed=SEED):
    """per[t] = (k_miss, n_miss, k_oth, n_oth). Mean of per-compound diffs + pooled diff, cluster bootstrap."""
    comps = [t for t in comps if per[t][1] > 0 and per[t][3] > 0]
    a = np.array([per[t] for t in comps], float)
    if not len(a):
        return {"n_compounds": 0}
    d = a[:, 0] / a[:, 1] - a[:, 2] / a[:, 3]
    idx = np.random.default_rng(rng_seed).integers(0, len(a), size=(N_BOOT, len(a)))
    bm = d[idx].mean(1)
    s = a[idx].sum(1)
    bp = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    tot = a.sum(0)
    return {"n_compounds": len(comps), "compounds": comps,
            "missing": {"k": int(tot[0]), "n": int(tot[1]), "rate": tot[0] / tot[1]},
            "other": {"k": int(tot[2]), "n": int(tot[3]), "rate": tot[2] / tot[3]},
            "mean_per_compound_diff": float(d.mean()), "mean_per_compound_diff_ci95": ci(bm),
            "pooled_diff": float(tot[0] / tot[1] - tot[2] / tot[3]), "pooled_diff_ci95": ci(bp),
            "n_compounds_missing_higher": int((d > 0).sum()), "n_compounds_missing_lower": int((d < 0).sum()),
            "per_compound": {t: {"k_miss": int(per[t][0]), "n_miss": int(per[t][1]),
                                 "k_oth": int(per[t][2]), "n_oth": int(per[t][3]), "diff": float(dd)}
                             for t, dd in zip(comps, d)}}


def main():
    out_path = OUT_DIR / "p27c.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    u23 = json.loads((REPO_ROOT / "results/phase23/p23a.json").read_text())["astral_unseen_sets"]["per_target"]
    need = {t: set(v["atoms_base_never_proposed_for_target"]) for t, v in u23.items()}
    blocked = [t for t in astral_order() if need.get(t)]
    assert len(blocked) == 17, blocked

    res = {"block": "27C", "tag": "[E]", "spec": "docs/phases/PHASE27_SPEC.md",
           "repo_head_at_run": git("rev-parse", "HEAD"), "seed": SEED, "n_boot": N_BOOT,
           "source_files": [str((DATA_DIR / f"s{s}_{a}.jsonl").relative_to(REPO_ROOT))
                            for a in ("e", "f") for s in SEEDS_25C],
           "blocked_17": blocked, "missing_atom": {t: sorted(need[t]) for t in blocked}, "arms": {}}
    all_rows = {}
    for arm in ("e", "f"):
        rows = load(arm)
        all_rows[arm] = rows
        assert all(r["y"] for r in rows), "child without an offered ingredient"
        is_m = [r["y"] in need.get(r["target"], set()) for r in rows]
        km = sum(r["kept"] for r, m in zip(rows, is_m) if m)
        nm = sum(is_m)
        ko = sum(r["kept"] for r, m in zip(rows, is_m) if not m)
        no = len(rows) - nm
        step1 = {"missing": [km, nm, km / nm], "other_all_35": [ko, no, ko / no],
                 "expected": EXPECTED[arm], "matches": (km, nm, ko, no) == EXPECTED[arm]}
        if not step1["matches"]:
            print(json.dumps(step1))
            raise SystemExit(f"27C step 1 MISMATCH for arm {arm}: stop and report")

        def per_compound(keep_filter=lambda r: True):
            per = {t: [0, 0, 0, 0] for t in blocked}
            for r, m in zip(rows, is_m):
                if r["target"] not in per or not keep_filter(r):
                    continue
                j = 0 if m else 2
                per[r["target"]][j] += r["kept"]
                per[r["target"]][j + 1] += 1
            return per

        step2 = paired(per_compound(), blocked)
        # step 3: validity among kept children, missing vs other, within the 17
        vper = {t: [0, 0, 0, 0] for t in blocked}
        for r, m in zip(rows, is_m):
            if r["target"] in vper and r["kept"]:
                j = 0 if m else 2
                vper[r["target"]][j] += r["valid"]
                vper[r["target"]][j + 1] += 1
        step3 = paired(vper, blocked)
        step3["note"] = "rates are validity among children that kept the offered ingredient (k = valid, n = kept)"
        # step 4: offers already in a parent
        b17 = [(r, m) for r, m in zip(rows, is_m) if r["target"] in set(blocked)]
        step4 = {"other_offers_in_parent_17": [sum(r["in_parent"] for r, m in b17 if not m), sum(not m for r, m in b17)],
                 "missing_offers_in_parent_17": [sum(r["in_parent"] for r, m in b17 if m), sum(m for r, m in b17)],
                 "other_offers_in_parent_all35": [sum(r["in_parent"] for r, m in zip(rows, is_m) if not m), no],
                 "keep_rate_other_in_parent_17": None, "keep_rate_other_not_in_parent_17": None}
        ip = [r["kept"] for r, m in b17 if not m and r["in_parent"]]
        nip = [r["kept"] for r, m in b17 if not m and not r["in_parent"]]
        step4["keep_rate_other_in_parent_17"] = [sum(ip), len(ip), sum(ip) / len(ip) if ip else None]
        step4["keep_rate_other_not_in_parent_17"] = [sum(nip), len(nip), sum(nip) / len(nip) if nip else None]
        step4["step2_without_parent_offers"] = paired(per_compound(lambda r: not r["in_parent"]), blocked)
        res["arms"][arm] = {"n_children": len(rows), "step1": step1, "step2": step2, "step3": step3, "step4": step4}

    # pooled e+f, paired by compound (exploratory convenience; arms are the registered unit)
    pe = {}
    for t in blocked:
        pe[t] = [0, 0, 0, 0]
    for arm in ("e", "f"):
        for c in res["arms"][arm]["step2"]["per_compound"].items():
            t, v = c
            pe[t] = [pe[t][0] + v["k_miss"], pe[t][1] + v["n_miss"], pe[t][2] + v["k_oth"], pe[t][3] + v["n_oth"]]
    res["pooled_e_f_step2"] = paired(pe, blocked)
    path = write_json("p27c.json", res, OUT_DIR)
    print(f"wrote {path}")
    for arm in ("e", "f"):
        a = res["arms"][arm]
        print(arm, "step2", {k: a["step2"][k] for k in ("n_compounds", "missing", "other", "mean_per_compound_diff",
                                                       "mean_per_compound_diff_ci95", "pooled_diff", "pooled_diff_ci95")})
        print(arm, "step3", {k: a["step3"][k] for k in ("missing", "other", "mean_per_compound_diff",
                                                       "mean_per_compound_diff_ci95")})
        s4 = a["step4"]
        print(arm, "step4", {k: s4[k] for k in s4 if k != "step2_without_parent_offers"})
        w = s4["step2_without_parent_offers"]
        print(arm, "step4/2", {k: w.get(k) for k in ("n_compounds", "missing", "other", "mean_per_compound_diff",
                                                     "mean_per_compound_diff_ci95")})


if __name__ == "__main__":
    main()
