#!/usr/bin/env python
"""
research/phase25_pools.py -- Phase 25 step 25C-0 (CPU): pool sizes of arms
(e) own vocabulary and (f) periodic neighbors, coverage of the missing atom,
P-25C-1 and Gate C0 (docs/phases/PHASE25_PREREG.md).

Writes results/phase25/p25c0.json and data/novelty/phase25/pools.json (the
exact pools the 25C sampler will draw from, all 35 ASTRAL targets).
Exit 2 if Gate C0 fails for either arm (coverage < 6/17).

Usage (tmux): PYTHONPATH=. PYTHONHASHSEED=0 uv run python research/phase25_pools.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.phase25_common import (DATA_DIR, astral_order, blocked_17, norm, notify, periodic_analogs,  # noqa: E402
                                     pool_e, pool_f, pool_for, provenance, unseen_18, write_json)


def main():
    prov = provenance()
    targets = astral_order()
    blocked = blocked_17()
    pools = {"c": {}, "e": {}, "f": {}}
    for t in targets:
        pools["c"][t] = pool_for(t, "c")
        pools["e"][t] = pool_e(t)
        pools["f"][t] = pool_f(t)
    analogs = periodic_analogs()
    per_target = {}
    for t, atom in blocked.items():
        row = {"missing_atom": atom}
        for arm in ("c", "e", "f"):
            row[f"size_{arm}"] = len(pools[arm][t])
            row[f"has_{arm}"] = atom in set(pools[arm][t])
        row["f_sources_of_missing_atom"] = sorted(analogs.get(atom, [])) if row["has_f"] else []
        per_target[t] = row
    li3pr = "Li3Pr2(BO3)3"
    li3pr_set = unseen_18()[li3pr]["astral_set"]
    li3pr_row = {"astral_set": li3pr_set,
                 **{f"size_{a}": len(pools[a][li3pr]) for a in ("c", "e", "f")},
                 **{f"has_{a}": {x: norm(x) in set(pools[a][li3pr]) for x in li3pr_set} for a in ("c", "e", "f")}}
    summ = {}
    for arm in ("e", "f"):
        sizes = [per_target[t][f"size_{arm}"] for t in blocked]
        cov = sum(per_target[t][f"has_{arm}"] for t in blocked)
        summ[arm] = {"median_size_17": statistics.median(sizes), "min": min(sizes), "max": max(sizes),
                     "median_size_35": statistics.median(len(pools[arm][t]) for t in targets),
                     "coverage_17": cov, "smaller_than_108": statistics.median(sizes) < 108,
                     "coverage_ge_12": cov >= 12, "gate_c0_pass": cov >= 6}
    summ["c"] = {"median_size_17": statistics.median(per_target[t]["size_c"] for t in blocked),
                 "median_size_35": statistics.median(len(pools["c"][t]) for t in targets),
                 "coverage_17": sum(per_target[t]["has_c"] for t in blocked)}
    p1 = all(summ[a]["smaller_than_108"] and summ[a]["coverage_ge_12"] for a in ("e", "f"))
    out = {**prov, "block": "25C-0",
           "P_25C_1": {"statement": "Median pool size over the 17 blocked targets < 108 for (e) and for (f), and each "
                                    "pool contains the missing atom for >= 12 of 17 targets.",
                       "n": 17, "holds": p1},
           "gate_c0": {a: summ[a]["gate_c0_pass"] for a in ("e", "f")},
           "summary": summ, "per_target": per_target, "li3pr2_bo3_3": li3pr_row,
           "n_periodic_analogs_in_mp": len(analogs),
           "definitions": "e: pool_c(t) & atoms Base writes (d1024 parsed) for any other ASTRAL target; "
                          "f: pool_c(t) & one-element same-group +-1-period analogs of any atom Base writes in d1024, "
                          "normalized, in the MP formula set (prereg 25C)."}
    path = write_json("p25c0.json", out)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pp = DATA_DIR / "pools.json"
    if pp.exists():
        raise SystemExit(f"refusing to overwrite {pp}")
    pp.write_text(json.dumps({**prov, "pools": pools}, indent=0))
    print(json.dumps({"summary": summ, "P_25C_1": p1}, indent=1))
    for t, r in per_target.items():
        print(f"{t:16s} {r['missing_atom']:8s} c={r['size_c']:4d}/{int(r['has_c'])} "
              f"e={r['size_e']:4d}/{int(r['has_e'])} f={r['size_f']:4d}/{int(r['has_f'])} {r['f_sources_of_missing_atom']}")
    print("Li3Pr2(BO3)3", json.dumps(li3pr_row))
    print("wrote", path, pp)
    ok = all(summ[a]["gate_c0_pass"] for a in ("e", "f"))
    notify(f"MIRA phase25 25C-0: e cov {summ['e']['coverage_17']}/17 med {summ['e']['median_size_17']}, "
           f"f cov {summ['f']['coverage_17']}/17 med {summ['f']['median_size_17']}; P-25C-1 "
           f"{'HOLDS' if p1 else 'FAILS'}; Gate C0 {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
