#!/usr/bin/env python
"""
research/phase22_e_v3_none_coerced.py -- [E] (decided after the Phase 22
prereg commit). On ASTRAL every record has rk_temperature_economy = None (the
channel is ungradeable there, finding 19), and 120/129 V3 programs from the
ASTRAL search raise on every pair (`f.get(k, 0.0) * w` with a None value), so
the registered V3 secondary number (0.5, CI [0.5, 0.5]) is a crash artifact.
This re-scores the SAME 129 programs with None -> 0.0 in the feature dict,
re-selects by training agreement (same rule: ties -> earliest round, lowest
index) and tests on the ARROWS3 tie stratum. No new generation; the search's
own feedback loop was blind (every shown program read 0.5), so this is a
weaker V3 than the spec's, not a repair of it.
Output: results/phase22/e_v3_astral_none_coerced.json (new file).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / "research"))
from research.phase22_common import DATA_DIR, provenance, write_json  # noqa: E402
import research.phase22_verifier as V  # noqa: E402

def coerce(f): return {k: (0.0 if v is None else v) for k, v in f.items()}

def agr(fn, pairs, key=None):
    vals = []
    for p in pairs:
        try:
            sa, sb = fn(coerce(p["a"]["features"])), fn(coerce(p["b"]["features"]))
            sa = None if sa is None else float(sa); sb = None if sb is None else float(sb)
            exc = False
        except Exception:
            sa = sb = None; exc = True
        a = V.agreement_from_scores(sa, sb, p["label"])
        if key: p[key] = a
        vals.append((a, exc))
    return sum(a for a, _ in vals) / len(vals), sum(e for _, e in vals) / len(vals)

def main():
    prov = provenance()
    recs = json.loads(V.FEAT_CACHE.read_text())
    train = V.make_pairs(recs, "astral")
    test = [p for p in V.make_pairs(recs, "arrows3") if p["tie_stratum"]]
    progs = [json.loads(l) for l in (DATA_DIR / "v3_programs_astral.jsonl").open()]
    scored = []
    for p in progs:
        if not p["source"]: continue
        try: fn = V.compile_program(p["source"])
        except Exception: continue
        a, e = agr(fn, train)
        scored.append({"round": p["round"], "idx": p["idx"], "train_agreement": a, "train_exception_rate": e})
    scored.sort(key=lambda s: (-s["train_agreement"], s["round"], s["idx"]))
    best = scored[0]
    src = next(p["source"] for p in progs if p["round"] == best["round"] and p["idx"] == best["idx"])
    fn = V.compile_program(src)
    m, e = agr(fn, test, "agr_v3e")
    for p in test:
        p["agr_rk"] = V.agreement_from_scores(p["a"]["ranker_reward"], p["b"]["ranker_reward"], p["label"])
    rk = sum(p["agr_rk"] for p in test) / len(test)
    out = {**prov, "label": "[E]", "block": "22B",
           "n_programs_rescored": len(scored), "n_train_pairs": len(train), "n_test_pairs": len(test),
           "train_agreement_distribution": {"max": best["train_agreement"],
                                            "n_above_0.5": sum(s["train_agreement"] > 0.5 for s in scored),
                                            "median": scored[len(scored) // 2]["train_agreement"]},
           "selected": {**best, "source": src},
           "test_arrows3_tie": {"agreement": m, "ci95": V.ci_agreement(test, "agr_v3e"), "exception_rate": e,
                                "minus_ranker": {"point": m - rk, "ci95": V.ci_diff(test, "agr_v3e", "agr_rk")},
                                "ranker_agreement": rk}}
    write_json("e_v3_astral_none_coerced.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "selected"}, indent=1, default=str))

if __name__ == "__main__":
    main()
