#!/usr/bin/env python
"""
research/phase27_analysis.py -- Phase 27A / 27B analysis (docs/phases/PHASE27_PREREG.md, commit 900e66f).

  --block a  -> results/phase27/p27a.json   P-27A-1..5 + the registered measurements
  --block b  -> results/phase27/p27b.json   P-27B-1 + skipped/clipped counts, filler length check

Definitions are the prereg's: parse_one (22D/23/25 parser), formulas normalized with
SynthesisValidator._normalize_formula (25A); textbook = traditional minus predicted, dropping
formulas made only of C,H,O,N,P,B; textbook share over parsed answers; robot share = exact
predicted set; effect = ON share (128) - OFF share (1,024) per compound; unweighted mean over
compounds; 95% cluster bootstrap over compounds, 10,000 draws, seed 20261227.
Refuses to overwrite its output.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

DATA = Path(os.environ.get("P27_DATA", REPO_ROOT / "data" / "novelty" / "phase27"))  # override for the mock test only
OUT = Path(os.environ.get("P27_OUT", REPO_ROOT / "results" / "phase27"))  # override for the mock test only
PREREG = REPO_ROOT / "docs" / "phases" / "PHASE27_PREREG.md"
PREREG_COMMIT = "900e66f"
SEED, N_BOOT = 20261227, 10_000
N_ON, N_OFF = 128, 1024
DROP_ELEMS = set("C H O N P B".split())
EXCLUDED = ["H2O", "O2", "N2", "CO2"]
HINT_ATOMS = ["LiPO3", "KPO3"]
CLEAR_WINNERS = ["BaLiBO3", "Li3Pr2(BO3)3", "LiGeBO4", "Li3Sc2(PO4)3", "KMgPO4", "K3Bi2(PO4)3", "K2Zr(PO4)2",
                 "K3Al2(PO4)3", "KNiPO4", "K3Fe2(PO4)3", "Na2Al2B2O7", "LiNbWO6", "LiZnBO3"]
MIN_RECOGNIZED = 20
MIN_P3 = 8


def git(*a):
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), *a], text=True).strip()


def provenance():
    blob = git("hash-object", str(PREREG))
    committed = git("rev-parse", f"{PREREG_COMMIT}:docs/phases/PHASE27_PREREG.md")
    if blob != committed:
        raise SystemExit(f"PHASE27_PREREG.md differs from commit {PREREG_COMMIT}: {blob} != {committed}")
    return {"prereg_commit": git("rev-parse", PREREG_COMMIT), "prereg_blob_sha": blob,
            "repo_head_at_run": git("rev-parse", "HEAD"), "seed": SEED, "n_boot": N_BOOT}


def _parse(job):
    from research.phase23_common import parse_one
    from research.phase27_gate import prose_before_json
    t, c = job
    rec, _ = parse_one(c, t)
    return (tuple(rec) if rec else None), prose_before_json(c)


def load(arm):
    rows = [json.loads(l) for l in (DATA / f"{arm}_astral.jsonl").open() if l.strip()]
    with ProcessPoolExecutor(max(4, (os.cpu_count() or 8) - 4)) as ex:
        res = list(ex.map(_parse, [(r["target"], r["completion"]) for r in rows], chunksize=64))
    for r, (rec, prose) in zip(rows, res):
        r["recipe"], r["prose"] = rec, prose
        del r["completion"]
    sc = DATA / f"scores_{arm}.jsonl"
    if sc.exists():
        v = {(s["target"], s["child"]): s["valid"] for s in map(json.loads, sc.open())}
        for r in rows:
            r["valid"] = v.get((r["target"], r["child"]))
    return rows


def boot(vals, seed=SEED):
    v = np.asarray(vals, float)
    if not len(v):
        return {"n_compounds": 0, "mean": None, "ci95": [None, None]}
    idx = np.random.default_rng(seed).integers(0, len(v), size=(N_BOOT, len(v)))
    m = v[idx].mean(1)
    return {"n_compounds": len(v), "mean": float(v.mean()),
            "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]}


def entropy_exp(recipes):
    c = Counter(r for r in recipes if r)
    n = sum(c.values())
    if not n:
        return None
    h = -sum(x / n * math.log(x / n) for x in c.values())
    return math.exp(h)


class Defs:
    def __init__(self):
        from pymatgen.core import Composition
        from core.ranker import build_precursor_frequency
        from research.phase25_common import astral, astral_order, blocked_17, norm
        self.norm = norm
        self.order = astral_order()
        A = astral()
        self.text, self.pred = {}, {}
        astral_atoms = set()
        for t in self.order:
            P = {norm(x) for x in A[t]["predicted"]}
            self.pred[t] = tuple(sorted(P))
            self.text[t] = sorted({norm(x) for x in A[t]["traditional"] if norm(x) not in P
                                   and not {e.symbol for e in Composition(x).elements} <= DROP_ELEMS})
            astral_atoms |= P | {norm(x) for x in A[t]["traditional"]}
            assert self.text[t], t
        b = blocked_17()
        self.hint = [t for t in self.order if b.get(t) in {norm(x) for x in HINT_ATOMS}]
        assert len(self.hint) == 14, self.hint
        self.nonhint = [t for t in self.order if t not in self.hint]
        assert set(CLEAR_WINNERS) <= set(self.order)
        freq = build_precursor_frequency(REPO_ROOT / "data/raw/synthesis_clean.json")
        self.excluded = {norm(x) for x in EXCLUDED}
        self.lit = {k for k, v in freq.items() if v >= 1}
        self.astral_atoms = astral_atoms
        p22d = json.loads((REPO_ROOT / "results/phase22/p22d.json").read_text())["P_22D_1"]["per_target"]
        self.unseen18 = [t for t in self.order if p22d[t]["count"] == 0]
        assert len(self.unseen18) == 18

    def recognized(self, a):
        return a not in self.excluded and (a in self.lit or a in self.astral_atoms)

    def is_text(self, t, rec):
        return bool(rec) and all(x in rec for x in self.text[t])

    def is_robot(self, t, rec):
        return bool(rec) and tuple(sorted(rec)) == self.pred[t]

    def is_recog(self, rec):
        return bool(rec) and all(self.recognized(a) for a in rec)


def share(rs, f, parsed_only=True):
    pool = [r for r in rs if r["recipe"]] if parsed_only else rs
    if not pool:
        return None, 0, 0
    k = sum(1 for r in pool if f(r["recipe"]))
    return k / len(pool), k, len(pool)


def per_arm_measurements(D, rs, t):
    first = sorted(rs, key=lambda r: r["child"])[:128]
    toks = [r["n_tokens"] for r in rs]
    val = [r.get("valid") for r in rs]
    return {"n": len(rs), "parse_rate": sum(1 for r in rs if r["recipe"]) / len(rs),
            "validity": (sum(1 for v in val if v) / len(rs)) if all(v is not None for v in val) else None,
            "clipped_share": sum(1 for r in rs if r["clipped"]) / len(rs),
            "median_output_tokens": statistics.median(toks),
            "prose_before_json_share": sum(1 for r in rs if r["prose"]) / len(rs),
            "distinct_recipes_first128": len({r["recipe"] for r in first if r["recipe"]}),
            "exp_entropy_first128": entropy_exp([r["recipe"] for r in first]),
            "unparsed_first128": sum(1 for r in first if not r["recipe"]),
            "robot_in_first128": any(D.is_robot(t, r["recipe"]) for r in first),
            "robot_count_all": sum(1 for r in rs if D.is_robot(t, r["recipe"])),
            "recognized_share_of_parsed": share(rs, D.is_recog)[0]}


def block_a():
    out_path = OUT / "p27a.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    prov = provenance()
    D = Defs()
    on, off = load("on"), load("off")
    by = {arm: {t: [r for r in rows if r["target"] == t] for t in D.order} for arm, rows in (("on", on), ("off", off))}
    for t in D.order:
        assert len(by["on"][t]) == N_ON and len(by["off"][t]) == N_OFF, (t, len(by["on"][t]), len(by["off"][t]))

    per = {}
    for t in D.order:
        e = {"textbook_ingredients": D.text[t], "predicted": list(D.pred[t])}
        for arm in ("on", "off"):
            rs = by[arm][t]
            ts, tk, tn = share(rs, lambda r, t=t: D.is_text(t, r))
            rb, rk, rn = share(rs, lambda r, t=t: D.is_robot(t, r))
            tsu = sum(1 for r in rs if D.is_text(t, r["recipe"])) / len(rs)
            rec = [r for r in rs if D.is_recog(r["recipe"])]
            trs, trk, trn = share(rec, lambda r, t=t: D.is_text(t, r))
            e[arm] = {"textbook_share": ts, "textbook_k": tk, "parsed_n": tn,
                      "robot_share": rb, "robot_k": rk,
                      "textbook_share_unparsed_as_not": tsu,
                      "recognized_n": trn, "textbook_share_recognized": trs, "textbook_k_recognized": trk,
                      **per_arm_measurements(D, rs, t)}
        e["effect"] = (e["on"]["textbook_share"] - e["off"]["textbook_share"]
                       if e["on"]["textbook_share"] is not None and e["off"]["textbook_share"] is not None else None)
        per[t] = e

    def eff_list(ts, key="effect"):
        keep = [t for t in ts if per[t][key] is not None]
        return keep, [per[t][key] for t in keep], [t for t in ts if per[t][key] is None]

    P = {}
    keep, v, drop = eff_list(D.order)
    b = boot(v)
    P["P_27A_1"] = {"statement": "Across the 35 compounds, the mean effect is at least +0.05 and its CI is above 0.",
                    **b, "dropped": drop, "holds": b["mean"] is not None and b["mean"] >= 0.05 and b["ci95"][0] > 0}
    keep, v, drop = eff_list(D.nonhint)
    b = boot(v)
    P["P_27A_2"] = {"statement": "On the 21 compounds that are not hint compounds, the mean effect is above 0 and its CI is above 0.",
                    **b, "dropped": drop, "compounds": keep,
                    "holds": b["mean"] is not None and b["mean"] > 0 and b["ci95"][0] > 0}
    low = [t for t in D.order if per[t]["off"]["textbook_share"] is not None and per[t]["off"]["textbook_share"] < 0.50]
    keep, v, drop = eff_list(low)
    b = boot(v)
    testable = len(keep) >= MIN_P3
    P["P_27A_3"] = {"statement": "Among compounds whose OFF textbook share is below 0.50, the mean effect is above 0 and its CI is above 0. Untestable if fewer than 8 compounds qualify.",
                    **b, "compounds": keep, "dropped": drop, "testable": testable,
                    "holds": (b["mean"] > 0 and b["ci95"][0] > 0) if testable else None}
    cw = [t for t in CLEAR_WINNERS if per[t]["on"]["robot_share"] is not None and per[t]["off"]["robot_share"] is not None]
    v = [per[t]["off"]["robot_share"] - per[t]["on"]["robot_share"] for t in cw]
    b = boot(v)
    P["P_27A_4"] = {"statement": "On the 13 clear winners, mean robot share is higher OFF than ON, and the CI on the difference is above 0.",
                    "difference": "OFF - ON", **b, "dropped": [t for t in CLEAR_WINNERS if t not in cw],
                    "mean_robot_share_off": float(np.mean([per[t]["off"]["robot_share"] for t in cw])),
                    "mean_robot_share_on": float(np.mean([per[t]["on"]["robot_share"] for t in cw])),
                    "holds": b["mean"] is not None and b["mean"] > 0 and b["ci95"][0] > 0}
    ok5 = [t for t in D.order if per[t]["on"]["recognized_n"] >= MIN_RECOGNIZED and per[t]["off"]["recognized_n"] >= MIN_RECOGNIZED]
    v = [per[t]["on"]["textbook_share_recognized"] - per[t]["off"]["textbook_share_recognized"] for t in ok5]
    b = boot(v)
    P["P_27A_5"] = {"statement": "Repeat P-27A-1 using only answers whose every ingredient is recognized ... The mean effect is at least +0.05 and its CI is above 0. Drop a compound with fewer than 20 such answers in either arm and report which.",
                    **b, "dropped": [t for t in D.order if t not in ok5],
                    "holds": b["mean"] is not None and b["mean"] >= 0.05 and b["ci95"][0] > 0}

    # measurements
    M = {}
    v = [per[t]["on"]["textbook_share_unparsed_as_not"] - per[t]["off"]["textbook_share_unparsed_as_not"] for t in D.order]
    M["P_27A_1_unparsed_as_not_textbook"] = {**boot(v), "bar_as_P1": "mean >= 0.05 and CI above 0"}
    M["recovered_of_35_first128"] = {"on": sum(per[t]["on"]["robot_in_first128"] for t in D.order),
                                     "off_first128": sum(per[t]["off"]["robot_in_first128"] for t in D.order),
                                     "on_only": [t for t in D.order if per[t]["on"]["robot_in_first128"] and not per[t]["off"]["robot_in_first128"]],
                                     "off_only": [t for t in D.order if per[t]["off"]["robot_in_first128"] and not per[t]["on"]["robot_in_first128"]]}
    M["never_written_18_in_off_1024"] = {
        "n": sum(1 for t in D.unseen18 if per[t]["off"]["robot_count_all"] > 0),
        "of": 18, "which": {t: per[t]["off"]["robot_count_all"] for t in D.unseen18 if per[t]["off"]["robot_count_all"] > 0},
        "fresh_on_128": {t: per[t]["on"]["robot_count_all"] for t in D.unseen18 if per[t]["on"]["robot_count_all"] > 0},
        "selection_caveat": "The 18 were chosen because they never appeared in the stored 22D thinking-on samples, so any other sample, including OFF, looks better on them (regression to the mean)."}
    for arm in ("on", "off"):
        rs = on if arm == "on" else off
        M[f"pooled_{arm}"] = {"n": len(rs), "parse_rate": sum(1 for r in rs if r["recipe"]) / len(rs),
                              "validity": (sum(1 for r in rs if r.get("valid")) / len(rs)) if all(r.get("valid") is not None for r in rs) else None,
                              "clipped_share": sum(1 for r in rs if r["clipped"]) / len(rs),
                              "median_output_tokens": statistics.median(r["n_tokens"] for r in rs),
                              "prose_before_json_share": sum(1 for r in rs if r["prose"]) / len(rs),
                              "recognized_share_of_parsed": share(rs, D.is_recog)[0],
                              "mean_distinct_recipes_first128": float(np.mean([per[t][arm]["distinct_recipes_first128"] for t in D.order])),
                              "mean_exp_entropy_first128": float(np.mean([per[t][arm]["exp_entropy_first128"] or 0 for t in D.order]))}
    # fresh ON vs stored 22D
    d22 = json.loads((REPO_ROOT / "results/phase22/_recipes_d1024_astral.json").read_text())["recipes"]
    rows22 = {}
    for t in D.order:
        recs = [tuple(r) if r else None for r in d22[t]]
        parsed = [r for r in recs if r]
        rows22[t] = {"n": len(recs), "parsed": len(parsed),
                     "textbook_share": (sum(1 for r in parsed if D.is_text(t, r)) / len(parsed)) if parsed else None}
    pairs = [t for t in D.order if rows22[t]["textbook_share"] is not None and per[t]["on"]["textbook_share"] is not None]
    v = [per[t]["on"]["textbook_share"] - rows22[t]["textbook_share"] for t in pairs]
    from scipy.stats import spearmanr
    M["fresh_on_vs_stored_22D"] = {"diff_fresh_minus_stored": boot(v),
                                   "spearman": float(spearmanr([per[t]["on"]["textbook_share"] for t in pairs],
                                                               [rows22[t]["textbook_share"] for t in pairs]).statistic),
                                   "per_compound_stored": rows22}
    # [E] effect split by hint / clear-winner
    M["E_effect_hint_14"] = boot([per[t]["effect"] for t in D.hint if per[t]["effect"] is not None])
    held = {k: P[k]["holds"] for k in P}
    go27b = bool(held["P_27A_1"] and held["P_27A_2"] and held["P_27A_3"] and held["P_27A_5"])
    doc = {**prov, "block": "27A", "definitions": {"hint_14": D.hint, "clear_winners_13": CLEAR_WINNERS,
                                                  "unseen_18": D.unseen18, "excluded": sorted(D.excluded),
                                                  "n_literature_formulas": len(D.lit), "min_recognized": MIN_RECOGNIZED},
           "predictions": P, "holds": held, "go_27B_by_rule": go27b,
           "outcome_row": outcome_row(held), "measurements": M, "per_compound": per}
    OUT.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps({"holds": held, "go_27B_by_rule": go27b, "outcome_row": doc["outcome_row"],
                      **{k: {kk: P[k].get(kk) for kk in ("mean", "ci95", "n_compounds", "dropped")} for k in P}},
                     indent=1, default=str))


def outcome_row(h):
    if not h["P_27A_1"]:
        return "1 fails: drop the question; use the fallback"
    if not h["P_27A_5"]:
        return "1 holds, 5 fails: thinking-off answers are just sloppier; not a headline"
    if not h["P_27A_2"]:
        return "1 holds, 2 fails: limited to the phosphates; not a headline"
    if h["P_27A_3"] is False:
        return "1 holds, 3 fails: thinking sharpens; say that and no more"
    if h["P_27A_3"] is None:
        return "1, 2, 5 hold; 3 untestable"
    if h["P_27A_4"]:
        return "1, 2, 3, 4 and 5 hold: 'thinking hides the better answer' becomes the headline"
    return "1, 2, 3 and 5 hold: thinking pulls toward the textbook; go to 27B"


def block_b():
    out_path = OUT / "p27b.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    prov = provenance()
    D = Defs()
    on, fil = load("on"), load("filler")
    skipped = json.loads((DATA / "filler_skipped.json").read_text())
    per, diffs = {}, []
    for t in D.order:
        f_t = {r["child"]: r for r in fil if r["target"] == t}
        on_t = [r for r in on if r["target"] == t and r["child"] in f_t]
        fl = list(f_t.values())
        so, ko, no = share(on_t, lambda r, t=t: D.is_text(t, r))
        sf, kf, nf = share(fl, lambda r, t=t: D.is_text(t, r))
        rb_f = share(fl, lambda r, t=t: D.is_robot(t, r))[0]
        rb_o = share(on_t, lambda r, t=t: D.is_robot(t, r))[0]
        per[t] = {"pairs_kept": len(fl), "skipped_on_cut_off_while_thinking": len(skipped.get(t, [])),
                  "on_textbook_share": so, "on_parsed": no, "filler_textbook_share": sf, "filler_parsed": nf,
                  "on_robot_share": rb_o, "filler_robot_share": rb_f,
                  "filler_parse_rate": sum(1 for r in fl if r["recipe"]) / len(fl) if fl else None,
                  "filler_clipped": sum(1 for r in fl if r["clipped"]),
                  "filler_validity": (sum(1 for r in fl if r.get("valid")) / len(fl)) if fl and all(r.get("valid") is not None for r in fl) else None,
                  "filler_len_minus_L_max_abs": max((abs(r["filler_tokens"] - r["L_on_think"]) for r in fl), default=None),
                  "median_filler_tokens": statistics.median(r["filler_tokens"] for r in fl) if fl else None}
        if so is not None and sf is not None:
            diffs.append((t, so - sf))
    b = boot([d for _, d in diffs])
    P = {"P_27B_1": {"statement": "Mean textbook share is higher ON than FILLER, and the CI on the difference is above 0.",
                     "difference": "ON - FILLER", **b, "dropped": [t for t in D.order if t not in dict(diffs)],
                     "holds": b["mean"] is not None and b["mean"] > 0 and b["ci95"][0] > 0}}
    p27a = json.loads((OUT / "p27a.json").read_text())
    M = {"filler_minus_off_textbook_E": boot([per[t]["filler_textbook_share"] - p27a["per_compound"][t]["off"]["textbook_share"]
                                             for t in D.order if per[t]["filler_textbook_share"] is not None]),
         "total_skipped": sum(per[t]["skipped_on_cut_off_while_thinking"] for t in D.order),
         "total_filler_clipped": sum(per[t]["filler_clipped"] for t in D.order),
         "pooled_filler_parse_rate": sum(1 for r in fil if r["recipe"]) / len(fil),
         "pooled_filler_validity": (sum(1 for r in fil if r.get("valid")) / len(fil)) if all(r.get("valid") is not None for r in fil) else None}
    doc = {**prov, "block": "27B", "predictions": P, "measurements": M, "per_compound": per}
    out_path.write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps({"P_27B_1": P["P_27B_1"], **{k: v for k, v in M.items()}}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=["a", "b"])
    a = ap.parse_args()
    block_a() if a.block == "a" else block_b()


if __name__ == "__main__":
    main()
