#!/usr/bin/env python
"""
research/priority/stage2.py -- Phase 25P Stage 2 scoring (internal decision support; user decision
2026-12-16: no prereg/gate ceremony; α < 0.667 is reported, not a stop).

Definitions follow docs/phases/PHASE25P_PREREG.md §3-4 except where the user changed them:
  * crowding = crowding v2 (results/priority/onpoint_crowding.json, on-point-weighted);
    C12 and C13 missing -> their Blue ocean comes from rater scores only (S'_B = S_B);
    percentile over the 16 candidates with crowding (ascending, average ranks, 100 (r-1)/(n-1)).
    The prereg's raw-count crowding is rerun as a sensitivity (b1 only).
  * raters = Gowtham + whichever model raters have logs (rater_calls_{gemini,glm,nemotron,qwen32b}.jsonl).
  * every result is also computed with Gowtham's ratings left out (user request 2026-12-21).
  * unlock value needs research/priority/mira_question_map.html; absent -> not computed, ties reported.

Freeze: first run writes results/priority/inputs_frozen.json (UTC timestamp + SHA-256 of every input)
BEFORE any score is computed; later runs refuse if any input hash differs (any change must then be
reported both ways, under --post-freeze-tag, which writes suffixed outputs and leaves the originals).

Outputs: results/priority/stage2.json, REPORT.md, b1.png (suffixed with the tag when post-freeze).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = ROOT / "results" / "priority"
KEYS = ["I1", "I2", "I3", "B1", "B2", "B3", "N1", "N2", "N3", "A1", "A2", "A3"]
CRIT = {"I": KEYS[0:3], "B": KEYS[3:6], "N": KEYS[6:9], "A": KEYS[9:12]}
CNAME = {"I": "Importance", "B": "Blue ocean", "N": "Innovation", "A": "Attack"}
SHEETS = [f"X{i:02d}" for i in range(1, 19)]
MODEL_RATERS = ["gemini", "glm", "nemotron", "qwen32b"]
N_DRAWS, SEED, SEED_CF, VETO, LAM = 10000, 20251216, 20251217, 40.0, 0.5


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def input_files() -> list[Path]:
    fs = [HERE / "ratings" / "gowtham.csv", HERE / "id_map.json", HERE / "candidates.yaml",
          RES / "onpoint_crowding.json", RES / "openalex_counts.json", HERE / "rater_prompt.md"]
    fs += sorted((HERE / "sheets").glob("X*.md"))
    fs += [RES / f"rater_calls_{r}.jsonl" for r in MODEL_RATERS if (RES / f"rater_calls_{r}.jsonl").exists()]
    qm = HERE / "mira_question_map.html"
    return fs + ([qm] if qm.exists() else [])


def freeze(tag: str | None) -> dict:
    cur = {str(p.relative_to(ROOT)): sha(p) for p in input_files()}
    fz = RES / "inputs_frozen.json"
    if not fz.exists():
        doc = {"frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sha256": cur,
               "note": "written before any Stage 2 score was computed or viewed"}
        fz.write_text(json.dumps(doc, indent=1))
        return {**doc, "changed": {}}
    doc = json.loads(fz.read_text())
    changed = {k: (doc["sha256"].get(k), v) for k, v in cur.items() if doc["sha256"].get(k) != v}
    changed.update({k: (v, None) for k, v in doc["sha256"].items() if k not in cur})
    if changed and not tag:
        raise SystemExit(f"inputs changed since the freeze ({doc['frozen_utc']}): {sorted(changed)}; "
                         "rerun with --post-freeze-tag NAME to report both ways")
    return {**doc, "changed": changed}


# ------------------------------------------------------------------ ratings
def to_val(x):
    if x is None:
        return np.nan
    s = str(x).strip()
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return v if v in (0.0, 0.5, 1.0) else np.nan


def load_ratings() -> tuple[dict, dict]:
    """-> {rater: array[18 sheets, 12 keys]} (NaN = blank), and per-rater call stats"""
    R, stats = {}, {}
    g = np.full((18, 12), np.nan)
    invalid = []
    with open(HERE / "ratings" / "gowtham.csv") as f:
        for row in csv.DictReader(f):
            i = SHEETS.index(row["id"])
            for j, k in enumerate(KEYS):
                raw = (row.get(k) or "").strip()
                g[i, j] = to_val(raw)
                if raw and np.isnan(g[i, j]):
                    invalid.append((row["id"], k, raw))
    R["gowtham"] = g
    stats["gowtham"] = {"n_answered": int((~np.isnan(g)).sum()), "n_cells": 216, "invalid_cells": invalid}
    for r in MODEL_RATERS:
        p = RES / f"rater_calls_{r}.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(l) for l in p.open()]
        fin = {(x["sheet"], x["repeat"]): x for x in recs if x.get("final")}
        a = np.full((18, 12, 3), np.nan)
        for (s, rep), x in fin.items():
            if x.get("answers"):
                for j, k in enumerate(KEYS):
                    v = x["answers"][k]
                    a[SHEETS.index(s), j, rep] = np.nan if v is None else float(v)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(a, axis=2) if np.any(~np.isnan(a)) else np.full((18, 12), np.nan)
        R[r] = m
        stats[r] = {"model_returned": sorted({x.get("model_returned") for x in recs if x.get("model_returned")}),
                    "n_final_repeats": len(fin), "n_failed_repeats": sum(1 for x in fin.values() if not x.get("answers")),
                    "n_attempts": len(recs), "n_null_answers": int(np.isnan(a).sum() - 12 * sum(1 for x in fin.values() if not x.get("answers"))),
                    "est_cost_usd": round(sum(x.get("est_cost_usd") or 0 for x in recs), 4),
                    "n_answered_cells": int((~np.isnan(m)).sum())}
    return R, stats


# ------------------------------------------------------------------ scores
def crit_scores(arrs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """S[i, c] = 100 * mean over all non-blank (rater, sub-question) values; empty -> 50, flagged."""
    stack = np.stack(arrs)  # raters x 18 x 12
    S, empty = np.zeros((18, 4)), np.zeros((18, 4), bool)
    for ci, c in enumerate(CRIT):
        idx = [KEYS.index(k) for k in CRIT[c]]
        v = stack[:, :, idx].reshape(len(arrs), 18, -1).transpose(1, 0, 2).reshape(18, -1)
        n = (~np.isnan(v)).sum(1)
        with np.errstate(invalid="ignore"):
            S[:, ci] = np.where(n > 0, 100 * np.nanmean(np.where(n[:, None] > 0, v, 0), axis=1), 50.0)
        empty[:, ci] = n == 0
    return S, empty


def crowd_percentile(crowd: dict) -> dict:
    ks = [k for k, v in crowd.items() if v is not None]
    vals = np.array([crowd[k] for k in ks], float)
    order = vals.argsort()
    ranks = np.empty(len(vals))
    ranks[order] = np.arange(1, len(vals) + 1)
    for v in np.unique(vals):  # average ranks for ties
        ranks[vals == v] = ranks[vals == v].mean()
    return {k: 100 * (r - 1) / (len(ks) - 1) for k, r in zip(ks, ranks)}


def blend(S: np.ndarray, pct: list) -> np.ndarray:
    Sp = S.copy()
    for i, p in enumerate(pct):
        if p is not None:
            Sp[i, 1] = (1 - LAM) * S[i, 1] + LAM * (100 - p)
    return Sp


def rank_order(score: np.ndarray, veto: np.ndarray, rng) -> np.ndarray:
    key = np.lexsort((rng.random(len(score)), -score, veto.astype(int)))
    return key  # positions: key[0] = first place


def aea(arrs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stack = np.stack(arrs)
    rd = np.where(np.isnan(stack), np.nan, np.where(stack < 0.25, 0, np.where(stack <= 0.75, 0.5, 1.0)))
    A, E = np.full(18, np.nan), np.full(18, np.nan)
    for i in range(18):
        m, e = [], []
        for j in range(12):
            v = rd[:, i, j]
            v = v[~np.isnan(v)]
            if not len(v):
                continue
            cnt = np.array([(v == x).sum() for x in (0, 0.5, 1)], float)
            m.append(cnt.max() / len(v))
            p = cnt[cnt > 0] / len(v)
            e.append(math.exp(-(-(p * np.log(p)).sum())))
        A[i], E[i] = np.mean(m), np.mean(e)
    return A, E


def kripp(arrs: list[np.ndarray]) -> dict:
    import krippendorff
    out = {}
    for c in CRIT:
        idx = [KEYS.index(k) for k in CRIT[c]]
        M = np.stack([a[:, idx].reshape(-1) for a in arrs])  # raters x 54 units
        try:
            out[c] = float(krippendorff.alpha(reliability_data=M, level_of_measurement="ordinal"))
        except Exception as e:  # noqa: BLE001
            out[c] = None
            out[c + "_error"] = str(e)
    return out


def icc(arrs: list[np.ndarray], names: list[str]) -> dict:
    import pandas as pd
    import pingouin as pg
    rows = []
    for a, n in zip(arrs, names):
        for i in range(18):
            for c in CRIT:
                idx = [KEYS.index(k) for k in CRIT[c]]
                v = a[i, idx]
                if np.any(~np.isnan(v)):
                    rows.append({"target": f"{SHEETS[i]}|{c}", "rater": n, "score": 100 * np.nanmean(v)})
    df = pd.DataFrame(rows)
    try:
        t = pg.intraclass_corr(data=df, targets="target", raters="rater", ratings="score", nan_policy="omit")
        t = t.set_index("Type")
        r = t.loc["ICC2"] if "ICC2" in t.index else t.loc["ICC(A,1)"]  # pingouin 0.7 labels ICC(2,1) as ICC(A,1)
        full = df.groupby("target")["rater"].nunique()
        return {"ICC2_1": float(r["ICC"]), "ci95": [float(x) for x in r["CI95%" if "CI95%" in r.index else "CI95"]],
                "n_targets_complete": int((full == len(names)).sum())}
    except Exception as e:  # noqa: BLE001
        return {"ICC2_1": None, "error": str(e)}


def smaa(arrs: list[np.ndarray], pct: list, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    nr = len(arrs)
    S_full, _ = crit_scores(arrs)
    stack = np.stack(arrs)
    B = np.zeros((18, 18))
    W = np.zeros((N_DRAWS, 4))
    first = np.zeros(N_DRAWS, int)
    for d in range(N_DRAWS):
        w = rng.dirichlet(np.ones(4))
        pick = rng.integers(0, nr, nr)
        S, empty = crit_scores(list(stack[pick]))
        S[empty] = S_full[empty]
        Sp = blend(S, pct)
        score = Sp @ w
        order = rank_order(score, Sp[:, 3] < VETO, rng)
        B[order, np.arange(18)] += 1
        W[d], first[d] = w, order[0]
    B /= N_DRAWS
    alpha = (18 - np.arange(1, 19)) / 17
    ah = B @ alpha
    central = {}
    rng2 = np.random.default_rng(SEED_CF)
    for i in range(18):
        if B[i, 0] > 0:
            wc = W[first == i].mean(0)
            wins = 0
            for _ in range(N_DRAWS):
                pick = rng2.integers(0, nr, nr)
                S, empty = crit_scores(list(stack[pick]))
                S[empty] = S_full[empty]
                Sp = blend(S, pct)
                order = rank_order(Sp @ wc, Sp[:, 3] < VETO, rng2)
                wins += order[0] == i
            central[SHEETS[i]] = {"w": dict(zip(CRIT, map(float, wc))), "confidence_factor": wins / N_DRAWS}
    exp_rank = B @ np.arange(1, 19)
    return {"b": B, "b1": B[:, 0], "b1_mcse": np.sqrt(B[:, 0] * (1 - B[:, 0]) / N_DRAWS), "a_h": ah,
            "expected_rank": exp_rank, "central": central}


def sensitivity(Sp: np.ndarray) -> dict:
    def leader(M):
        sc = M.mean(1)
        veto = M[:, 3] < VETO
        return int(np.lexsort((-sc, veto.astype(int)))[0])
    L = leader(Sp)
    best = {"delta": None}
    cells = []
    grid = np.round(np.arange(0.05, 100.0001, 0.05), 2)
    for i in range(18):
        for ci, c in enumerate(CRIT):
            found = None
            for dlt in grid:
                for sgn in (-1, 1):
                    v = Sp[i, ci] + sgn * dlt
                    if v < 0 or v > 100:
                        continue
                    M = Sp.copy()
                    M[i, ci] = v
                    nl = leader(M)
                    if nl != L:
                        found = (float(sgn * dlt), SHEETS[nl])
                        break
                if found:
                    break
            cells.append({"sheet": SHEETS[i], "criterion": c, "min_delta": found[0] if found else None,
                          "new_leader": found[1] if found else None})
    fl = [x for x in cells if x["min_delta"] is not None]
    m = min(fl, key=lambda x: abs(x["min_delta"])) if fl else None
    return {"leader_equal_weights": SHEETS[L], "headline": m, "cells": cells}


# ------------------------------------------------------------------ run
def analyse(R: dict, names: list[str], pct_by_key: dict, idk: dict, label: str) -> dict:
    arrs = [R[n] for n in names]
    S, empty = crit_scores(arrs)
    pct = [pct_by_key.get(idk[s]) for s in SHEETS]
    Sp = blend(S, pct)
    A, E = aea(arrs)
    sm = smaa(arrs, pct)
    return {"label": label, "raters": names, "S": S, "S_empty": empty, "S_blend": Sp,
            "RPS": S.mean(1), "RPS_blend": Sp.mean(1), "AEA": A, "AEA_e": E,
            "alpha": kripp(arrs), "icc": icc(arrs, names), "smaa": sm, "sensitivity": sensitivity(Sp)}


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-freeze-tag", default=None)
    a = ap.parse_args()
    fz = freeze(a.post_freeze_tag)  # before anything is computed
    suf = f"_{a.post_freeze_tag}" if a.post_freeze_tag else ""
    for n in (f"stage2{suf}.json", f"REPORT{suf}.md", f"b1{suf}.png"):
        if (RES / n).exists():
            raise SystemExit(f"refusing to overwrite {RES / n}")
    idm = json.loads((HERE / "id_map.json").read_text())
    idk = idm["id_to_key"]
    R, stats = load_ratings()
    models = [r for r in MODEL_RATERS if r in R]
    cr = json.loads((RES / "onpoint_crowding.json").read_text())["per_candidate"]
    v2 = {k: v["crowding_v2"] for k, v in cr.items()}
    v1 = {k: v["crowding_v1_raw"] for k, v in cr.items()}
    pct_v2, pct_v1 = crowd_percentile(v2), crowd_percentile(v1)
    main_ = analyse(R, ["gowtham"] + models, pct_v2, idk, "all raters (primary)")
    nog = analyse(R, models, pct_v2, idk, "model raters only (Gowtham left out)")
    arrs = [R[n] for n in ["gowtham"] + models]
    sens_v1 = smaa(arrs, [pct_v1.get(idk[s]) for s in SHEETS])
    doc = {"frozen": fz, "rater_stats": stats, "crowding": {"v2": v2, "pct_v2": pct_v2, "v1_raw": v1, "pct_v1": pct_v1},
           "primary": main_, "without_gowtham": nog,
           "sensitivity_crowding_v1_raw": {"b1": sens_v1["b1"], "a_h": sens_v1["a_h"]},
           "id_to_key": idk, "unlock_value": None if not (HERE / "mira_question_map.html").exists() else "TODO"}
    (RES / f"stage2{suf}.json").write_text(json.dumps(jsonable(doc), indent=1))
    write_report(doc, suf)
    print(f"wrote stage2{suf}.json, REPORT{suf}.md, b1{suf}.png")


def write_report(doc: dict, suf: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idk = doc["id_to_key"]
    P, Q = doc["primary"], doc["without_gowtham"]
    sm, sq = P["smaa"], Q["smaa"]
    lab = [f"{s} ({idk[s]})" for s in SHEETS]
    # b1 chart: horizontal bars sorted by b1, MC error bars (2 SE)
    o = np.argsort(sm["b1"])
    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=150)
    ax.barh(np.arange(18), sm["b1"][o], xerr=2 * sm["b1_mcse"][o], color="#2a78d6", height=0.6,
            error_kw={"ecolor": "#52514e", "elinewidth": 1, "capsize": 2})
    ax.set_yticks(np.arange(18), [lab[i] for i in o], fontsize=8, color="#0b0b0b")
    ax.set_xlabel("first-rank acceptability b¹ (error bars: ±2 Monte Carlo SE)", fontsize=8, color="#52514e")
    ax.set_title("SMAA-2, all raters, 10,000 weight draws", fontsize=10, color="#0b0b0b", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e4e0", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / f"b1{suf}.png", facecolor="#fcfcfb")
    plt.close(fig)

    def table(an, sm_):
        rows = sorted(range(18), key=lambda i: -sm_["b1"][i])
        L = ["| rank by b¹ | id | key | b¹ (±SE) | a^h | E[rank] | S_I | S_B | S′_B | S_N | S_A | veto | AEA | AEA-e |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, i in enumerate(rows, 1):
            S, Sp = an["S"][i], an["S_blend"][i]
            fl = ["*" if an["S_empty"][i][c] else "" for c in range(4)]
            L.append(f"| {n} | {SHEETS[i]} | {idk[SHEETS[i]]} | {sm_['b1'][i]:.3f} (±{sm_['b1_mcse'][i]:.3f}) | "
                     f"{sm_['a_h'][i]:.3f} | {sm_['expected_rank'][i]:.1f} | {S[0]:.0f}{fl[0]} | {S[1]:.0f}{fl[1]} | "
                     f"{Sp[1]:.0f} | {S[2]:.0f}{fl[2]} | {S[3]:.0f}{fl[3]} | {'yes' if Sp[3] < VETO else ''} | "
                     f"{an['AEA'][i]:.2f} | {an['AEA_e'][i]:.2f} |")
        return L

    def decision(an, sm_):
        ok = [i for i in range(18) if an["AEA"][i] >= 0.6]
        if not ok:
            return "No candidate has AEA ≥ 0.6, so the decision rule picks none."
        best = max(ok, key=lambda i: sm_["b1"][i])
        ties = [i for i in ok if i != best and abs(sm_["b1"][i] - sm_["b1"][best]) <= 0.01]
        s = f"Highest b¹ among the {len(ok)} candidates with AEA ≥ 0.6: **{SHEETS[best]} ({idk[SHEETS[best]]})**, b¹ = {sm_['b1'][best]:.3f}."
        if ties:
            s += (" Tied within ±1 point: " + ", ".join(f"{SHEETS[i]} ({idk[SHEETS[i]]}) {sm_['b1'][i]:.3f}" for i in ties)
                  + ". Unlock value is unavailable (`mira_question_map.html` not supplied), so the tie stands.")
        return s

    key_i = {v: SHEETS.index(k) for k, v in idk.items()}
    b1 = sm["b1"]
    top = np.flatnonzero(b1 == b1.max())
    m1 = key_i["M1"]
    ah_order = list(np.argsort(-sm["a_h"]))
    c1pos = ah_order.index(key_i["C1"]) + 1
    al = P["alpha"]
    lowest_N = al.get("N") is not None and all(al.get(c) is not None and al["N"] < al[c] for c in "IBA")
    p3 = (al.get("A") or -9) >= 0.667 and (al.get("I") or -9) >= 0.667 and lowest_N
    fz = doc["frozen"]
    L = ["# Phase 25P Stage 2: question ranking (internal decision support)", "",
         f"inputs frozen {fz['frozen_utc']}, before the ranking was viewed.", ""]
    if fz.get("changed"):
        L += [f"**Post-freeze run.** Inputs changed since the freeze: {sorted(fz['changed'])}. "
              "The frozen-input results are in `REPORT.md`; this file is the changed version.", ""]
    L += ["Not a MIRA finding (user decision 2026-12-16): no prereg or gate ceremony. Definitions follow "
          "`docs/phases/PHASE25P_PREREG.md` §3–4 except: crowding is the on-point-weighted v2 "
          "(`onpoint_crowding.json`), C12 and C13 have no crowding (Blue ocean from rater scores only), "
          "α < 0.667 is reported and the analysis continues, and the raters are the ones listed below.", "",
          "## Raters", "", "| rater | model string | final repeats | failed repeats | answered cells (of 216) | est. cost |",
          "|---|---|---|---|---|---|"]
    for r, s in doc["rater_stats"].items():
        if r == "gowtham":
            L.append(f"| Gowtham (human, one pass) | — | — | — | {s['n_answered']} | — |")
        else:
            L.append(f"| {r} | {', '.join(s['model_returned'])} | {s['n_final_repeats']} | {s['n_failed_repeats']} | "
                     f"{s['n_answered_cells']} | {'$%.2f' % s['est_cost_usd'] if s['est_cost_usd'] else '—'} |")
    gi = doc["rater_stats"]["gowtham"]
    L += ["", f"Gowtham's blanks are excluded (his Blue ocean column is mostly blank by choice; X16 is blank "
          f"except one cell). Invalid cells: {gi['invalid_cells'] or 'none'}. Model raters' per-cell value = mean of "
          "their non-null repeats. Gowtham is not blind to which questions are MIRA's own.", "",
          "## Ranking, all raters (primary)", "", decision(P, sm), "", *table(P, sm), "",
          "S = 100 × mean answer (blanks excluded); * = no answers, set to 50. S′_B = 0.5·S_B + 0.5·(100 − crowding "
          "percentile); C12, C13: S′_B = S_B. Veto: S′_A < 40. a^h = holistic acceptability. E[rank] = expected rank.", "",
          f"![b¹](b1{suf}.png)", "",
          "## Ranking with Gowtham's ratings left out", "", decision(Q, sq), "", *table(Q, sq), "",
          "### How much Gowtham's answers move it", "",
          "| id | key | b¹ all | b¹ without | Δb¹ | a^h all | a^h without | rank by a^h all | rank by a^h without |",
          "|---|---|---|---|---|---|---|---|---|"]
    ra = {i: n for n, i in enumerate(np.argsort(-sm["a_h"]), 1)}
    rq = {i: n for n, i in enumerate(np.argsort(-sq["a_h"]), 1)}
    for i in sorted(range(18), key=lambda i: -sm["b1"][i]):
        L.append(f"| {SHEETS[i]} | {idk[SHEETS[i]]} | {sm['b1'][i]:.3f} | {sq['b1'][i]:.3f} | {sm['b1'][i] - sq['b1'][i]:+.3f} | "
                 f"{sm['a_h'][i]:.3f} | {sq['a_h'][i]:.3f} | {ra[i]} | {rq[i]} |")
    from scipy.stats import spearmanr
    rho = spearmanr(sm["a_h"], sq["a_h"]).correlation
    L += ["", f"Spearman ρ between the two a^h orderings: {rho:.3f}.", "",
          "## Agreement", "", "| criterion | α ordinal, all raters | α, model raters only | ≥ 0.667? |", "|---|---|---|---|"]
    for c in CRIT:
        a1, a2 = P["alpha"].get(c), Q["alpha"].get(c)
        L.append(f"| {CNAME[c]} | {a1 if a1 is None else round(a1, 3)} | {a2 if a2 is None else round(a2, 3)} | "
                 f"{'yes' if a1 is not None and a1 >= 0.667 else '**no** (reported; analysis continued)'} |")
    ic, iq = P["icc"], Q["icc"]
    L += ["", f"ICC(2,1) on S_ic, all raters: {ic.get('ICC2_1') if ic.get('ICC2_1') is None else round(ic['ICC2_1'], 3)} "
          f"(95% CI {ic.get('ci95')}, {ic.get('n_targets_complete')} of 72 cells with every rater); "
          f"model raters only: {iq.get('ICC2_1') if iq.get('ICC2_1') is None else round(iq['ICC2_1'], 3)}.", "",
          "## Central weights and confidence factors (all raters)", "", "| id | key | w_I | w_B | w_N | w_A | confidence factor |",
          "|---|---|---|---|---|---|---|"]
    for s, v in sorted(sm["central"].items(), key=lambda kv: -sm["b1"][SHEETS.index(kv[0])]):
        w = v["w"]
        L.append(f"| {s} | {idk[s]} | {w['I']:.2f} | {w['B']:.2f} | {w['N']:.2f} | {w['A']:.2f} | {v['confidence_factor']:.3f} |")
    se = P["sensitivity"]
    h = se["headline"]
    L += ["", "## Sensitivity", "",
          f"Equal weights, point scores, veto applied: first place = {se['leader_equal_weights']} ({idk[se['leader_equal_weights']]}). "
          + (f"Smallest single-score change that flips it: S′_{h['criterion']} of {h['sheet']} ({idk[h['sheet']]}) by "
             f"{h['min_delta']:+.2f} points → {h['new_leader']} ({idk[h['new_leader']]})." if h else "No single change flips it."), "",
          "Crowding sensitivity (the prereg's raw-count crowding instead of v2), b¹ top 5: "
          + ", ".join(f"{SHEETS[i]} ({idk[SHEETS[i]]}) {doc['sensitivity_crowding_v1_raw']['b1'][i]:.3f}"
                      for i in np.argsort(-np.asarray(doc['sensitivity_crowding_v1_raw']['b1']))[:5]) + ".", "",
          "## Unlock value", "",
          "Not computed: `research/priority/mira_question_map.html` has not been supplied, so the decision rule's "
          "tie-break is unavailable and ties are reported as ties.", "",
          "## Predictions (from the superseded prereg; reported, not gating)", "",
          f"- **P-25P-1** (M1 has the highest b¹): **{'HOLDS' if m1 in top else 'FAILS'}**. M1 b¹ = {b1[m1]:.3f}; "
          f"highest = {', '.join(f'{SHEETS[i]} ({idk[SHEETS[i]]}) {b1[i]:.3f}' for i in top)}"
          + (" (tie)" if len(top) > 1 else "") + ".",
          f"- **P-25P-2** (C1 ranks 10th–18th by a^h): **{'HOLDS' if c1pos >= 10 else 'FAILS'}**. C1 is {c1pos}th of 18 "
          f"(a^h {sm['a_h'][key_i['C1']]:.3f}, b¹ {b1[key_i['C1']]:.3f}, E[rank] {sm['expected_rank'][key_i['C1']]:.1f}).",
          f"- **P-25P-3** (α ≥ 0.667 on Attack and Importance; Innovation least reliable): **{'HOLDS' if p3 else 'FAILS'}**. "
          "α_I %.3f, α_B %.3f, α_N %.3f, α_A %.3f." % tuple(al.get(c) or float("nan") for c in "IBNA"), "",
          "Sources: `results/priority/stage2" + suf + ".json`, `rater_calls_*.jsonl`, `inputs_frozen.json`, "
          "`research/priority/stage2.py`.", ""]
    (RES / f"REPORT{suf}.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
