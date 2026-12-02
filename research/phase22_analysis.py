#!/usr/bin/env python
"""
research/phase22_analysis.py -- every Phase 22 analysis (P-22 numbers).
Each subcommand first waits for docs/phases/PHASE22_PREREG.md to be committed
with the saved blob (phase22_common.provenance), then writes a NEW file in
results/phase22/.

  a       22A: P-22A-1, P-22A-2, measurements           -> p22a.json
  d       22D: P-22D-1, P-22D-2, measurements           -> p22d.json
  b       22B: P-22B-1 and all splits (reads verifier outputs) -> p22b.json
  c1      22C-1: P-22C-1, P-22C-2, measurements         -> p22c1.json
  report  summary of every registered result            -> summary.json

Definitions used here (spec "Fixed definitions"):
  new-recipe share: among a sample set's PARSED samples, the share whose recipe
    is absent from the before-model's full 232-sample reference for that
    target; pooled over targets (sum new / sum parsed). Unparsed samples have
    no recipe and are counted separately (parse rate reported).
  CI: 95%, cluster bootstrap over targets (paired: the same resampled targets
    for both quantities of a difference), 10,000 draws, seed 20261125.
  ASTRAL hits: finding 18/22 rule-picked metric (exact canonical match to
    ASTRAL's predicted set; research/phase18_common.astral_lab).
  paired hit test: exact McNemar (two-sided binomial on discordant targets).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))
from research.phase22_common import (DATA_DIR, N_BOOT, OUT_DIR, SEED, astral_targets,  # noqa: E402
                                     heldout_targets, notify, provenance, reference_recipes, write_json)


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()] if path.exists() else []


def mcnemar_exact(a: dict, b: dict) -> dict:
    """a, b: target -> bool. Two-sided exact binomial on discordant pairs."""
    n10 = sum(1 for t in a if a[t] and not b[t])
    n01 = sum(1 for t in a if b[t] and not a[t])
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        k = min(n10, n01)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p": p}


def boot_ci(targets: list[str], stat, seed=SEED, n=N_BOOT) -> list[float]:
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        samp = [targets[rng.randrange(len(targets))] for _ in targets]
        v = stat(samp)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def new_counts(rs: list[dict], ref: dict[str, set]) -> dict[str, list[int]]:
    """target -> [n_new, n_parsed, n_total]"""
    out = defaultdict(lambda: [0, 0, 0])
    for r in rs:
        c = out[r["target"]]
        c[2] += 1
        if r.get("recipe"):
            c[1] += 1
            c[0] += tuple(r["recipe"]) not in ref.get(r["target"], set())
    return out


def pooled(counts, ts):
    num = sum(counts[t][0] for t in ts)
    den = sum(counts[t][1] for t in ts)
    return num / den if den else None


def diff_with_ci(ca, cb, ts):
    point = pooled(ca, ts) - pooled(cb, ts)

    def stat(s):
        x, y = pooled(ca, s), pooled(cb, s)
        return None if x is None or y is None else x - y
    return {"point": point, "share_a": pooled(ca, ts), "share_b": pooled(cb, ts), "ci95": boot_ci(ts, stat),
            "n_targets": len(ts)}


def astral_hits(rs_by_target: dict[str, list[tuple]]) -> dict[str, bool]:
    from research.phase18_common import astral_lab
    lab = astral_lab()
    return {t: any(set(y) == set(lab[t]["phase16_hit_set"]) for y in rs_by_target.get(t, []))
            for t in astral_targets()}


def base_n32_hits() -> dict[str, bool]:
    from research.phase18_common import load_recipes, recipes
    cache = load_recipes()
    return astral_hits({t: [tuple(y) for y in recipes(cache, "base", "astral", t, group="resampling_rate")]
                        for t in astral_targets()})


# ------------------------------------------------------------- novelty tiers
def corpus_sets():
    from validator import SynthesisValidator
    from core.reward import parse_completion
    from support_growth_by_checkpoint import precset_of
    cache = OUT_DIR / "_corpus_recipe_sets.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return {tuple(x) for x in d["sft_v3"]}, {tuple(x) for x in d["kononova"]}
    norm = SynthesisValidator._normalize_formula
    kon = set()
    for r in json.loads((REPO_ROOT / "data/raw/synthesis_clean.json").read_text()):
        ps = tuple(sorted({norm(p["formula"]) for p in r.get("precursors") or [] if p.get("formula")}))
        if ps:
            kon.add(ps)
    sft = set()
    for split in ("sft_train", "sft_val", "sft_test"):
        p = REPO_ROOT / "data/sft_v3" / f"{split}.jsonl"
        for line in p.open():
            if not line.strip():
                continue
            rec = json.loads(line)
            comp = rec.get("completion") or rec.get("response") or ""
            tgt = rec.get("target") or rec.get("target_formula") or ""
            try:
                route = parse_completion(comp, tgt)
                ps = precset_of(route) if route is not None else None
            except Exception:
                ps = None
            if ps:
                sft.add(tuple(ps))
    cache.write_text(json.dumps({"sft_v3": sorted(map(list, sft)), "kononova": sorted(map(list, kon))}))
    return sft, kon


def tiers(new_recipes: list[tuple]) -> dict:
    sft, kon = corpus_sets()
    c = Counter()
    for y in new_recipes:
        c["in_sft_v3" if y in sft else ("in_kononova" if y in kon else "in_none")] += 1
    n = len(new_recipes)
    return {"n_new_recipes": n, **{k: {"n": v, "share": v / n if n else None} for k, v in c.items()},
            "definition": "distinct (target, recipe) pairs new vs Base's reference; tier = recipe (any target) "
                          "in data/sft_v3 completions, else in the Kononova corpus, else in none"}


# ------------------------------------------------------------- 22A
def cmd_a():
    prov = provenance()
    gen0 = rows(DATA_DIR / "search_gen0.jsonl")
    arm = {k: rows(DATA_DIR / f"search_{k}.jsonl") for k in ("F", "R")}
    floor = rows(DATA_DIR / "floor_n80.jsonl")
    ref = {**reference_recipes("base", "astral"), **reference_recipes("base", "heldout")}
    ho, ast = heldout_targets(), astral_targets()
    cf = new_counts(floor, ref)
    res = {}
    for k in ("F", "R"):
        calls = gen0 + arm[k]
        ck = new_counts(calls, ref)
        n_per_t = Counter(r["target"] for r in calls)
        d_ho = diff_with_ci(ck, cf, ho)
        d_ast = diff_with_ci(ck, cf, ast)
        # n32 set: the 32 children of generations 5-8, per ASTRAL target
        n32 = defaultdict(list)
        for r in arm[k]:
            if r["gen"] >= 5 and r.get("recipe"):
                n32[r["target"]].append(tuple(r["recipe"]))
        n32_counts = Counter(r["target"] for r in arm[k] if r["gen"] >= 5)
        h = astral_hits(n32)
        hb = base_n32_hits()
        mc = mcnemar_exact(h, hb)
        by_gen = {}
        for g in range(0, 9):
            rs = gen0 if g == 0 else [r for r in arm[k] if r["gen"] == g]
            fit = [r["fitness"] for r in rs if r["valid"] and r["fitness"] is not None]
            by_gen[g] = {"n": len(rs), "parse_rate": sum(r["parsed"] for r in rs) / len(rs) if rs else None,
                         "validity_rate": sum(r["valid"] for r in rs) / len(rs) if rs else None,
                         "mean_fitness_valid": sum(fit) / len(fit) if fit else None}
        kids = [r for r in arm[k] if r["prompt_kind"] == "mutation" and r.get("recipe")]
        copies = sum(1 for r in kids if any(p["recipe"] == r["recipe"] for p in r["parents"]))
        new_pairs = sorted({(r["target"], tuple(r["recipe"])) for r in calls
                            if r.get("recipe") and tuple(r["recipe"]) not in ref.get(r["target"], set())})
        res[k] = {
            "calls_per_target_min_max": [min(n_per_t.values(), default=0), max(n_per_t.values(), default=0)],
            "new_share_minus_floor_heldout": d_ho, "new_share_minus_floor_astral": d_ast,
            "astral_n32_hits": {"exact_full": f"{sum(h.values())}/35", "hit_targets": sorted(t for t, v in h.items() if v),
                                "n32_calls_per_target_min_max": [min(n32_counts.values(), default=0), max(n32_counts.values(), default=0)]},
            "base_n32_hits": f"{sum(hb.values())}/35 (base_reference_astral, resampling_rate group)",
            "mcnemar_vs_base": mc, "by_generation": by_gen,
            "child_copies_a_parent": {"n_children_parsed": len(kids), "n_copies": copies,
                                      "share": copies / len(kids) if kids else None},
            "novelty_tiers": tiers([y for _, y in new_pairs]),
            "selection_modes": dict(Counter(r["selection"] for r in arm[k])),
        }
    floor_parse = sum(1 for r in floor if r.get("recipe")) / len(floor) if floor else None
    doc = {**prov, "block": "22A",
           "P_22A_1": {"statement": "New-recipe share of all 80 calls in 22A-F minus the same share for the "
                                    "budget-matched floor has a CI entirely above 0 on the held-out targets.",
                       **res["F"]["new_share_minus_floor_heldout"],
                       "holds": res["F"]["new_share_minus_floor_heldout"]["ci95"][0] > 0},
           "P_22A_2": {"statement": "22A-F's n32 set (children of generations 5-8) ASTRAL hits do not differ from "
                                    "Base's existing n32 hits (paired exact McNemar, p >= 0.05).",
                       "hits_22A_F": res["F"]["astral_n32_hits"]["exact_full"], "hits_base": res["F"]["base_n32_hits"],
                       **res["F"]["mcnemar_vs_base"], "holds": res["F"]["mcnemar_vs_base"]["p"] >= 0.05},
           "arms": res, "floor": {"n": len(floor), "parse_rate": floor_parse},
           "level_classification": "NOT COMPUTED: the spec points to Phase 21's definitions (structural, "
                                   "compositional, transformational); no Phase 21 file exists in the repo.",
           "definitions": __doc__}
    write_json("p22a.json", doc)
    print(json.dumps({k: doc[k] for k in ("P_22A_1", "P_22A_2")}, indent=1, default=str))
    notify(f"MIRA phase22 22A analysis: P-22A-1 holds={doc['P_22A_1']['holds']}, "
           f"P-22A-2 holds={doc['P_22A_2']['holds']}")


# ------------------------------------------------------------- 22D
def parse_recipes(path: Path) -> dict[str, list[tuple]]:
    """target -> list of recipes (parsed samples only) for a raw generation file; cached."""
    from core.reward import parse_completion
    from support_growth_by_checkpoint import precset_of
    cache = OUT_DIR / f"_recipes_{path.stem}.json"
    sig = [path.stat().st_size, int(path.stat().st_mtime)]
    if cache.exists():
        d = json.loads(cache.read_text())
        if d["sig"] == sig:
            return {t: [tuple(y) for y in ys] for t, ys in d["recipes"].items()}
    out, n = defaultdict(list), Counter()
    for line in path.open():
        if not line.strip():
            continue
        r = json.loads(line)
        n[r["target"]] += 1
        try:
            route = parse_completion(r["completion"], r["target"])
            ps = precset_of(route) if route is not None else None
        except Exception:
            ps = None
        if ps:
            out[r["target"]].append(tuple(ps))
    cache.write_text(json.dumps({"sig": sig, "n_rows": dict(n), "recipes": {t: [list(y) for y in ys] for t, ys in out.items()}}))
    return dict(out)


def richness(ys: list[tuple]) -> dict:
    c = Counter(ys)
    f1 = sum(1 for v in c.values() if v == 1)
    f2 = sum(1 for v in c.values() if v == 2)
    n = len(ys)
    chao1 = len(c) + (f1 * f1 / (2 * f2) if f2 > 0 else f1 * (f1 - 1) / 2)
    return {"n_parsed": n, "distinct": len(c), "f1": f1, "f2": f2,
            "good_turing_unseen_mass": f1 / n if n else None, "chao1": chao1}


def cmd_d():
    prov = provenance()
    from research.phase18_common import astral_lab, load_recipes, recipes
    lab = astral_lab()
    d = parse_recipes(DATA_DIR / "d1024_astral.jsonl")
    n_rows = json.loads((OUT_DIR / "_recipes_d1024_astral.json").read_text())["n_rows"]
    per = {}
    for t in astral_targets():
        pred = tuple(sorted(lab[t]["phase16_hit_set"]))
        ys = d.get(t, [])
        cnt = sum(1 for y in ys if set(y) == set(pred))
        per[t] = {"astral_picked_set": list(pred), "count": cnt, "n_rows": n_rows.get(t, 0), "n_parsed": len(ys),
                  "rule_of_three_upper_bound": None if cnt else (3 / len(ys) if ys else None)}
    seen = sum(1 for v in per.values() if v["count"] > 0)
    # P-22D-2: frequency as a verifier on tie-stratum pairs
    import research.distributional.arrows_gate_scoring as a
    carb = lambda ps: any(p in a.CARBONATES for p in ps)
    ast_pairs = [t for t in json.loads((REPO_ROOT / "results/astral_validation_set.json").read_text())["targets"]
                 if t.get("trad_best_purity") is not None and t.get("pred_best_purity") is not None
                 and carb(t["traditional"]) == carb(t["predicted"])]
    base_targets = set(astral_targets()) | set(heldout_targets())
    arrows_overlap = sorted(set(a.CANONICAL_TARGET.values()) & base_targets)
    p2 = {"statement": "Frequency in Base's samples as a verifier: agreement with the lab ordering on tie-stratum "
                       "pairs > 0.5 with a CI excluding 0.5.",
          "astral": {"tie_pairs": len(ast_pairs), "result": "UNTESTABLE (0 ASTRAL tie-stratum pairs)" if not ast_pairs
                     else "see pairs"},
          "arrows3": {"targets_in_base_reference": arrows_overlap,
                      "result": "UNTESTABLE (no ARROWS3 target is in Base's 232-sample reference)" if not arrows_overlap
                      else "see pairs"},
          "holds": None}
    if ast_pairs:
        vals = []
        for t in ast_pairs:
            c = Counter(d.get(t["target"], []))
            ft = c[tuple(sorted(set(t["traditional"])))]
            fp = c[tuple(sorted(set(t["predicted"])))]
            lab_trad_wins = t["trad_best_purity"] > t["pred_best_purity"]
            vals.append(0.5 if ft == fp else float((ft > fp) == lab_trad_wins))
        p2["astral"].update({"agreement": sum(vals) / len(vals)})
    cache = load_recipes()
    rich = {t: {"d1024": richness(d.get(t, [])),
                "base_232": richness([tuple(y) for y in recipes(cache, "base", "astral", t)])} for t in astral_targets()}
    # 22A's new recipes (vs Base's reference) on ASTRAL targets that fall inside the 1,024 set
    ref = reference_recipes("base", "astral")
    inside = {}
    for k in ("F", "R"):
        rs = rows(DATA_DIR / "search_gen0.jsonl") + rows(DATA_DIR / f"search_{k}.jsonl")
        new = {(r["target"], tuple(r["recipe"])) for r in rs if r["set"] == "astral" and r.get("recipe")
               and tuple(r["recipe"]) not in ref.get(r["target"], set())}
        hit = sum(1 for t, y in new if y in set(d.get(t, [])))
        inside[k] = {"n_new_astral": len(new), "inside_d1024": hit, "share": hit / len(new) if new else None}
    doc = {**prov, "block": "22D", "n_per_target": 1024,
           "P_22D_1": {"statement": "At least 18 of the 35 ASTRAL-picked sets appear at least once in the 1,024 samples.",
                       "n_seen": seen, "n_targets": 35, "holds": seen >= 18, "per_target": per},
           "P_22D_2": p2,
           "measurements": {"richness": rich, "22A_new_recipes_inside_d1024": inside,
                            "median_good_turing_d1024": sorted(v["d1024"]["good_turing_unseen_mass"] or 0 for v in rich.values())[17],
                            "median_good_turing_base232": sorted(v["base_232"]["good_turing_unseen_mass"] or 0 for v in rich.values())[17]},
           "definitions": "picked set = ASTRAL's predicted set (finding 18/22 hit set), canonical match; Good-Turing "
                          "unseen mass = f1/n over parsed samples; Chao1 = S + f1^2/(2 f2) (f1(f1-1)/2 if f2 = 0)."}
    write_json("p22d.json", doc)
    print(json.dumps({"P_22D_1": {k: doc["P_22D_1"][k] for k in ("n_seen", "holds")}, "P_22D_2": p2}, indent=1))
    notify(f"MIRA phase22 22D analysis: P-22D-1 {seen}/35 seen (holds={seen >= 18}); P-22D-2 untestable/see file")


# ------------------------------------------------------------- 22B
def cmd_b():
    prov = provenance()
    import research.phase22_verifier as V
    from research.phase22_common import STAGE_DIR
    recs = V.build_features()
    names_all = V.feature_names(recs)
    names_no_n = [n for n in names_all if n not in ("n_precursors", "rk_n_precursors")]
    arrows, astral = V.make_pairs(recs, "arrows3"), V.make_pairs(recs, "astral")
    arrows_tie = [p for p in arrows if p["tie_stratum"]]
    astral_tie = [p for p in astral if p["tie_stratum"]]

    def v3_fn(train):
        p = STAGE_DIR / f"v3_selected_{train}.json"
        if not p.exists():
            return None, None
        sel = json.loads(p.read_text())["selected"]
        return (V.compile_program(sel["source"]), sel) if sel else (None, None)

    def evaluate(train, test, names, v3_train, tag):
        if not test:
            return {"n_test_pairs": 0, "result": "UNTESTABLE (no test pairs)"}
        for p in test:
            p.pop("_tmp", None)
        res = {"n_train_pairs": len(train), "n_test_pairs": len(test)}
        keys = {}
        for kind in ("V1", "V2"):
            probs = V.fit_predict(kind, train, test, names)
            for p, pr in zip(test, probs):
                p[f"agr_{kind}_{tag}"] = V.agreement_from_prob(pr, p["label"])
            keys[kind] = f"agr_{kind}_{tag}"
        fn, sel = v3_fn(v3_train) if v3_train else (None, None)
        if fn is not None:
            for p in test:
                try:
                    sa, sb = fn(dict(p["a"]["features"])), fn(dict(p["b"]["features"]))
                except Exception:
                    sa = sb = None
                p[f"agr_V3_{tag}"] = V.agreement_from_scores(sa, sb, p["label"])
            keys["V3"] = f"agr_V3_{tag}"
            res["V3_selected_train_agreement"] = sel["train_agreement"]
        for p in test:
            p[f"agr_ranker_{tag}"] = V.agreement_from_scores(p["a"]["ranker_reward"], p["b"]["ranker_reward"], p["label"])
            ca, cb = V.is_carb(p["a"]["precursors"]), V.is_carb(p["b"]["precursors"])
            p[f"agr_carbfree_{tag}"] = 0.5 if ca == cb else float((not ca) == (p["label"] == 1))
        keys["ranker"] = f"agr_ranker_{tag}"
        keys["carbonate_free_rule"] = f"agr_carbfree_{tag}"
        for k, key in keys.items():
            m = sum(p[key] for p in test) / len(test)
            res[k] = {"agreement": m, "ci95": V.ci_agreement(test, key)}
            if k in ("V1", "V2", "V3"):
                res[k]["minus_ranker"] = {"point": m - res.get("ranker", {}).get("agreement", float("nan"))
                                          if "ranker" in res else None,
                                          "ci95": V.ci_diff(test, key, keys["ranker"])}
        for k in ("V1", "V2", "V3"):
            if k in res:
                res[k]["minus_ranker"]["point"] = res[k]["agreement"] - res["ranker"]["agreement"]
        best = max((k for k in ("V1", "V2", "V3") if k in res), key=lambda k: res[k]["agreement"])
        res["best"] = best
        res["gate_a"] = res[best]["agreement"] > 0.5 and res[best]["ci95"][0] > 0.5
        res["gate_b"] = res[best]["minus_ranker"]["ci95"][0] > 0
        return res

    splits = {
        "primary: train ARROWS3 (all pairs), test ASTRAL tie stratum": evaluate(arrows, astral_tie, names_all, "arrows3", "p"),
        "secondary: train ASTRAL, test ARROWS3 tie stratum": evaluate(astral, arrows_tie, names_all, "astral", "s1"),
    }
    # leave-one-target-out within ASTRAL (each fold: one target's single pair)
    loto = {}
    for kind in ("V1", "V2"):
        vals = []
        for i, p in enumerate(astral):
            train = astral[:i] + astral[i + 1:]
            pr = V.fit_predict(kind, train, [p], names_all)[0]
            p[f"agr_{kind}_loto"] = V.agreement_from_prob(pr, p["label"])
            vals.append(p[f"agr_{kind}_loto"])
        loto[kind] = {"agreement": sum(vals) / len(vals), "ci95": V.ci_agreement(astral, f"agr_{kind}_loto")}
    for p in astral:
        p["agr_ranker_loto"] = V.agreement_from_scores(p["a"]["ranker_reward"], p["b"]["ranker_reward"], p["label"])
    loto["ranker"] = {"agreement": sum(p["agr_ranker_loto"] for p in astral) / len(astral),
                      "ci95": V.ci_agreement(astral, "agr_ranker_loto")}
    loto["V3"] = "not run: V3's program search is one search per training set, not per fold"
    loto["n_pairs"] = len(astral)
    splits["secondary: leave-one-target-out within ASTRAL"] = loto
    # [E] the secondary split without the two precursor-count features (finding 23: in ASTRAL the
    # traditional route always has 3 precursors and the predicted route 2, so these features encode the label)
    e_no_n = evaluate(astral, arrows_tie, names_no_n, None, "s1_non")
    prim = splits["primary: train ARROWS3 (all pairs), test ASTRAL tie stratum"]
    testable = prim.get("n_test_pairs", 0) >= 30
    doc = {**prov, "block": "22B",
           "pairs": {"arrows3_all": len(arrows), "arrows3_tie": len(arrows_tie), "astral_all": len(astral),
                     "astral_tie": len(astral_tie)},
           "P_22B_1": {"statement": "On the primary test split, the best of V1-V3 passes (a) agreement > 0.5 with a CI "
                                    "excluding 0.5 and (b) agreement minus the ranker's with a CI above 0.",
                       "testable": testable,
                       "result": ("UNTESTABLE: the primary test split (ASTRAL tie stratum) has "
                                  f"{prim.get('n_test_pairs', 0)} pairs, fewer than 30 (Stage 0 item 3)") if not testable
                       else ("PASSES" if prim["gate_a"] and prim["gate_b"] else "FAILS"),
                       "passes": bool(testable and prim["gate_a"] and prim["gate_b"]),
                       "consequence": "22C-2 is skipped (it runs only if P-22B-1 passes)"},
           "splits": splits,
           "E_secondary_without_precursor_count_features": {"label": "[E]", **e_no_n},
           "features": names_all}
    write_json("p22b.json", doc)
    print(json.dumps(doc["P_22B_1"], indent=1))
    notify(f"MIRA phase22 22B analysis: P-22B-1 {doc['P_22B_1']['result'][:60]}")


# ------------------------------------------------------------- 22C-1
C1_TAG = "gdpo-e1-novelty-rssft-full"


def cmd_c1():
    prov = provenance()
    import support_growth_by_checkpoint as sg
    from research.phase22_common import Scorer, STAGE_DIR
    P20 = REPO_ROOT / "data" / "novelty" / "phase20"
    ref = {ts: P20 / f"sft_rssft_full_reference_{ts}.jsonl" for ts in ("astral", "heldout")}
    sg.RSSFT_PATHS = ref
    sg.SOURCES = {("sft_rssft_full", ts): ("raw_reference", ref[ts]) for ts in ("astral", "heldout")}
    for c in (100, 200, 300):
        for ts in ("astral", "heldout"):
            sg.SOURCES[(f"novelty_ckpt{c}", ts)] = ("raw", DATA_DIR / f"novelty_ckpt{c}_{ts}_n32.jsonl")
    sg.CHECKPOINT_ORDER = ["sft_rssft_full", "novelty_ckpt100", "novelty_ckpt200", "novelty_ckpt300"]
    raw_out = OUT_DIR / "support_growth_by_checkpoint_novelty.json"
    if raw_out.exists():
        raise SystemExit(f"refusing to overwrite {raw_out}")
    sg.OUT_PATH = raw_out
    sg.main()
    bc = json.loads(raw_out.read_text())["by_checkpoint"]
    e1 = json.loads((REPO_ROOT / "results/phase20/p20_2.json").read_text())["by_checkpoint"]
    verdict = {}
    for ts in ("astral", "heldout"):
        floor = bc["sft_rssft_full"][ts]
        for c in (100, 200, 300):
            r = bc[f"novelty_ckpt{c}"][ts]
            verdict[f"{ts}_ckpt{c}"] = {"point": r["point"], "ci95": r["ci95"], "floor_point": floor["point"],
                                        "floor_ci95": floor["ci95"], "exceeds_floor": r["ci95"][0] > floor["ci95"][1],
                                        "e1_full_same_checkpoint": e1.get(f"{ts}_ckpt{c}")}
    h300 = verdict["heldout_ckpt300"]
    # P-22C-2: ASTRAL hits at step 300 vs sft-rssft-full's n32
    by = defaultdict(list)
    for r in rows(DATA_DIR / "novelty_ckpt300_astral_n32.jsonl"):
        pass
    rec300 = parse_recipes(DATA_DIR / "novelty_ckpt300_astral_n32.jsonl")
    recinit = parse_recipes(P20 / "sft_rssft_full_astral_n32.jsonl")
    h_new, h_init = astral_hits(rec300), astral_hits(recinit)
    mc = mcnemar_exact(h_new, h_init)
    # measurements: validity rate, tiers, carbonate share, novelty-channel variance
    sc = Scorer()
    meas = {}
    refs = {**reference_recipes("sft_rssft_full", "astral"), **reference_recipes("sft_rssft_full", "heldout")}
    for c in (100, 200, 300):
        rs = rows(DATA_DIR / f"novelty_ckpt{c}_astral_n32.jsonl") + rows(DATA_DIR / f"novelty_ckpt{c}_heldout_n32.jsonl")
        scored = [sc.score(r["completion"], r["target"]) for r in rs]
        new = sorted({(r["target"], tuple(s["recipe"])) for r, s in zip(rs, scored)
                      if s["recipe"] and tuple(s["recipe"]) not in refs.get(r["target"], set())})
        meas[f"ckpt{c}"] = {"n": len(rs), "parse_rate": sum(s["parsed"] for s in scored) / len(rs),
                            "validity_rate": sum(s["valid"] for s in scored) / len(rs),
                            "novelty_tiers_vs_sft_rssft_full_ref": tiers([y for _, y in new])}
    try:
        from alkali_source_share import tally_astral_dump
        dump = OUT_DIR / "_astral_dump_novelty_ckpt300.json"
        dump.write_text(json.dumps({"results": [{"target": t, "samples": [{"precursors": list(y)} for y in rec300.get(t, [])]}
                                                for t in astral_targets()]}))
        meas["alkali_source_share_ckpt300"] = tally_astral_dump(dump)
    except Exception as e:
        meas["alkali_source_share_ckpt300"] = f"failed: {e!r}"
    nc = REPO_ROOT / "runs/phase22/novelty_counts.json"
    if nc.exists():
        ss = json.loads(nc.read_text())["step_stats"]
        # the probe eval (every 50 steps) also calls the reward fns, so step keys 50, 100, ... mix
        # eval groups with training groups; they are dropped here. Probe targets share no target
        # with rl3_train, so their counts never entered a training reward.
        meas["novelty_channel_nonzero_variance_share_by_step"] = {
            s: v["groups_nonzero_var"] / v["groups"] for s, v in sorted(ss.items(), key=lambda kv: int(kv[0]))
            if v["groups"] and int(s) % 50 != 0}
        meas["novelty_channel_nonzero_variance_note"] = (
            "training steps only: step keys that are multiples of 50 dropped (probe-eval rollouts were also "
            "scored by the novelty fn at those steps; the 24 probe targets in the counts file are disjoint "
            "from rl3_train, so training rewards were unaffected)")
    doc = {**prov, "block": "22C-1", "run": C1_TAG,
           "P_22C_1": {"statement": "At step 300, the new-recipe rate against sft-rssft-full's floor (P-20-2 procedure) "
                                    "does not exceed the floor on held-out targets.",
                       **h300, "holds": not h300["exceeds_floor"]},
           "P_22C_2": {"statement": "ASTRAL hits at step 300 do not differ from sft-rssft-full's (paired McNemar, p >= 0.05).",
                       "hits_step300": f"{sum(h_new.values())}/35", "hits_sft_rssft_full": f"{sum(h_init.values())}/35",
                       **mc, "holds": mc["p"] >= 0.05},
           "by_checkpoint": verdict, "measurements": meas,
           "level_classification": "NOT COMPUTED: Phase 21's definitions are not in the repo.",
           "raw": str(raw_out.relative_to(REPO_ROOT))}
    write_json("p22c1.json", doc)
    print(json.dumps({k: doc[k] for k in ("P_22C_1", "P_22C_2")}, indent=1, default=str))
    notify(f"MIRA phase22 22C-1 analysis: P-22C-1 holds={doc['P_22C_1']['holds']}, P-22C-2 holds={doc['P_22C_2']['holds']}")


def cmd_report():
    prov = provenance()
    out = {}
    for f, keys in (("p22a.json", ("P_22A_1", "P_22A_2")), ("p22b.json", ("P_22B_1",)),
                    ("p22d.json", ("P_22D_1", "P_22D_2")), ("p22c1.json", ("P_22C_1", "P_22C_2"))):
        p = OUT_DIR / f
        if not p.exists():
            out[f] = "missing"
            continue
        d = json.loads(p.read_text())
        for k in keys:
            v = dict(d[k])
            v.pop("per_target", None)
            out[k] = v
    write_json("summary.json", {**prov, **out})
    print(json.dumps({k: (v.get("holds", v.get("result")) if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"]()


if __name__ == "__main__":
    main()
