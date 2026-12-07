#!/usr/bin/env python
"""
research/phase24/stage0_inventory.py -- Phase 24 Stage 0 (data gate G24).

CPU only. No judge is loaded or called here. Reads the Precursor Genome
ledger (Walters et al., arXiv 2607.09903, CC BY 4.0; GitHub
lauren-walters/precursor-genome @ 78cb026) and builds the product-matched
comparison set that Stage 1 will score.

Definitions (proposed in the gate report, frozen in PHASE24_PREREG.md):
  usable sample   : no physical_failure, heating_temperature present,
                    >=1 refined phase, active refinement human quality 1 or 2
                    (authors discourage quality-3 in quantitative use).
  cation set      : elements of the two precursors minus {O, H, C, N}.
  product phase X : a refined phase (identified by pymatgen reduced formula,
                    polymorphs pooled) whose non-{O,H,C,N} element set equals
                    the pair's cation set (|set| >= 2) and which is not
                    either precursor's own formula.
  comparison      : two usable samples with the same cation set S, for each
                    X observed (>0) in at least one usable sample with set S.
                    Outcome = weight fraction of X (0 if X not refined).
  comparable      : PRIMARY = same heating_temperature (all runs share the
                    protocol 1 h dwell, same ramp, air box furnace).
                    SECONDARY (reported only) = any temperature.
  decisive        : |f_X(a) - f_X(b)| >= 0.05 (5 wt%). The paper reports no
                    replicate noise; 5 wt% is the ARROWS3 primary threshold
                    used in Phase 15 / 17.
Outputs (new files only):
  results/phase24/stage0_inventory.json
  results/phase24/stage0_comparisons.jsonl
Usage (tmux): PYTHONPATH=. uv run python research/phase24/stage0_inventory.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pymatgen.core import Composition

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "data/precursor_genome/ledger_precursor_genome.json"
OUT_DIR = REPO / "results/phase24"
OUT_INV = OUT_DIR / "stage0_inventory.json"
OUT_CMP = OUT_DIR / "stage0_comparisons.jsonl"

NONCATION = {"O", "H", "C", "N"}
CARBONATES = {"Li2CO3", "Na2CO3", "K2CO3", "BaCO3", "SrCO3", "CaCO3", "MgCO3"}
BARE_ALKALI_OXIDES = {"Li2O", "Na2O", "K2O", "Rb2O", "Cs2O"}
THRESH = 0.05
SOURCE = {"dataset": "Precursor Genome (Walters et al., arXiv 2607.09903)",
          "repo": "github.com/lauren-walters/precursor-genome", "commit": "78cb026aa6c9b53aa0ec26ea5611d523bc3c320a",
          "license": "CC BY 4.0"}


def red(f: str) -> str | None:
    try:
        return Composition(f).reduced_formula
    except Exception:
        return None


def cations(f: str) -> frozenset:
    return frozenset(str(e) for e in Composition(f).elements) - NONCATION


def active_quality(s: dict):
    try:
        sc = s["characterization"]["xrd"]["scans"][s["active_scan_index"]]
        cs = sc["refinement_cases"][sc["active_case_index"]]
        h = (cs.get("verification") or {}).get("quality_score_history") or []
        return Counter(h).most_common(1)[0][0] if h else None
    except Exception:
        return None


def parse_stoich(s: dict, precs: list[str]) -> list[float]:
    """target_stoichiometry like 'Ag2O-2Al(HO)3' -> molar coefficients aligned to precs."""
    out = {}
    for tok in (s.get("target_stoichiometry") or "").split("-"):
        i = 0
        while i < len(tok) and (tok[i].isdigit() or tok[i] == "."):
            i += 1
        coef = float(tok[:i]) if i else 1.0
        out[red(tok[i:])] = coef
    return [out.get(red(p), 1.0) for p in precs]


def main():
    raw = LEDGER.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    samples = json.loads(raw)["samples"]

    precursors = Counter()
    for s in samples:
        for p in s["precursors"]:
            precursors[p["formula"]] += 1
    carb_rxn = sum(any(p["formula"] in CARBONATES for p in s["precursors"]) for s in samples)
    bao_rxn = sum(any(red(p["formula"]) in {red(x) for x in BARE_ALKALI_OXIDES} for p in s["precursors"])
                  for s in samples)

    excl = Counter()
    usable = []
    all_phase_formulas = Counter()
    for s in samples:
        precs = [p["formula"] for p in s["precursors"]]
        T = (s.get("synthesis") or {}).get("heating_temperature")
        phases = (s.get("outcome") or {}).get("phases") or []
        for ph in phases:
            all_phase_formulas[red(ph["name"].split("_")[0])] += 1
        q = active_quality(s)
        if s.get("physical_failure"):
            excl["physical_failure"] += 1; continue
        if T is None:
            excl["no_temperature"] += 1; continue
        if not phases:
            excl["no_refined_phases"] += 1; continue
        if q not in (1, 2):
            excl[f"quality_{q}"] += 1; continue
        fr = defaultdict(float)
        for ph in phases:
            f = red(ph["name"].split("_")[0])
            if f:
                fr[f] += float(ph["weight_percent"])
        cs = cations(precs[0]) | cations(precs[1])
        usable.append({
            "sample_id": s["sample_id"], "precursors": precs, "amounts": parse_stoich(s, precs),
            "prec_red": {red(p) for p in precs}, "T": T, "cations": cs, "fractions": dict(fr),
            "quality": q, "reaction_category": (s.get("outcome") or {}).get("reaction_category"),
            "melting_points_c": [p.get("melting_point_c") for p in s["precursors"]],
            "has_carbonate": any(p in CARBONATES for p in precs),
            "paper_reaction_energy_ev_per_atom": s.get("reaction_energy_ev_per_atom"),
        })

    groups = defaultdict(list)
    for u in usable:
        if len(u["cations"]) >= 2:
            groups[u["cations"]].append(u)

    comps = []
    for cs, members in groups.items():
        if len(members) < 2:
            continue
        xs = set()
        for u in members:
            for f, w in u["fractions"].items():
                if w > 0 and f not in u["prec_red"] and cations(f) == cs:
                    xs.add(f)
        all_prec = set().union(*(u["prec_red"] for u in members))
        xs -= all_prec
        for X in sorted(xs):
            for a, b in combinations(sorted(members, key=lambda u: u["sample_id"]), 2):
                fa, fb = a["fractions"].get(X, 0.0), b["fractions"].get(X, 0.0)
                d = fa - fb
                comps.append({
                    "product": X, "cation_set": sorted(cs),
                    "a": a["sample_id"], "b": b["sample_id"],
                    "precursors_a": a["precursors"], "precursors_b": b["precursors"],
                    "amounts_a": a["amounts"], "amounts_b": b["amounts"],
                    "T_a": a["T"], "T_b": b["T"], "matched_T": a["T"] == b["T"],
                    "frac_a": round(fa, 4), "frac_b": round(fb, 4),
                    "decisive": abs(d) >= THRESH - 1e-12,
                    "actual": (1 if d > 0 else -1) if abs(d) >= THRESH - 1e-12 else None,
                    "carbonate_a": a["has_carbonate"], "carbonate_b": b["has_carbonate"],
                    "carbonate_tied": a["has_carbonate"] == b["has_carbonate"],
                    "mp_a": a["melting_points_c"], "mp_b": b["melting_points_c"],
                    "paper_rxnE_a": a["paper_reaction_energy_ev_per_atom"],
                    "paper_rxnE_b": b["paper_reaction_energy_ev_per_atom"],
                })

    def summarize(rows):
        dec = [r for r in rows if r["decisive"]]
        per_x = Counter(r["product"] for r in dec)
        return {
            "n_comparisons": len(rows), "n_decisive": len(dec),
            "n_product_phases_decisive": len(per_x),
            "n_cation_sets_decisive": len({tuple(r["cation_set"]) for r in dec}),
            "n_decisive_carbonate_tied": sum(r["carbonate_tied"] for r in dec),
            "n_decisive_carbonate_untied": sum(not r["carbonate_tied"] for r in dec),
            "n_product_phases_decisive_carbonate_tied": len({r["product"] for r in dec if r["carbonate_tied"]}),
            "decisive_per_product": dict(per_x.most_common()),
            "max_share_one_product": (max(per_x.values()) / len(dec)) if dec else None,
        }

    prim = [c for c in comps if c["matched_T"]]
    inv = {
        "source": SOURCE, "ledger_sha256": sha,
        "n_reactions": len(samples), "n_unique_precursors": len(precursors),
        "precursors": dict(precursors),
        "n_unique_refined_phase_formulas": len(all_phase_formulas),
        "n_reactions_with_carbonate": carb_rxn,
        "n_reactions_with_bare_alkali_oxide": bao_rxn,
        "exclusions": dict(excl), "n_usable": len(usable),
        "n_cation_set_groups_ge2_members": sum(len(m) >= 2 for m in groups.values()),
        "threshold_wt_fraction": THRESH,
        "primary_matched_T": summarize(prim),
        "secondary_any_T": summarize(comps),
    }
    p = inv["primary_matched_T"]
    inv["gate_G24_primary"] = {
        "decisive_ge_150": p["n_decisive"] >= 150,
        "products_ge_15": p["n_product_phases_decisive"] >= 15,
        "carbonate_tied_ge_40": p["n_decisive_carbonate_tied"] >= 40,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (OUT_INV, OUT_CMP):
        if path.exists():
            sys.exit(f"refusing to overwrite {path}")
    OUT_INV.write_text(json.dumps(inv, indent=1))
    with OUT_CMP.open("w") as f:
        for c in comps:
            f.write(json.dumps(c) + "\n")
    print(json.dumps({k: v for k, v in inv.items() if k != "precursors"}, indent=1))


if __name__ == "__main__":
    main()
