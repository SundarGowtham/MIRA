#!/usr/bin/env python
"""
Phase 22 Stage 0 (not an analysis): inventory, finding 34's tie-stratum
number, 22B tie-stratum pair counts, E1's training-target list, and GPU-hour
estimates from Gate S timing. Writes results/phase22/stage0.json and
results/phase22/e1_training_targets.json.

Note: the spec's Stage 0 item 2 says "finding 32"; the ranker's 0.523
tie-stratum agreement is finding 34 (finding 32 is reward capacity). The
number is read from results/phase17/rf_information_bound.json, which carries
its own CI, so no [E] bootstrap is needed.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))
from research.phase22_common import (ASTRAL_PATH, OUT_DIR, REFERENCES, STAGE_DIR, all_targets,  # noqa: E402
                                     provenance)

INPUTS = {
    "base_model_snapshot": "/models/huggingface/hub/models--Qwen--Qwen3-8B/snapshots",
    "e1_full_ckpt100": "runs/gdpo-qlora-gdpo-e1-ranker-rssft-full/checkpoint-100",
    "e1_full_ckpt200": "runs/gdpo-qlora-gdpo-e1-ranker-rssft-full/checkpoint-200",
    "e1_full_ckpt300": "runs/gdpo-qlora-gdpo-e1-ranker-rssft-full/checkpoint-300",
    "e1_old_ckpt300": "runs/gdpo-qlora-gdpo-e1-ranker-rssft/checkpoint-300",
    "sft_rssft_full": "runs/sft-qlora-sft-rssft-full/final",
    "sft_corpus_full": "runs/sft-qlora-sft-corpus-full/final",
    "base_ref_astral": str(REFERENCES["base"]["astral"]),
    "base_ref_heldout": str(REFERENCES["base"]["heldout"]),
    "rssft_full_ref_astral": str(REFERENCES["sft_rssft_full"]["astral"]),
    "rssft_full_ref_heldout": str(REFERENCES["sft_rssft_full"]["heldout"]),
    "astral": str(ASTRAL_PATH),
    "heldout_targets": "data/novelty/heldout_targets.json",
    "arrows3": "data/external/arrows/ARROWS",
    "sft_v3_corpus": "data/sft_v3",
    "kononova": "data/raw/synthesis_clean.json",
    "e1_train_data": "data/rl_run3/rl3_train.jsonl",
}
THRESHOLD = 5.0  # |delta wt%| for an ARROWS3 pair, as in finding 27/34's primary endpoint


def inventory():
    out = {}
    for k, p in INPUTS.items():
        path = Path(p) if p.startswith("/") else REPO_ROOT / p
        out[k] = {"path": p, "exists": path.exists()}
        if path.is_file() and path.suffix == ".jsonl":
            out[k]["rows"] = sum(1 for l in path.open() if l.strip())
    return out


def e1_targets():
    from core.data import load_jsonl, get_target
    rows = load_jsonl(REPO_ROOT / "data/rl_run3/rl3_train.jsonl")
    ts = [get_target(r) for r in rows]
    h = hashlib.sha256((REPO_ROOT / "data/rl_run3/rl3_train.jsonl").read_bytes()).hexdigest()
    doc = {"source": "data/rl_run3/rl3_train.jsonl (scripts/run_gdpo_e1.sh --data-dir data/rl_run3 --data-prefix rl3)",
           "sha256": h, "n_rows": len(ts), "n_unique": len(set(ts)), "targets": sorted(set(ts))}
    (OUT_DIR / "e1_training_targets.json").write_text(json.dumps(doc, indent=1))
    return {k: v for k, v in doc.items() if k != "targets"}


def finding34():
    d = json.loads((REPO_ROOT / "results/phase17/rf_information_bound.json").read_text())
    r = d["ybco_primary"]["R4_ranker"]["beyond_rule_tie_stratum"]
    return {"source": "results/phase17/rf_information_bound.json :: ybco_primary.R4_ranker.beyond_rule_tie_stratum",
            "finding": 34, "n_tie_pairs": r["n"], "agreement": r["agreement"], "ci95": r["ci95"],
            "ci_from_file": True, "note": "spec Stage 0 item 2 names finding 32; the 0.523 is finding 34"}


def tie_counts():
    import research.distributional.arrows_gate_scoring as a
    carb = lambda ps: any(p in a.CARBONATES for p in ps)
    arrows = {}
    for name in a.CANONICAL_TARGET:
        es, _ = a.load_target_entries(name)
        bt = defaultdict(list)
        for e in es:
            bt[e["temp_str"]].append(e)
        n = tie = 0
        for grp in bt.values():
            for x, y in itertools.combinations(grp, 2):
                if abs(x["wt_pct"] - y["wt_pct"]) < THRESHOLD - 1e-9:
                    continue
                n += 1
                tie += carb(x["precursors"]) == carb(y["precursors"])
        arrows[name] = {"pairs": n, "tie_pairs": tie}
    ast = json.loads(ASTRAL_PATH.read_text())["targets"]
    pairs = [t for t in ast if t.get("trad_best_purity") is not None and t.get("pred_best_purity") is not None]
    a_tie = [t["target"] for t in pairs if carb(t["traditional"]) == carb(t["predicted"])]
    a_tie_any = [t["target"] for t in pairs
                 if any("CO3" in p for p in t["traditional"]) == any("CO3" in p for p in t["predicted"])]
    arrows_tie_total = sum(v["tie_pairs"] for v in arrows.values())
    splits = {
        "primary (train ARROWS3 all, test ASTRAL tie)": {"test_pairs": len(a_tie), "testable": len(a_tie) >= 30},
        "secondary (train ASTRAL, test ARROWS3 tie)": {"test_pairs": arrows_tie_total, "train_pairs": len(pairs),
                                                       "testable": arrows_tie_total >= 30},
        "secondary (leave-one-target-out within ASTRAL)": {"pairs": len(pairs),
                                                           "note": "one pair per target: each held-out target has 1 test pair"},
    }
    return {"threshold_wt_pct": THRESHOLD, "carbonate_set": sorted(a.CARBONATES), "arrows3": arrows,
            "astral": {"pairs_with_purity": len(pairs), "tie_pairs": len(a_tie), "tie_targets": a_tie,
                       "tie_pairs_any_CO3_definition": len(a_tie_any),
                       "structure": "each ASTRAL target has exactly one traditional and one predicted route; "
                                    "traditional always 3 precursors, predicted always 2 (finding 23)"},
            "splits": splits,
            "P_22B_1_primary_split": "UNTESTABLE (fewer than 30 test pairs)" if len(a_tie) < 30 else "testable",
            "P_22D_2_astral_half": "UNTESTABLE (no ASTRAL tie-stratum pairs)" if not a_tie else "testable"}


def gpu_estimates():
    gs = json.loads((OUT_DIR / "gate_s.json").read_text())
    log = (REPO_ROOT / "run_logs/phase22_gate_s.log").read_text()
    m0 = re.findall(r"gen0: (\d+) calls in ([\d.]+) min", log)
    m1 = re.findall(r"arm F gen 1: (\d+) calls in ([\d.]+) min", log)
    calls = sum(int(c) for c, _ in m0 + m1)
    mins = sum(float(t) for _, t in m0 + m1)
    # Gate S runs only 64 / 32 requests at once; the KV cache holds ~5.9 sequences at full
    # length, so large batches run at about the same per-call rate. Phase 20 measured
    # ~1,000 samples/h on this card with the same settings.
    per_h_gate = calls / (mins / 60) if mins else None
    per_h = max(per_h_gate or 0, 700.0)
    n_t = len(all_targets())
    stages = {
        "22A search (gen0 16 + F 64 + R 64 per target, 75 targets)": 75 * (16 + 64 + 64),
        "22A floor (80 per target, 75 targets)": 75 * 80,
        "22D (1,024 per ASTRAL target, 35 targets)": 35 * 1024,
    }
    est = {k: {"calls": v, "gpu_hours": round(v / per_h, 1)} for k, v in stages.items()}
    est["22B V3 (16 programs x 10 rounds)"] = {"calls": 160, "gpu_hours": round(160 / per_h + 0.5, 1)}
    e1_log = (REPO_ROOT / "run_logs/phase20_chain.log")
    est["22C-1 RL (300 steps; E1-full measured 03:31 Nov 17 -> 04:06 Nov 22)"] = {"gpu_hours": 120.6}
    est["22C-1 sampling (3 checkpoints x 75 targets x 32)"] = {"calls": 3 * n_t * 32,
                                                               "gpu_hours": round(3 * n_t * 32 / per_h, 1)}
    est["22C-2 (only if P-22B-1 passes)"] = {"gpu_hours": "~125 (RL) + ~3 (sampling)"}
    d_hours = est["22D (1,024 per ASTRAL target, 35 targets)"]["gpu_hours"]
    return {"calls_per_hour_gate_s": per_h_gate, "calls_per_hour_used": per_h, "by_stage": est,
            "d1024_rule": "1,024 kept (estimate <= 60 GPU-h)" if d_hours <= 60 else "ABOVE 60 GPU-h -> use 512",
            "gate_s": {k: gs[k] for k in ("parse_rate", "median_child_tokens", "median_child_prompt_tokens")}}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = {**provenance(require_commit=False), "stage": "0", "inventory": inventory(),
           "e1_training_targets": e1_targets(), "finding_34_tie_stratum": finding34(),
           "tie_stratum_counts": tie_counts(), "gpu_estimates": gpu_estimates()}
    (OUT_DIR / "stage0.json").write_text(json.dumps(doc, indent=1, default=str))
    missing = [k for k, v in doc["inventory"].items() if not v["exists"]]
    print(json.dumps({"missing_inputs": missing, "tie": doc["tie_stratum_counts"]["splits"],
                      "gpu": doc["gpu_estimates"]}, indent=1, default=str))
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
