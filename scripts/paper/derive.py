"""Derive paper counts that previously existed only as hand counts.

Writes results/paper/derived.json. Standard library only; same inputs give the
same bytes (sorted keys, fixed formatting, no timestamps).

Inputs:
  results/astral_validation_set.json
  results/phase22/p22d.json
  results/phase23/p23a.json

Usage (from repo root): python3 scripts/paper/derive.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASTRAL = "results/astral_validation_set.json"
P22D = "results/phase22/p22d.json"
P23A = "results/phase23/p23a.json"
OUT = ROOT / "results/paper/derived.json"

THRESHOLD_POINTS = 10  # robot minus textbook purity, whole percentage points


def load(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return json.load(f)


def diff_points(t):
    # Round to whole points before comparing, so float noise cannot move a
    # compound across the +/-10 line. Purities are fractions in [0, 1].
    return int(round((t["pred_best_purity"] - t["trad_best_purity"]) * 100))


def main():
    targets = load(ASTRAL)["targets"]
    per_target_22d = load(P22D)["P_22D_1"]["per_target"]
    unseen = load(P23A)["astral_unseen_sets"]["per_target"]

    clear, worse, similar = [], [], []
    for t in targets:
        d = diff_points(t)
        if d >= THRESHOLD_POINTS:
            clear.append(t["target"])
        elif d <= -THRESHOLD_POINTS:
            worse.append(t["target"])
        else:
            similar.append(t["target"])

    missing = [n for n in clear if n not in per_target_22d]
    if missing:
        raise SystemExit(f"clear-win targets absent from p22d per_target: {missing}")
    clear_written = [n for n in clear if per_target_22d[n]["count"] > 0]
    clear_unwritten = [n for n in clear if per_target_22d[n]["count"] == 0]

    blocked = sorted(n for n, v in unseen.items() if v["atoms_base_never_proposed_for_target"])
    elsewhere = sorted(n for n, v in unseen.items() if v["of_those_proposed_by_base_for_another_target"])

    out = {
        "_generated_by": "scripts/paper/derive.py",
        "_inputs": [ASTRAL, P22D, P23A],
        "pairs": {
            "threshold_points": THRESHOLD_POINTS,
            "rule": "robot (pred_best_purity) minus textbook (trad_best_purity), rounded to whole points; "
                    "clear >= +10, worse <= -10, similar otherwise; written = P_22D_1 count > 0",
            "n": len(targets),
            "clear": len(clear),
            "worse": len(worse),
            "similar": len(similar),
            "clear_written": len(clear_written),
            "clear_unwritten": len(clear_unwritten),
            "targets": {
                "clear": sorted(clear),
                "worse": sorted(worse),
                "similar": sorted(similar),
                "clear_written": sorted(clear_written),
                "clear_unwritten": sorted(clear_unwritten),
            },
        },
        "blocked": {
            "rule": "p23a astral_unseen_sets.per_target: n = non-empty atoms_base_never_proposed_for_target; "
                    "elsewhere = non-empty of_those_proposed_by_base_for_another_target",
            "n": len(blocked),
            "elsewhere": len(elsewhere),
            "targets": {"n": blocked, "elsewhere": elsewhere},
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for k in ("clear", "worse", "similar", "clear_written", "clear_unwritten"):
        print(f"pairs.{k} = {out['pairs'][k]}")
    print(f"blocked.n = {out['blocked']['n']}")
    print(f"blocked.elsewhere = {out['blocked']['elsewhere']}")


if __name__ == "__main__":
    main()
