"""
research/phase24/adapter.py -- Phase 24 pure input adapter.

Maps one side of a Precursor Genome product-matched comparison (a row of
results/phase24/stage0_comparisons.jsonl) to the recipe the judges already
read. No judge code is imported or changed: the output is the same
`validator.PredictedRoute` dataclass the Phase 15 ARROWS3 pipeline built
(research/distributional/arrows_gate_scoring.py::build_route), plus the
1 h hold time.

What the data does not carry, and how it is filled:
  target        -> product phase X (reduced formula of the refined CIF phase).
  amounts       -> the as-run molar ratio from the ledger's
                   `target_stoichiometry` (1:1 metal cations by design), NOT
                   re-balanced to X. Judges see the mixture that was run.
  atmosphere    -> "air": box furnace, powders dispensed in air; the paper
                   names no flowing gas.
  hold time     -> 1.0 h: the paper's protocol and every scan filename say
                   60 min; the ledger's `heating_time` field (60 or 240)
                   does not match the filenames and is not used.
  operations    -> one HeatingOperation (ethanol slurry mixing and drying
                   are not represented, as in Phase 15).
  ranker lit_T / lit_n_ops -> None (no literature reference route).
"""
from __future__ import annotations

from validator import (PredictedConditions, PredictedOperation,
                       PredictedPrecursor, PredictedRoute)

ATMOSPHERE = "air"
HOLD_H = 1.0


def recipe_dict(row: dict, side: str) -> dict:
    return {
        "target": row["product"],
        "precursors": row[f"precursors_{side}"],
        "amounts": row[f"amounts_{side}"],
        "conditions": {"T": row[f"T_{side}"], "t_h": HOLD_H, "atmosphere": ATMOSPHERE},
    }


def to_route(recipe: dict) -> PredictedRoute:
    c = recipe["conditions"]
    return PredictedRoute(
        target_formula=recipe["target"],
        precursors=[PredictedPrecursor(p, float(a)) for p, a in zip(recipe["precursors"], recipe["amounts"])],
        operations=[PredictedOperation(
            type="HeatingOperation",
            conditions=PredictedConditions(heating_temperature=[float(c["T"])],
                                           heating_time=[c["t_h"]],
                                           heating_atmosphere=[c["atmosphere"]]))],
    )
