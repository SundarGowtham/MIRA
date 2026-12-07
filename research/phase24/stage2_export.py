#!/usr/bin/env python
"""
research/phase24/stage2_export.py -- Phase 24 Stage 2 [E]: world-model export.

Data only, no modeling. One record per Precursor Genome reaction:
  {state: precursors with amounts, action: {T, t, atmosphere},
   next_state: observed phases with weight fractions, source, license}
plus per-record quality flags so a consumer can apply the authors' advice
(prefer expert quality 1; never silently mix quality 3).

Outputs (new files only): results/phase24/transitions.jsonl, results/phase24/README.md
Usage (tmux): PYTHONPATH=. uv run python research/phase24/stage2_export.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from research.phase24.stage0_inventory import LEDGER, SOURCE, active_quality, parse_stoich  # noqa: E402

OUT = REPO / "results/phase24/transitions.jsonl"
README = REPO / "results/phase24/README.md"


def main():
    for p in (OUT, README):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    raw = LEDGER.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    samples = json.loads(raw)["samples"]
    cnt = Counter()
    with OUT.open("w") as f:
        for s in samples:
            precs = [p["formula"] for p in s["precursors"]]
            amts = parse_stoich(s, precs)
            syn = s.get("synthesis") or {}
            masses = {m["name"].removesuffix("_PG"): m.get("actual_mass") for m in (syn.get("precursor_actual_masses") or [])}
            out = s.get("outcome") or {}
            phases = [{"phase": ph["name"], "formula": ph["name"].split("_")[0],
                       "weight_fraction": ph["weight_percent"]} for ph in out.get("phases") or []]
            q = active_quality(s)
            rec = {
                "id": s["sample_id"],
                "state": {"precursors": [{"formula": p, "molar_amount": a, "actual_mass_g": masses.get(p)}
                                         for p, a in zip(precs, amts)]},
                "action": {"T_C": syn.get("heating_temperature"), "t_h": 1.0, "atmosphere": "air",
                           "ramp": "2 C/min to 300 C, 5 C/min to dwell, furnace cool"},
                "next_state": {"phases": phases, "reaction_category": out.get("reaction_category")},
                "flags": {"expert_quality": q, "physical_failure": (s.get("physical_failure") or {}).get("observation"),
                          "has_temperature": syn.get("heating_temperature") is not None,
                          "has_phases": bool(phases)},
                "paper_reaction_energy_ev_per_atom": s.get("reaction_energy_ev_per_atom"),
                "source": f"Precursor Genome, Walters et al., arXiv 2607.09903; {SOURCE['repo']}@{SOURCE['commit'][:7]}",
                "license": "CC BY 4.0",
            }
            f.write(json.dumps(rec) + "\n")
            cnt["records"] += 1
            cnt[f"quality_{q}"] += 1
            cnt["with_T"] += rec["flags"]["has_temperature"]
            cnt["with_phases"] += rec["flags"]["has_phases"]
            cnt["physical_failure"] += bool(rec["flags"]["physical_failure"])
            cnt["clean_q1_T_phases"] += (q == 1 and rec["flags"]["has_temperature"] and rec["flags"]["has_phases"]
                                         and not rec["flags"]["physical_failure"])
    README.write_text(f"""# results/phase24

Phase 24 (judges on the Precursor Genome). Prereg: `docs/phases/PHASE24_PREREG.md`;
results: `docs/phases/PHASE24_RESULTS.md`.

| file | what |
|---|---|
| `stage0_inventory.json` | Stage 0 counts and Gate G24 |
| `stage0_comparisons.jsonl` | every product-matched comparison (decisive flag, outcome, arm) |
| `stage0_adapter_examples.json` | five worked adapter examples |
| `stage1_scores.json` | Stage 1 agreements, CIs, per-product tables, verdicts |
| `stage1_items.jsonl` | Stage 1 per-item judge and rule votes |
| `transitions.jsonl` | Stage 2 [E] world-model export (below) |

## transitions.jsonl (Stage 2, data only, nothing fitted)

One record per reaction ({cnt['records']} records):

```
{{id, state: {{precursors: [{{formula, molar_amount, actual_mass_g}}]}},
  action: {{T_C, t_h, atmosphere, ramp}},
  next_state: {{phases: [{{phase, formula, weight_fraction}}], reaction_category}},
  flags: {{expert_quality, physical_failure, has_temperature, has_phases}},
  paper_reaction_energy_ev_per_atom, source, license}}
```

- `molar_amount`: as-run ratio from the ledger's `target_stoichiometry` (1:1 metal cations).
- `T_C`: dwell temperature (Tammann rule, one per pair, 200-1100 C). `t_h` = 1 h hold and
  `atmosphere` = air are protocol values (the paper states a 1 h hold and air handling; no
  flowing gas). The ledger's `heating_time` field is not used (it disagrees with the scan filenames).
- `weight_fraction`: Rietveld (Dara/BGMN) weight fraction of the refined phase; `phase` is the CIF name.
- Counts: with temperature {cnt['with_T']}, with refined phases {cnt['with_phases']}, physical
  failures {cnt['physical_failure']}; expert quality 1 / 2 / 3 / none: {cnt['quality_1']} /
  {cnt['quality_2']} / {cnt['quality_3']} / {cnt['quality_None']}; clean (quality 1, T and phases
  present, no physical failure): {cnt['clean_q1_T_phases']}.
- No replicate syntheses; the paper states no phase-fraction noise. The authors advise using
  quality-1 refinements or weighting by quality and never silently mixing in quality 3.

## Source and licence

Walters, McDermott, Rendy, Fei, Persson, Ceder, *The Precursor Genome: A Pairwise Reaction Dataset
for Solid-State Synthesis*, arXiv 2607.09903 (2026). Data: github.com/lauren-walters/precursor-genome
(commit {SOURCE['commit']}), ledger sha256 `{sha}`; raw scans at Zenodo 10.5281/zenodo.21285546.
Licence **CC BY 4.0**: redistribution and adaptation allowed with attribution. This export is an
adaptation (fields selected and renamed); attribute the original authors when reusing it.
""")
    print(dict(cnt))


if __name__ == "__main__":
    main()
