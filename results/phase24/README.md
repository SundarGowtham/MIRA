# results/phase24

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

One record per reaction (1035 records):

```
{id, state: {precursors: [{formula, molar_amount, actual_mass_g}]},
  action: {T_C, t_h, atmosphere, ramp},
  next_state: {phases: [{phase, formula, weight_fraction}], reaction_category},
  flags: {expert_quality, physical_failure, has_temperature, has_phases},
  paper_reaction_energy_ev_per_atom, source, license}
```

- `molar_amount`: as-run ratio from the ledger's `target_stoichiometry` (1:1 metal cations).
- `T_C`: dwell temperature (Tammann rule, one per pair, 200-1100 C). `t_h` = 1 h hold and
  `atmosphere` = air are protocol values (the paper states a 1 h hold and air handling; no
  flowing gas). The ledger's `heating_time` field is not used (it disagrees with the scan filenames).
- `weight_fraction`: Rietveld (Dara/BGMN) weight fraction of the refined phase; `phase` is the CIF name.
- Counts: with temperature 981, with refined phases 994, physical
  failures 26; expert quality 1 / 2 / 3 / none: 685 /
  320 / 10 / 20; clean (quality 1, T and phases
  present, no physical failure): 655.
- No replicate syntheses; the paper states no phase-fraction noise. The authors advise using
  quality-1 refinements or weighting by quality and never silently mixing in quality 3.

## Source and licence

Walters, McDermott, Rendy, Fei, Persson, Ceder, *The Precursor Genome: A Pairwise Reaction Dataset
for Solid-State Synthesis*, arXiv 2607.09903 (2026). Data: github.com/lauren-walters/precursor-genome
(commit 78cb026aa6c9b53aa0ec26ea5611d523bc3c320a), ledger sha256 `f8b8aabb5b8718ad912075b9aa10373a5e81659b496348f14c926e432eb42dac`; raw scans at Zenodo 10.5281/zenodo.21285546.
Licence **CC BY 4.0**: redistribution and adaptation allowed with attribution. This export is an
adaptation (fields selected and renamed); attribute the original authors when reusing it.
