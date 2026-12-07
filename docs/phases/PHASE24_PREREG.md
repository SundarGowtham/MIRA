# Phase 24 pre-registration: the judges on the Precursor Genome (Path A)

*Written 2026-12-07, after Stage 0 and Gate G24 and before any judge has seen a
Precursor Genome item. The commit that adds this file is the proof of order.
Argument-object node: `X_A` ("Path A: pair judges on Precursor Genome").
Spec: `misc/PHASE24_INSTRUCTIONS.md` Part 2. Last MIRA phase.*

## 0. Why this is run now, and why it is not a repeat

The Phase 15 Task 6 Precursor Genome check (`X_p15pg`) was cancelled on
2026-09-24 **before any data was downloaded**, with no reason recorded. The
argument object flags `X_A` as "re-proposed after cancel". It is not a repeat:
no Precursor Genome file had been opened by this project before 2026-12-07.
It is picked up now because it is the only untouched lab-truth dataset that
can test `C_nojudge` (ARROWS³ finding 27 vs. the finding 34 tie-stratum
result) on new chemistry, and it gives the world-model paper its first
dataset (Stage 2).

## 1. Data (Stage 0, item 1–2)

| | |
|---|---|
| Release | Walters, McDermott, Rendy, Fei, Persson, Ceder, *The Precursor Genome: A Pairwise Reaction Dataset for Solid-State Synthesis*, arXiv 2607.09903v1 (10 Jul 2026) |
| Location | `github.com/lauren-walters/precursor-genome`, commit `78cb026aa6c9b53aa0ec26ea5611d523bc3c320a` (only commit); local copy `data/precursor_genome/` (gitignored) |
| Ledger | `ledger_precursor_genome.json`, sha256 `f8b8aabb5b8718ad912075b9aa10373a5e81659b496348f14c926e432eb42dac` |
| Licence | **CC BY 4.0** (repo `LICENSE`; the paper and Zenodo record 10.5281/zenodo.21285546 say the same). Research use and redistribution with attribution are allowed. |
| Raw scans / pkls | Zenodo 21285546 (7.6 GB). Not needed: phase weights are in the ledger. Not downloaded. |

**Schema.** 1,035 samples = every unordered pair of 46 precursors (C(46,2)), each
run **once** (no replicate syntheses). Per sample: two `precursors` (formula, CAS,
`melting_point_c`), `target_stoichiometry` (1:1 metal cations, e.g.
`Ag2O-2Al(HO)3`), `reaction_energy_ev_per_atom` (paper's DFT value, all 1,035
non-null), `synthesis` (`heating_temperature` °C, measured thermocouple profile,
masses, furnace), `outcome` (`reaction_category` ∈ unreacted / transformed /
partially_reacted / completely_reacted, and `phases`: refined CIF phase name +
weight **fraction**), XRD scans with Rietveld refinement cases (Rwp, expert
quality score 1–3).

- **Temperature**: one dwell per pair, set by the Tammann rule
  T = 100·⌊⅔·min(T_m)/100⌋, range 200–1100 °C (decomposition T replaces T_m
  where relevant). The ledger value matches every scan filename (363/363).
  53 samples have no temperature.
- **Hold**: 1 h (paper protocol; every scan filename says `60min`). The
  ledger's `heating_time` field (60 or 240) does not match the filenames and
  is not used.
- **Atmosphere**: not stated. Box furnaces; powders dispensed in air; no
  flowing gas mentioned → treated as air.
- **Products**: Rietveld weight fractions of named phases (433 distinct reduced
  formulas). The paper gives **no repeat noise** for phase fractions.

**Counts.** 1,035 reactions; 46 unique precursors; 433 unique refined product
formulas; **255** reactions involve a carbonate (Li₂CO₃, Na₂CO₃, K₂CO₃, CaCO₃,
SrCO₃, BaCO₃; FeC₂O₄ is an oxalate and not counted); **0** involve a bare
alkali oxide (none is in the precursor list; Li enters as Li₂CO₃ or LiOH).

## 2. The comparison unit (Stage 0, item 3) — frozen

Script: `research/phase24/stage0_inventory.py` → `results/phase24/stage0_inventory.json`,
`results/phase24/stage0_comparisons.jsonl`.

- **Usable sample**: no physical failure, temperature present, ≥1 refined phase,
  active refinement expert quality 1 or 2 (the authors discourage quality 3 in
  quantitative use). 941/1,035 usable (excluded: 53 no T, 26 physical failure,
  14 no phases, 1 no quality score).
- **Cation set** of a pair: elements of both precursors minus {O, H, C, N}.
- **Product phase X**: a refined phase (pymatgen reduced formula; polymorphs
  pooled) whose non-{O,H,C,N} element set **equals** the pair's cation set
  (≥2 elements) and which is not a precursor formula.
- **Product-matched comparison**: two usable samples with the same cation set,
  for each X refined (>0) in at least one sample of that set. Pairs that share a
  cation set differ only in the *source* of an element (e.g. Li₂CO₃ vs LiOH,
  MnO vs Mn₃O₄ vs Mn₂O₃ vs MnO₂), which is exactly the precursor-choice question.
- **Outcome**: candidate (a), the weight fraction of X (0 if X is not refined).
- **Decisive**: |Δ fraction| ≥ **0.05** (5 wt%). The paper gives no repeat
  noise; 5 wt% is the ARROWS³ primary threshold used in Phases 15 and 17.
- **Comparable conditions**: the spec asks for a *matched temperature*. Every
  pair is run at its own Tammann temperature, so matched-T comparisons are rare.

| arm | definition | comparisons | decisive | product phases | cation sets | carbonate-tied decisive |
|---|---|---|---|---|---|---|
| **PRIMARY: matched T** | same dwell T | 194 | **86** | **61** | 35 | **77** |
| SECONDARY: Tammann-normalized | each pair at its own Tammann T | 722 | 345 | 120 | 75 | 305 |

Largest share of decisive items from one product: 3.5% (primary), 7.8% (secondary).

**Temperature confound (Stage 0 outcome data, seen before any judge).** In the
secondary arm, among the 259 decisive comparisons whose temperatures differ, the
**hotter** recipe wins 223 (86%). The secondary arm therefore mostly measures
dwell temperature, not precursor choice, and a judge that simply prefers higher
T would score well there. This is why matched T is primary, and why a
descriptive "hotter" rule is reported next to every secondary number.

## 3. Gate G24 — result

| criterion | bar | primary (matched T) | secondary |
|---|---|---|---|
| decisive comparisons | ≥150 | **86 — FAIL** | 345 |
| product phases | ≥15 | 61 — pass | 120 |
| licence allows research use | — | CC BY 4.0 — pass | |
| adapter needs no judge-code edits | — | pass (§4) | |
| carbonate-tied decisive (P-24-4 testable) | ≥40 | 77 — pass | 305 |

**G24 fails on the count criterion under the spec's own outcome definition (a).**
The secondary definition passes the count but is temperature-confounded (§2).
The spec says to stop and report; the user instructed on 2026-12-07 to proceed
without waiting ("do not wait for my replies. Just go for it"). Phase 24
therefore proceeds with the gate failure on record and these consequences,
fixed now:

1. Verdicts are taken from the **primary (matched-T) arm**. The secondary arm's
   verdicts are computed by the same code and reported as secondary only.
2. **Power rule for "does not lie entirely above 0" predictions (P-24-1,
   P-24-3).** With n≈86, a wide CI makes these hold by default. A HOLDS is
   called **informative** only if every judge's CI upper bound is ≤ +0.10
   (it excludes a 10-point advantage); otherwise it is reported as
   "HOLDS (uninformative: underpowered)".
3. In the primary arm only 9 decisive items are carbonate-untied, so the
   carbonate rule abstains (0.5) on ~90% of items. P-24-1 on this dataset is
   therefore close to "does any judge beat chance", a weaker contrast than
   finding 27's. This is stated now so it is not discovered later.

## 4. Adapter (Stage 0, item 4)

`research/phase24/adapter.py`, a pure input mapping into the existing
`validator.PredictedRoute` (the dataclass Phase 15's ARROWS³ pipeline built).
No judge code is imported or changed by it. Recipe:
`{target: X, precursors: [A, B], amounts: as-run molar ratio, conditions: {T, t: 1 h, atmosphere: air}}`.

| judge needs | data has | filled by |
|---|---|---|
| target formula | refined phase X | reduced formula of X (may be non-stoichiometric, e.g. `Mn11.84Fe20.16O48`) |
| precursor amounts | `target_stoichiometry` (1:1 cations) | as-run molar ratio, **not** rebalanced to X |
| atmosphere | not stated | `air` |
| hold time | protocol 1 h | 1.0 h |
| operation sequence | ethanol slurry, dry, heat | one HeatingOperation (as Phase 15) |
| ranker `lit_T`, `lit_n_ops` | none | None (as Phase 15/17) |

Five worked examples: `results/phase24/stage0_adapter_examples.json`, e.g.
`LiMn2O4`: {Li₂CO₃ 1, MnO 2, 400 °C, 1 h, air} vs {Li₂CO₃ 3, Mn₃O₄ 2, 400 °C, 1 h, air}
— observed 0.0 vs 0.736 wt fraction. The others: Li₁.₅Co₁.₅O₆ (CoO+Li₂CO₃ vs
CoO+LiOH), FeBi₂₅O₃₉ (Bi₂O₃+Fe₃O₄ vs Bi₂O₃+Fe₂O₃), Ag₁₂P₄.₀₃₂O₁₅.₉₃₆
(Ag₂O+(NH₄)₂HPO₄ vs Ag₂O+NH₄H₂PO₄), BaMoO₄ (BaCO₃+MoO₃ vs BaO₂+MoO₃). Judge
coverage on non-stoichiometric targets is unknown until Stage 1 and is reported.

## 5. Judges and rules (Stage 1) — frozen

Script: `research/phase24/stage1_score.py` (committed with this file; refuses to
run unless this file is committed; refuses to overwrite outputs). Run once with
`PYTHONHASHSEED=0`.

- **checker**: 5-channel RUN3 validator vote, `gdpo_vote_and_channels` (Phase 15/17's R2).
- **ranker**: ranker v2 score difference, `Ranker(..., validator_version=2)`.
- **comparator**: `comparator_rule`, scales `misc/comparator_scales_v2.json`, c3_fraction 0.17.
  For all three, a side that fails a gate or raises loses; both → not covered.
- **Carbonate rule**: prefer the pair without a carbonate; tie → 0.5.
- **Thermodynamic rule**: prefer the more negative `reaction_energy_ev_per_atom`
  — the paper's own published DFT value (MP energies, Bartel Gibbs descriptor at
  the Tammann temperature). Note: it is the pair's reaction energy at its
  nominal mixture composition, not specifically toward X. Tie → 0.5.
- **Published model**: the paper releases no onset-temperature model or
  predictions → **Tammann's rule**: prefer the lower mean precursor melting point
  (`melting_point_c`, paper Table 1). Tie → 0.5.
- **Hotter** (descriptive, no prediction): prefer the higher dwell T. Always a
  tie in the primary arm.

Agreement: picks the side with the larger X fraction → 1; tie → 0.5; wrong → 0.
Coverage = share of items a judge returns a vote for. **95% CIs: cluster
bootstrap over product phases, 10,000 resamples, seed 20261207.** Paired
judge − rule differences use the items the judge covers, within each resample.
Reported per arm, for all / carbonate-tied / carbonate-untied, and per product phase.

## 6. Predictions (verbatim from the spec)

- **P-24-1 (C_nojudge replicates on new lab data).** For each of the three judges, the CI on (judge agreement − carbonate-rule agreement) does not lie entirely above 0. *Holds* if this is true for all three. *Fails* if any judge's CI lies entirely above 0. That judge is then named as beating the rule.
- **P-24-2 (physics carries signal).** The thermodynamic rule's agreement CI lies entirely above 0.5.
- **P-24-3 (no judge beats physics).** For each judge, the CI on (judge − thermodynamic rule) does not lie entirely above 0. Holds if this is true for all three.
- **P-24-4 (resolves finding 27 vs finding 34).** In the carbonate-tied stratum, the checker's agreement CI lies entirely above 0.5. *Holds:* finding 34's stratum result replicates on new data, and the paper says "no judge beats the rule overall; the checker carries signal the rule cannot see". *Fails:* finding 34 is specific to the earlier data, and the paper drops it as a positive.

## 7. What each outcome means for the paper (fixed before running)

- **P-24-1 holds (informative)**: `C_nojudge` replicates on a second, independent
  robot-lab dataset. Holds but uninformative: no new support either way;
  the paper says the Precursor Genome is too small at matched temperature to
  test it (supports `C_data_limit`). Fails: the named judge beats the rule on
  new lab data; `C_nojudge` is weakened and the paper reports it.
- **P-24-2 holds**: published DFT reaction energies rank precursor choices
  above chance on lab data. Fails: physics at this resolution does not either.
- **P-24-3 holds and P-24-2 holds**: the paper's last line is "physics knows
  something our language-model judges do not" (the bridge to the world-model
  paper). P-24-3 holds, P-24-2 fails: neither judges nor physics rank these
  pairs. P-24-3 fails: a judge adds to physics; named.
- **P-24-4**: as stated in the prediction. Holds → reversal `C_nojudge`
  (R_F27 vs R_F34c) is resolved toward "checker carries tie-stratum signal".
  Fails → resolved toward R_F27; finding 34's positive is dropped.
- Any secondary-arm result that differs from the primary is reported, tagged
  temperature-confounded, and does not change a verdict.

## 8. Stage 2 ([E], data only)

`results/phase24/transitions.jsonl`: one record per reaction
`{state: precursors with amounts, action: {T, t, atmosphere}, next_state: phases with fractions, source, license}`
+ `results/phase24/README.md`. No model is fitted.

## 9. Not in scope

No training. No new judges. No threshold retuning on this data. No ASTRAL reruns.
After Phase 24 reports, MIRA freezes.
