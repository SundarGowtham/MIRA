# Phase 24 results: the judges on the Precursor Genome (Path A)

*2026-12-07. Prereg: `docs/phases/PHASE24_PREREG.md`, commit `2bc9bd4`
(22:50 UTC). It was committed before any judge saw a Precursor Genome item.
Stage 1 ran once on CPU with `PYTHONHASHSEED=0`. Script:
`research/phase24/stage1_score.py`. Outputs: `results/phase24/stage1_scores.json`
and `stage1_items.jsonl`. Log: `run_logs/phase24_stage1.log`. Argument node: `X_A`.*

## Headline

**Gate G24 failed on its count criterion.** At matched temperature there were
86 decisive comparisons; the bar was 150. Phase 24 ran anyway, on the user's
instruction. The primary-arm verdicts are therefore underpowered. With that
caveat:

- **No judge beats a coin flip at matched temperature.** Checker 0.547, ranker
  0.471, comparator 0.527. Every CI includes 0.5.
- **The published physics does not beat chance either.** The thermo rule
  scored 0.529, and Tammann's rule 0.605 with CI [0.494, 0.714].
- **Finding 34's tie-stratum positive does not replicate.** The checker scored
  0.513 on 77 carbonate-tied items. P-24-4 fails.
- **The secondary arm is confounded by temperature.** There, all three judges
  "beat" both rules. But they lose to "prefer the hotter recipe" (0.771), and
  they pick the hotter recipe 75–79% of the time.

## Verdicts (primary arm: matched temperature, n = 86 decisive, 61 product phases)

| prediction | verdict | numbers |
|---|---|---|
| **P-24-1** no judge's CI on (judge − carbonate rule) lies entirely above 0 | **HOLDS (uninformative: underpowered)** | checker +0.029 [−0.063, +0.117]; ranker −0.047 [−0.135, +0.045]; comparator +0.020 [−0.095, +0.139] (n=74). The prereg's informativeness bar needs every upper bound ≤ +0.10; checker and comparator exceed it. |
| **P-24-2** thermo rule's CI lies entirely above 0.5 | **FAILS** | 0.529 [0.430, 0.627], n=86 |
| **P-24-3** no judge's CI on (judge − thermo rule) lies entirely above 0 | **HOLDS (uninformative: underpowered)** | checker +0.017 [−0.140, +0.161]; ranker −0.058 [−0.214, +0.088]; comparator −0.034 [−0.178, +0.117] |
| **P-24-4** checker's CI in the carbonate-tied stratum lies entirely above 0.5 | **FAILS** | 0.513 [0.413, 0.611], n=77 |

P-24-4 was testable: 77 tied items against a bar of 40. None of the four is
UNTESTABLE.

**What the prereg (§7) says these mean.**
- P-24-1 held but is uninformative. Matched T leaves too little of the
  Precursor Genome to test `C_nojudge`. This supports `C_data_limit` and adds
  nothing new to `C_nojudge` either way.
- P-24-2 failed and P-24-3 held. Neither the judges nor the physics rank these
  pairs. **The planned last line, "physics knows something our language-model
  judges do not", is not licensed by this phase.**
- P-24-4 failed. Finding 34's tie-stratum positive is specific to the ARROWS³
  YBCO data, and the paper drops it as a positive.

## Agreement, n, CI, coverage

CIs are 95% cluster bootstraps over product phases (10,000 resamples, seed
20261207). A tie scores 0.5. Coverage is the share of decisive items a judge
returned a vote for.

**Primary: matched T**

| | all (n=86) | carbonate-tied (n=77) | carbonate-untied (n=9) | coverage |
|---|---|---|---|---|
| checker | 0.547 [0.449, 0.640] | 0.513 [0.413, 0.611] | 0.833 [0.625, 1.0] | 86/86 |
| ranker | 0.471 [0.375, 0.566] | 0.461 [0.364, 0.559] | 0.556 [0.143, 0.900] | 86/86 |
| comparator | 0.527 [0.405, 0.648] (n=74) | 0.522 [0.391, 0.651] (n=67) | 0.571 [0.0, 1.0] (n=7) | 74/86 (12 both-gate-fail) |
| carbonate rule | 0.517 [0.475, 0.561] | 0.5 (abstains) | 0.667 [0.25, 1.0] | 86/86 |
| thermo rule (paper ΔE) | 0.529 [0.430, 0.627] | 0.539 [0.432, 0.645] | 0.444 [0.143, 0.727] | 86/86 |
| Tammann rule | 0.605 [0.494, 0.714] | 0.597 [0.487, 0.709] | 0.667 [0.25, 1.0] | 86/86 |

Paired differences on all 86 items, against Tammann's rule: checker −0.058
[−0.235, +0.113], ranker −0.134 [−0.286, +0.018], comparator −0.068
[−0.218, +0.083]. On the 9 carbonate-untied items the checker scores 0.833.
That is n=9, and not a finding.

**Secondary: Tammann-normalized, each pair at its own T. Temperature-confounded; changes no verdict.**

| | all (n=345, 120 products) | carbonate-tied (n=305) | carbonate-untied (n=40) |
|---|---|---|---|
| checker | 0.619 [0.549, 0.680] | 0.634 [0.566, 0.693] | 0.500 [0.338, 0.691] |
| ranker | 0.623 [0.558, 0.687] | 0.630 [0.562, 0.699] | 0.575 [0.409, 0.708] |
| comparator | 0.644 [0.567, 0.712] (n=330) | 0.679 [0.601, 0.742] (n=294) | 0.361 [0.211, 0.545] (n=36) |
| carbonate rule | 0.474 [0.444, 0.501] | 0.5 | 0.275 [0.111, 0.500] |
| thermo rule | 0.419 [0.361, 0.479] | 0.421 [0.362, 0.487] | 0.400 [0.261, 0.535] |
| Tammann rule | 0.270 [0.210, 0.341] | 0.252 [0.194, 0.325] | 0.400 [0.237, 0.590] |
| *hotter (descriptive)* | *0.771 [0.713, 0.818]* | *0.772 [0.711, 0.823]* | *0.763 [0.581, 0.888]* |

Here the secondary-arm verdicts would read as follows. P-24-1 fails, with all
three judges beating the carbonate rule: checker +0.145 [+0.079, +0.204],
ranker +0.149 [+0.078, +0.219], comparator +0.171 [+0.101, +0.231]. P-24-2
fails. P-24-3 fails, with all three judges beating the thermo rule. P-24-4
holds (0.634 [0.566, 0.693]).

Every judge is significantly worse than "hotter": checker −0.152
[−0.218, −0.086], ranker −0.148 [−0.216, −0.073], comparator −0.135
[−0.198, −0.074].

**[E] Why the judges look good in this arm.** Take the decisive items where
temperatures differ and the judge does not tie. The checker picks the hotter
recipe 132/168 times (79%), the ranker 186/246 (76%) and the comparator
188/251 (75%). Their secondary-arm advantage over the rules is therefore
mostly a preference for higher T. This is the temperature hack from findings
6, 9 and 16, now seen on external data. It happens to point the right way on
a dataset whose dwell temperatures were set too low by design.

The thermo and Tammann rules fall *below* 0.5 here. That follows from the
design: a lower melting point sets a lower Tammann dwell, and a lower dwell
gives less product. They are mechanically anti-correlated with this outcome.

## Per product phase (primary arm)

Each cell is mean agreement over that product's decisive items. "—" means the
judge covered no item for that product. The secondary arm's 120-row table is in
`results/phase24/stage1_scores.json` → `arms.secondary_tammann_normalized.per_product`.

| product X | n | checker | ranker | comparator | carbonate | thermo | Tammann |
|---|---|---|---|---|---|---|---|
| Mn0.648Ag3.352 | 3 | 1.00 | 0.50 | — | 0.50 | 0.67 | 0.33 |
| Mn1.2Ag2.8 | 3 | 0.67 | 0.50 | — | 0.50 | 0.33 | 0.67 |
| BaPHO4 | 3 | 0.83 | 0.67 | 0.67 | 0.83 | 0.67 | 1.00 |
| Mn11.84Fe20.16O48 | 3 | 0.50 | 0.33 | 0.67 | 0.50 | 0.33 | 0.67 |
| MnFeO3 | 3 | 0.67 | 0.67 | 0.33 | 0.50 | 0.67 | 0.33 |
| Li11.52P4N0.56O14.92 | 3 | 1.00 | 0.83 | 0.67 | 0.83 | 0.67 | 0.67 |
| Li3PO4 | 3 | 0.50 | 0.17 | 0.00 | 0.17 | 0.67 | 0.00 |
| K2.836P4H12.56N1.14O16 | 2 | 1.00 | 0.50 | — | 0.75 | 0.25 | 1.00 |
| K3.76P4N0.24O16 | 2 | 0.50 | 0.50 | — | 0.75 | 0.25 | 1.00 |
| Li10.66656Mn13.33344O32 | 2 | 1.00 | 1.00 | 0.00 | 0.50 | 0.50 | 0.00 |
| Li7.008Mn4.38O12 | 2 | 0.00 | 0.25 | 1.00 | 0.50 | 1.00 | 1.00 |
| LiMn2O4 | 2 | 0.25 | 0.50 | 1.00 | 0.50 | 0.00 | 0.50 |
| LiPO3 | 2 | 0.50 | 0.25 | 0.50 | 0.25 | 0.00 | 0.50 |
| Na0.364Mn1O2.544 | 2 | 1.00 | 1.00 | 0.00 | 0.50 | 0.50 | 0.00 |
| Na0.58Mn2O5.3812 | 2 | 0.25 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| Na1.122Mn1.8O4 | 2 | 0.25 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| Na1.4Mn2O4 | 2 | 1.00 | 1.00 | 0.00 | 0.50 | 0.50 | 0.00 |
| Na2Mn3O7 | 2 | 0.50 | 0.50 | 0.50 | 0.50 | 0.00 | 0.50 |
| FeBi25O39 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Fe(CoO2)2 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| Li1.5Co1.5O6 | 1 | 0.50 | 0.50 | — | 0.50 | 0.00 | 0.00 |
| Ag12P4.032O15.936 | 1 | 0.50 | 0.50 | — | 0.50 | 0.00 | 1.00 |
| Ag3PO4 | 1 | 0.50 | 0.50 | 1.00 | 0.50 | 1.00 | 0.00 |
| AlPO4 | 1 | 0.50 | 0.50 | 1.00 | 0.50 | 0.00 | 1.00 |
| BiPO4 | 1 | 0.50 | 0.50 | 1.00 | 0.50 | 1.00 | 0.00 |
| MnMoO4 | 1 | 0.50 | 0.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| P2Pb3O8 | 1 | 1.00 | 1.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| P3Pb5O13 | 1 | 0.50 | 0.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| Na2PHO4 | 1 | 0.00 | 0.50 | 0.00 | 0.50 | 1.00 | 0.00 |
| Cr4.5Fe7.5O18 | 1 | 0.50 | 0.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| GaFeO3 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| Li3.996Fe20.004O32 | 1 | 0.50 | 1.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| Mn2CuO4 | 1 | 1.00 | 1.00 | 1.00 | 0.50 | 0.00 | 1.00 |
| Mg(FeO2)2 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 0.00 | 0.00 |
| Mg12.4Fe12.8O32 | 1 | 0.50 | 0.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Mg3.96Fe0.04O4 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Mg3.988Fe0.012O4 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 0.00 | 0.00 |
| Ga2P3H12(NO4)3 | 1 | 0.50 | 1.00 | 1.00 | 0.50 | 0.00 | 1.00 |
| Nb2.06Fe1.9O8 | 1 | 0.50 | 0.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Fe11.4Sn0.6O18 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| Sr3Fe2O7 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Sr8Fe8O23 | 1 | 0.50 | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Ti3.968Fe8.032O20 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| Ti4.32Fe7.68O20 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| Fe2WO6 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| FeWO4 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| Zn(FeO2)2 | 1 | 0.00 | 0.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| Zn1.99Fe0.01O2 | 1 | 1.00 | 0.00 | 1.00 | 0.50 | 0.00 | 0.00 |
| Zn1.9Fe0.1O2 | 1 | 0.00 | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| K0.46Mn2O5.552 | 1 | 0.00 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| K0.5Mn2O4.8 | 1 | 0.00 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| K0.81Mn3O7.62 | 1 | 0.00 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| Li2.332V12O29.96 | 1 | 1.00 | 1.00 | 0.00 | 0.50 | 0.00 | 0.00 |
| LiV3O8 | 1 | 0.00 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| LiVO3 | 1 | 0.50 | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| MnNb2O6 | 1 | 0.50 | 0.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| SrMnO3 | 1 | 0.00 | 0.50 | 1.00 | 0.50 | 0.50 | 1.00 |
| V3.84Mo0.16O10 | 1 | 0.00 | 0.00 | 0.00 | 0.50 | 0.00 | 1.00 |
| Sr2P2O7 | 1 | 1.00 | 1.00 | 1.00 | 0.50 | 0.00 | 1.00 |
| Zn4P4H15N3O17 | 1 | 0.00 | 0.00 | 1.00 | 0.50 | 1.00 | 0.00 |
| ZnPH4NO4 | 1 | 0.50 | 1.00 | 0.00 | 0.50 | 0.00 | 1.00 |

## Notes and limits

- **[E] Checker vote balance.** In the primary arm the checker voted for side
  A 46 times, side B 12 times and tied 28. Side A is the lower sample id. The
  validator scores each recipe on its own, so this is a property of the item
  order, not a position bias in the judge. It is recorded, not interpreted.
- **Single run per pair, no stated noise.** The 5 wt% decisiveness threshold is
  borrowed from ARROWS³. It is not this dataset's measured repeat noise.
- **The thermo rule uses the paper's per-pair reaction energy.** That value is
  computed at the nominal mixture composition, not toward X. Its failure here
  is a failure of that quantity. It is not a test of an X-specific driving force.
- **Product identity is the refined CIF composition.** Doped or
  non-stoichiometric refinements count as separate X (e.g. `Zn1.99Fe0.01O2` and
  `Zn1.9Fe0.1O2`). This was fixed in Stage 0 before any scoring.

## Stage 2 ([E], data only)

`results/phase24/transitions.jsonl` holds 1,035 records with
{state, action, next_state, flags, source, license}. Of these, 981 have T and
994 have refined phases. Expert quality is 1 for 685, 2 for 320, 3 for 10, and
missing for 20. 655 are clean (quality 1, T and phases present, no physical
failure). Schema, counts and the CC BY 4.0 attribution are in
`results/phase24/README.md`. Script: `research/phase24/stage2_export.py`.
Nothing was fitted.

## For the paper

- `C_nojudge`: the Precursor Genome is consistent with it. No judge beats the
  carbonate rule, or chance, at matched T. The test is underpowered and is not
  a second independent confirmation. Where the data has power (the secondary
  arm), the judges' apparent wins come from temperature preference, not from
  precursor chemistry.
- Finding 34's tie-stratum positive is dropped. The checker reads 0.513 on 77
  new carbonate-tied items.
- "Physics knows something our judges do not" is **not** supported. At matched
  T, the published DFT reaction energies rank precursor choices at chance
  (0.529).
- `C_data_limit` gains support. A 1,035-reaction robot dataset yields only 86
  decisive like-for-like comparisons, because each pair is run once, at a
  pair-specific temperature.
