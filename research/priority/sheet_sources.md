# Phase 25P sheet sources (private; not rater-facing)

Every MIRA number that appears on a sheet in `sheets/`, with the file that
supports it. Literature citations are copied from `docs/phases/PHASE25P_SPEC.md`
unchanged and are not sourced here. Key → ID mapping: `id_map.json`.

| number on sheet | candidate (sheet) | source | checked |
|---|---|---|---|
| 17 of 18 never-written ASTRAL sets blocked by one precursor | M1 (X12), Q8 (X13) | `docs/phases/PHASE23_RESULTS.md` §"ASTRAL's 18 Base-unseen sets" ("17/18 need an atom Base never proposed for that target in 1,024 samples"); CLAUDE.md finding 38 | yes |
| 15 of 17 written for other targets | M1, Q8 | same paragraph ("For 15 of the 17, Base does propose the missing atom for another target"); CLAUDE.md finding 38 | yes |
| element-filtered swap recovers 8/18 | M1, Q8 | `docs/phases/PHASE23_RESULTS.md` P-23B-1 (arm (c) recovers 8); `results/phase23/p23b.json`; finding 39 | yes |
| LLM mutation 1/18 | M1, Q8 | same, arm (a) "22A mutation prompt recovers 1, Li3Pr2(BO3)3" | yes |
| unfiltered 0/18 | M1, Q8 | `docs/phases/PHASE23_RESULTS.md` "(c) vs (d)": arm (d) recovers 0, McNemar p = 0.0078 | yes |
| "never-written" = absent from 1,024 Base samples per target (scope note) | M1, Q8 | `docs/phases/PHASE22_RESULTS.md` 22D (1,024 Base samples per ASTRAL target; 18 unseen sets); `results/phase22/p22d.json` | yes |
| 86 matched pairs | Q3 (X18) | `docs/phases/PHASE24_RESULTS.md` Headline + Verdicts ("86 decisive comparisons" at matched temperature, 61 product phases). The spec's word "pairs" = comparisons between two lab samples; the scope note says "decisive comparisons at matched temperature". | yes (wording clarified) |
| no evidence any beats chance | Q3 | `docs/phases/PHASE24_RESULTS.md` Headline: checker 0.547, ranker 0.471, comparator 0.527, thermo rule 0.529, Tammann 0.605 [0.494, 0.714]; every CI includes 0.5 | yes |
| "pick the hotter" 0.771 | Q3 | `docs/phases/PHASE24_RESULTS.md` secondary-arm table, *hotter* row, all n = 345: 0.771 [0.713, 0.818]. This is the **across-temperature (secondary) arm**, not the 86 matched comparisons (where "hotter" is always a tie). Scope note on the sheet says so. | yes (scope clarified) |
| 345 decisive comparisons (scope note) | Q3 | same table header "all (n=345, 120 products)" | yes |
| 63% combinations, 37% new atoms | C2 (X07) | `docs/phases/PHASE23_RESULTS.md` P-23A-1: 22A-F's 81 distinct new recipes on held-out targets, type 2 (new combination) 63.0% [43.5, 77.2], type 1 (new atom) 37.0% [22.8, 56.5]; finding 38. Measured in Phase 23A on Phase 22A's search output; the spec labels it "MIRA 22A". | yes |
| KPO3 in 141 traces | C3 (X09), C12 (X04, scope note) | `docs/phases/PHASE22_RESULTS.md` 22D: "KPO3 in 141 KNiPO4 reasoning traces" (Base, 1,024 samples) | yes |
| KPO3 never in the answer | C3, C12 | Checked directly in `results/phase22/_recipes_d1024_astral.json` (tracked): KNiPO4 has 1,011 parsed Base answers; KPO3 appears in none of them (atoms listed: NiO, K2CO3, H3PO4, K3PO4, ...). Caveat kept off the sheet but noted here: the Phase 22 text says metaphosphates appear "occasionally in a three-precursor answer" across targets in general; "never" holds for KNiPO4, the target the 141 traces belong to. The scope note restricts the claim to KNiPO4. | yes (scoped to KNiPO4) |
| 1,011 parsed answers (scope note) | C3 | `results/phase22/_recipes_d1024_astral.json`, `recipes["KNiPO4"]` has 1,011 entries | yes |
| corpus SFT hits 7/35 → 2/35 | C6 (X15) | `docs/phases/PHASE20_RESULTS.md` "ASTRAL rule-picked hits, n = 32, T 0.9 vLLM": Base 7/35 (6/22), Corpus SFT (full sequence, post-fix) 2/35 (2/22); `results/phase20/astral_hits_final.json` `by_model.base.exact_full = 7/35`, `by_model.sft_corpus_full.exact_full = 2/35`. Both post-fix, same temperature and backend. Phase 20 findings table: "16 (Corpus SFT destroys Base's hits) confirmed: full-sequence Corpus SFT 2/35 against Base 7/35". | yes, post-fix |
| 35 targets, 32 samples each (scope note) | C6 | same table, "n = 32" | yes |
| MIRA footer: 8-billion-parameter model; 35 ASTRAL targets | all sheets | CLAUDE.md "What this project is" (Qwen3-8B); findings 16, 18 (35 targets) | yes |
| Crowding counts, growth, institutions, titles | all sheets | `results/priority/openalex_counts.json` (fetched 2026-12-16T21:11:33Z) | generated |

## Spec text changes on the sheets

- **Q8**: the spec's evidence cell reads "MIRA 23A/23B as in M1". A neutral
  sheet cannot point to another candidate's key, so the sheet repeats M1's
  MIRA sentence verbatim (without M1's "Adjacent" literature list, which the
  Q8 cell does not cite).
- **Scope notes** ("Notes on the numbers") were added under the evidence on
  M1, Q8, Q3, C3, C6 and C12. They add no new claim; each restates the
  measurement behind a number already in the spec text (sources above).
- All other evidence text is verbatim from the spec.

## MIRA references without numbers (not checked further)

"MIRA 22D, 23A, 24" (Q0), "MIRA 20, 22A, 22C, 23" (Q2), "MIRA 20, 22C" (C1),
"MIRA 22D" (C4), "MIRA 24" (C5), "MIRA innovation matrix" (C7), "MIRA 23A"
(C11), "MIRA `argument/`" (C13). These name phase reports that exist
(`docs/phases/PHASE20_RESULTS.md`, `PHASE22_RESULTS.md`, `PHASE23_RESULTS.md`,
`PHASE24_RESULTS.md`, `argument/`). No file in the repo is named "innovation
matrix"; it is carried as the spec gives it.
