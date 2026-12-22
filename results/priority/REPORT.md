# Phase 25P Stage 2: question ranking (internal decision support)

inputs frozen 2026-12-21T21:53:11Z, before the ranking was viewed.

Not a MIRA finding (user decision 2026-12-16): no prereg or gate ceremony. Definitions follow `docs/phases/PHASE25P_PREREG.md` §3–4 except: crowding is the on-point-weighted v2 (`onpoint_crowding.json`), C12 and C13 have no crowding (Blue ocean from rater scores only), α < 0.667 is reported and the analysis continues, and the raters are the ones listed below.

## Raters

| rater | model string | final repeats | failed repeats | answered cells (of 216) | est. cost |
|---|---|---|---|---|---|
| Gowtham (human, one pass) | — | — | — | 134 | — |
| gemini | gemini-4-carbon | 54 | 0 | 216 | $2.16 |
| glm | z-ai/glm-5.3 | 54 | 0 | 216 | — |
| nemotron | nvidia/nemotron-3-ultra-550b-a55b | 54 | 0 | 212 | — |
| qwen32b | Qwen/Qwen3-32B-AWQ | 54 | 0 | 216 | — |

Gowtham's blanks are excluded (his Blue ocean column is mostly blank by choice; X16 is blank except one cell). Invalid cells: none. Model raters' per-cell value = mean of their non-null repeats. Gowtham is not blind to which questions are MIRA's own.

## Ranking, all raters (primary)

Highest b¹ among the 18 candidates with AEA ≥ 0.6: **X18 (Q3)**, b¹ = 0.262.

| rank by b¹ | id | key | b¹ (±SE) | a^h | E[rank] | S_I | S_B | S′_B | S_N | S_A | veto | AEA | AEA-e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | X18 | Q3 | 0.262 (±0.004) | 0.858 | 3.4 | 87 | 82 | 74 | 84 | 100 |  | 0.85 | 0.81 |
| 2 | X13 | Q8 | 0.181 (±0.004) | 0.779 | 4.8 | 80 | 97 | 95 | 76 | 88 |  | 0.77 | 0.66 |
| 3 | X01 | C8 | 0.161 (±0.004) | 0.794 | 4.5 | 78 | 100 | 93 | 89 | 79 |  | 0.81 | 0.75 |
| 4 | X15 | C6 | 0.142 (±0.003) | 0.784 | 4.7 | 75 | 92 | 96 | 71 | 97 |  | 0.77 | 0.67 |
| 5 | X05 | C4 | 0.123 (±0.003) | 0.839 | 3.7 | 87 | 93 | 83 | 79 | 94 |  | 0.79 | 0.69 |
| 6 | X10 | Q0 | 0.091 (±0.003) | 0.751 | 5.2 | 90 | 79 | 68 | 86 | 89 |  | 0.82 | 0.76 |
| 7 | X11 | C13 | 0.019 (±0.001) | 0.491 | 9.7 | 56 | 96 | 96 | 88 | 63 |  | 0.77 | 0.67 |
| 8 | X02 | C5 | 0.010 (±0.001) | 0.726 | 5.7 | 80 | 90 | 85 | 82 | 84 |  | 0.80 | 0.71 |
| 9 | X12 | M1 | 0.007 (±0.001) | 0.527 | 9.0 | 77 | 67 | 43 | 86 | 94 |  | 0.78 | 0.68 |
| 10 | X17 | C7 | 0.002 (±0.000) | 0.400 | 11.2 | 79 | 64 | 52 | 86 | 68 |  | 0.77 | 0.72 |
| 11 | X14 | C10 | 0.002 (±0.000) | 0.249 | 13.8 | 76 | 57 | 52 | 57 | 67 |  | 0.68 | 0.58 |
| 12 | X03 | C9 | 0.000 (±0.000) | 0.013 | 17.8 | 58 | 61 | 44 | 64 | 24 | yes | 0.67 | 0.55 |
| 13 | X04 | C12 | 0.000 (±0.000) | 0.382 | 11.5 | 46 | 85 | 85 | 66 | 88 |  | 0.71 | 0.64 |
| 14 | X06 | Q2 | 0.000 (±0.000) | 0.484 | 9.8 | 78 | 79 | 68 | 67 | 88 |  | 0.76 | 0.67 |
| 15 | X07 | C2 | 0.000 (±0.000) | 0.421 | 10.8 | 68 | 82 | 58 | 80 | 83 |  | 0.72 | 0.65 |
| 16 | X08 | C1 | 0.000 (±0.000) | 0.131 | 15.8 | 63 | 19 | 13 | 50 | 86 |  | 0.73 | 0.61 |
| 17 | X09 | C3 | 0.000 (±0.000) | 0.271 | 13.4 | 68 | 22 | 11 | 66 | 98 |  | 0.75 | 0.64 |
| 18 | X16 | C11 | 0.000 (±0.000) | 0.101 | 16.3 | 51 | 8 | 11 | 62 | 81 |  | 0.73 | 0.66 |

S = 100 × mean answer (blanks excluded); * = no answers, set to 50. S′_B = 0.5·S_B + 0.5·(100 − crowding percentile); C12, C13: S′_B = S_B. Veto: S′_A < 40. a^h = holistic acceptability. E[rank] = expected rank.

![b¹](b1.png)

## Ranking with Gowtham's ratings left out

Highest b¹ among the 18 candidates with AEA ≥ 0.6: **X05 (C4)**, b¹ = 0.298.

| rank by b¹ | id | key | b¹ (±SE) | a^h | E[rank] | S_I | S_B | S′_B | S_N | S_A | veto | AEA | AEA-e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | X05 | C4 | 0.298 (±0.005) | 0.865 | 3.3 | 92 | 93 | 83 | 78 | 97 |  | 0.83 | 0.76 |
| 2 | X01 | C8 | 0.188 (±0.004) | 0.835 | 3.8 | 76 | 100 | 93 | 90 | 86 |  | 0.85 | 0.81 |
| 3 | X15 | C6 | 0.183 (±0.004) | 0.830 | 3.9 | 75 | 92 | 96 | 79 | 96 |  | 0.81 | 0.74 |
| 4 | X13 | Q8 | 0.110 (±0.003) | 0.736 | 5.5 | 74 | 97 | 95 | 78 | 88 |  | 0.77 | 0.70 |
| 5 | X18 | Q3 | 0.100 (±0.003) | 0.808 | 4.3 | 83 | 82 | 74 | 85 | 100 |  | 0.85 | 0.84 |
| 6 | X10 | Q0 | 0.051 (±0.002) | 0.714 | 5.9 | 88 | 79 | 68 | 86 | 90 |  | 0.80 | 0.78 |
| 7 | X02 | C5 | 0.041 (±0.002) | 0.781 | 4.7 | 77 | 89 | 84 | 86 | 93 |  | 0.85 | 0.78 |
| 8 | X12 | M1 | 0.024 (±0.002) | 0.552 | 8.6 | 75 | 67 | 43 | 90 | 97 |  | 0.83 | 0.79 |
| 9 | X11 | C13 | 0.005 (±0.001) | 0.410 | 11.0 | 53 | 96 | 96 | 89 | 60 |  | 0.75 | 0.67 |
| 10 | X09 | C3 | 0.000 (±0.000) | 0.304 | 12.8 | 73 | 22 | 11 | 74 | 97 |  | 0.83 | 0.71 |
| 11 | X03 | C9 | 0.000 (±0.000) | 0.020 | 17.7 | 60 | 63 | 45 | 64 | 31 | yes | 0.69 | 0.61 |
| 12 | X04 | C12 | 0.000 (±0.000) | 0.444 | 10.4 | 53 | 88 | 88 | 74 | 85 |  | 0.75 | 0.68 |
| 13 | X06 | Q2 | 0.000 (±0.000) | 0.438 | 10.6 | 76 | 79 | 68 | 67 | 85 |  | 0.77 | 0.68 |
| 14 | X07 | C2 | 0.000 (±0.000) | 0.431 | 10.7 | 68 | 82 | 58 | 83 | 83 |  | 0.71 | 0.65 |
| 15 | X08 | C1 | 0.000 (±0.000) | 0.130 | 15.8 | 67 | 19 | 13 | 54 | 82 |  | 0.77 | 0.66 |
| 16 | X14 | C10 | 0.000 (±0.000) | 0.209 | 14.5 | 76 | 57 | 52 | 57 | 61 |  | 0.71 | 0.59 |
| 17 | X16 | C11 | 0.000 (±0.000) | 0.112 | 16.1 | 51 | 8 | 11 | 62 | 88 |  | 0.75 | 0.69 |
| 18 | X17 | C7 | 0.000 (±0.000) | 0.381 | 11.5 | 75 | 64 | 52 | 82 | 75 |  | 0.77 | 0.73 |

### How much Gowtham's answers move it

| id | key | b¹ all | b¹ without | Δb¹ | a^h all | a^h without | rank by a^h all | rank by a^h without |
|---|---|---|---|---|---|---|---|---|
| X18 | Q3 | 0.262 | 0.100 | +0.162 | 0.858 | 0.808 | 1 | 4 |
| X13 | Q8 | 0.181 | 0.110 | +0.071 | 0.779 | 0.736 | 5 | 6 |
| X01 | C8 | 0.161 | 0.188 | -0.027 | 0.794 | 0.835 | 3 | 2 |
| X15 | C6 | 0.142 | 0.183 | -0.041 | 0.784 | 0.830 | 4 | 3 |
| X05 | C4 | 0.123 | 0.298 | -0.175 | 0.839 | 0.865 | 2 | 1 |
| X10 | Q0 | 0.091 | 0.051 | +0.040 | 0.751 | 0.714 | 6 | 7 |
| X11 | C13 | 0.019 | 0.005 | +0.015 | 0.491 | 0.410 | 9 | 12 |
| X02 | C5 | 0.010 | 0.041 | -0.031 | 0.726 | 0.781 | 7 | 5 |
| X12 | M1 | 0.007 | 0.024 | -0.017 | 0.527 | 0.552 | 8 | 8 |
| X17 | C7 | 0.002 | 0.000 | +0.002 | 0.400 | 0.381 | 12 | 13 |
| X14 | C10 | 0.002 | 0.000 | +0.002 | 0.249 | 0.209 | 15 | 15 |
| X03 | C9 | 0.000 | 0.000 | +0.000 | 0.013 | 0.020 | 18 | 18 |
| X04 | C12 | 0.000 | 0.000 | +0.000 | 0.382 | 0.444 | 13 | 9 |
| X06 | Q2 | 0.000 | 0.000 | +0.000 | 0.484 | 0.438 | 10 | 10 |
| X07 | C2 | 0.000 | 0.000 | +0.000 | 0.421 | 0.431 | 11 | 11 |
| X08 | C1 | 0.000 | 0.000 | +0.000 | 0.131 | 0.130 | 16 | 16 |
| X09 | C3 | 0.000 | 0.000 | -0.000 | 0.271 | 0.304 | 14 | 14 |
| X16 | C11 | 0.000 | 0.000 | +0.000 | 0.101 | 0.112 | 17 | 17 |

Spearman ρ between the two a^h orderings: 0.955.

## Agreement

| criterion | α ordinal, all raters | α, model raters only | ≥ 0.667? |
|---|---|---|---|
| Importance | 0.432 | 0.653 | **no** (reported; analysis continued) |
| Blue ocean | 0.698 | 0.694 | yes |
| Innovation | 0.223 | 0.218 | **no** (reported; analysis continued) |
| Attack | 0.32 | 0.36 | **no** (reported; analysis continued) |

ICC(2,1) on S_ic, all raters: 0.29 (95% CI [0.17, 0.43], 52 of 72 cells with every rater); model raters only: 0.542.

## Central weights and confidence factors (all raters)

| id | key | w_I | w_B | w_N | w_A | confidence factor |
|---|---|---|---|---|---|---|
| X18 | Q3 | 0.25 | 0.11 | 0.25 | 0.39 | 0.703 |
| X13 | Q8 | 0.27 | 0.33 | 0.20 | 0.19 | 0.450 |
| X01 | C8 | 0.15 | 0.33 | 0.42 | 0.10 | 0.693 |
| X15 | C6 | 0.11 | 0.45 | 0.10 | 0.33 | 0.819 |
| X05 | C4 | 0.43 | 0.19 | 0.13 | 0.25 | 0.393 |
| X10 | Q0 | 0.46 | 0.10 | 0.32 | 0.11 | 0.441 |
| X11 | C13 | 0.04 | 0.47 | 0.39 | 0.10 | 0.139 |
| X02 | C5 | 0.17 | 0.15 | 0.44 | 0.24 | 0.070 |
| X12 | M1 | 0.15 | 0.03 | 0.56 | 0.26 | 0.135 |
| X17 | C7 | 0.20 | 0.04 | 0.73 | 0.03 | 0.113 |
| X14 | C10 | 0.12 | 0.07 | 0.56 | 0.26 | 0.010 |

## Sensitivity

Equal weights, point scores, veto applied: first place = X18 (Q3). Smallest single-score change that flips it: S′_I of X05 (C4) by +2.50 points → X05 (C4).

Crowding sensitivity (the prereg's raw-count crowding instead of v2), b¹ top 5: X10 (Q0) 0.414, X13 (Q8) 0.342, X18 (Q3) 0.117, X05 (C4) 0.080, X01 (C8) 0.019.

## Unlock value

Not computed: `research/priority/mira_question_map.html` has not been supplied, so the decision rule's tie-break is unavailable and ties are reported as ties.

## Predictions (from the superseded prereg; reported, not gating)

- **P-25P-1** (M1 has the highest b¹): **FAILS**. M1 b¹ = 0.007; highest = X18 (Q3) 0.262.
- **P-25P-2** (C1 ranks 10th–18th by a^h): **HOLDS**. C1 is 16th of 18 (a^h 0.131, b¹ 0.000, E[rank] 15.8).
- **P-25P-3** (α ≥ 0.667 on Attack and Importance; Innovation least reliable): **FAILS**. α_I 0.432, α_B 0.698, α_N 0.223, α_A 0.320 (Innovation is the lowest; Attack and Importance are below 0.667).

Sources: `results/priority/stage2.json`, `rater_calls_*.jsonl`, `inputs_frozen.json`, `research/priority/stage2.py`.
