# Phase 26 results: what RL did on the compounds it trained on

Prereg: `docs/phases/PHASE26_PREREG.md`, commit e2f1b8c. CPU only: no training, no sampling, no GPU. Code: `research/phase26_rollouts.py`. Outputs: `results/phase26/stage0.json` (Stage 0) and `results/phase26/p26.json` (predictions and measurements).

## 2026-12-23: Stage 0

Each of the four runs passes the gate:

- 4,800 training rollouts each (steps 0–299).
- 113 of the 114 training compounds visited. Li0.5Ca0.5(Fe1.5Sn0.5)O4 is never visited.
- 5.31 visits per compound, with 72 compounds visited at least 4 times. All four runs follow the same visit schedule.
- Parse rate:

| run | parse rate |
|---|---|
| Phase 12 | 0.900 |
| E1 | 0.914 |
| E1-full | 0.958 |
| 22C-1 | 0.967 |

Each file also holds 360 probe-evaluation rows, which were excluded. Their 30 compounds are not training compounds. Phase 12's file has 544 more rollouts at steps 300–333, and these were not used.

## 2026-12-23: predictions

**Choices fixed after the prereg commit [E].** The prereg does not settle the following points. I fixed them before computing anything, and `p26.json` records them under `post_prereg_choices_E`:
- (a) Only steps 0–299 are used.
- (b) P-26-1, P-26-2 and measurement 1 use the 72 compounds with at least 4 visits (511 visits).
- (c) The first half is the first floor(n/2) visits, so an odd n puts the extra visit in the second half.
- (d) Unparsed answers are dropped from every count.
- (e) 22C-1's novelty channel is replayed from the rule in `core/novelty.py`.
- (f) The rebuilt advantages were checked against the advantages TRL logged (`completions/*.parquet`). All 96 logged training rows match in every run, with a maximum absolute difference of 5.4e-4 (E1-full) and a median of about 1e-7. 22C-1's replayed novelty values match to 1.5e-8. The other 96 logged rows per run are probe evaluations.
- (g) P-26-1 counts distinct recipes per compound.

Every null below uses 10,000 visit-order shuffles per compound (seed 20261223). Bootstrap intervals use 10,000 draws over compounds.

**P-26-1 HOLDS (both primary runs).** The statistic is the summed number of distinct recipes that appear in a compound's second half but not its first. P-26-1 predicts it does not exceed the null's 97.5th percentile.

| run | observed | null mean [2.5%, 97.5%] | P(null ≥ obs) | P(null ≤ obs) |
|---|---|---|---|---|
| **E1-full** | 83 | 98.2 [85, 112] | 0.987 | 0.017 |
| **22C-1** | 91 | 87.7 [75, 100] | 0.332 | 0.721 |
| Phase 12 (secondary) | 60 | 83.6 [71, 96] | 1.000 | <0.001 |
| E1 (secondary) | 65 | 85.8 [73, 99] | 0.9997 | <0.001 |

Three runs (E1-full, Phase 12, E1) add *fewer* new recipes in the second half than the shuffled order does: their later visits narrow onto recipes already written. 22C-1, the run paid a novelty bonus, sits at the null.

**P-26-2 HOLDS (both primary runs).** For each recipe seen in the first half, the slope is fitted of the change in log share (first half to second) on the recipe's mean first-half advantage, with a fixed effect per compound. Under the prereg, the verdict rests on the observed slope minus the mean slope under shuffled visit order, which removes regression to the mean.

| run | points | observed slope [95% CI] | shuffled mean | observed − shuffled [95% CI] | P(shuffle ≥ obs) |
|---|---|---|---|---|---|
| **E1-full** | 296 | 0.190 [0.083, 0.298] | 0.010 | **0.180 [0.096, 0.272]** | 0.0001 |
| **22C-1** | 271 | 0.261 [0.163, 0.364] | 0.064 | **0.197 [0.119, 0.282]** | <0.0001 |
| Phase 12 (secondary) | 281 | 0.218 [0.114, 0.328] | 0.063 | 0.156 [0.050, 0.262] | 0.0009 |
| E1 (secondary) | 287 | 0.161 [0.060, 0.280] | 0.025 | 0.136 [0.047, 0.241] | 0.0034 |

## Measurements (no prediction)

**1. Newcomers.** A newcomer is a recipe first written in visit 2 or later. The statistic is its share of the parsed answers in that compound's later visits, compared with the same quantity under shuffled order.

| run | newcomers | share in later visits | shuffle mean [2.5%, 97.5%] | P(shuffle ≥ obs) |
|---|---|---|---|---|
| E1-full | 169 | 0.033 | 0.039 [0.029, 0.051] | 0.86 |
| 22C-1 | 145 | 0.043 | 0.044 [0.033, 0.057] | 0.56 |
| Phase 12 | 146 | 0.061 | 0.058 [0.045, 0.076] | 0.30 |
| E1 | 154 | 0.065 | 0.050 [0.040, 0.064] | 0.019 |

In both primary runs, a recipe first sampled partway through training is not lifted beyond what visit order alone gives. The one exception is E1 (secondary), where the share is above the shuffle.

**2. New recipes by third of training** (all 113 compounds; a recipe counts as new the first time it appears for its compound in that run).

| run | steps 0–99 | steps 100–199 | steps 200–299 |
|---|---|---|---|
| E1-full | 300 (1.50 per visit) | 115 (0.57) | 78 (0.39) |
| 22C-1 | 284 (1.42) | 107 (0.54) | 87 (0.43) |
| Phase 12 | 291 (1.46) | 101 (0.51) | 68 (0.34) |
| E1 | 305 (1.52) | 94 (0.47) | 67 (0.34) |

Each third has 200 visits. Part of the drop is mechanical, since a recipe can be new for a compound only once. This measurement has no null.

## How to read it

Per the prereg's table, both predictions hold, so the paper's entry is the "both hold" row. On the compounds it trained on, RL moved weight toward recipes with higher advantage, by more than visit order explains. Measured against shuffled order, it added no new recipes. Three of the four runs added fewer than the shuffle, and the novelty-bonus run added the shuffle's number. A recipe sampled for the first time partway through training was not lifted, except in E1. The equation describes these runs on the compounds they were rewarded on.
