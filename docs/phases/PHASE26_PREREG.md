# Phase 26 preregistration: what RL did on the compounds it trained on

*Written 2026-12-23, before any prediction was computed. CPU only: no training, no sampling, no GPU. Uses rollouts already saved during the RL runs. Source: misc/ROLLOUT.md, Part 2, copied verbatim below.*

**Why.** Every "RL adds nothing" result was measured on compounds RL never trained on (0 of the 35 ASTRAL compounds and 3 of the 40 held-out ones are among its 114 training compounds). The equation in the paper describes the compounds that were rewarded. This check tests it there.

Code: `research/phase26_rollouts.py`. Outputs: `results/phase26/` (new files only). Every JSON records the prereg commit; anything decided after it is tagged [E].

### Data
`runs/<run>/generations.jsonl` for four runs that share `data/rl_run3/rl3_train.jsonl`:

| run | reward | started from |
|---|---|---|
| Phase 12, beta 0 | checker | old RS-SFT |
| E1 | ranker | old RS-SFT |
| E1-full | ranker | clean RS-SFT |
| 22C-1 | ranker + novelty bonus | clean RS-SFT |

Training rollouts only. Exclude the probe-evaluation records. A recipe is the set of ingredients after `precset_of`. A visit is one group of 8 answers for one compound.

### Stage 0: counts (report, then stop)
Per run: rollouts found (expected 4,800), compounds, visits per compound (expected about 5.3), parse rate, compounds with at least 4 visits. **Gate:** continue only for runs with at least 4,000 training rollouts and at least 60 compounds with 4 or more visits.

### Predictions
Two primary runs: **E1-full** and **22C-1** (clean start). The other two are reported the same way as secondary.

- **P-26-1 (RL adds no recipes where it trained).** For each compound, split its visits into the first half and the second half. Count the recipes in the second half that are absent from the first. Null: shuffle the order of that compound's visits, 10,000 times. The summed count does **not** exceed the 97.5th percentile of the null, in both primary runs.
- **P-26-2 (the equation holds where it applies).** For each compound and each recipe seen in the first half, take x = its mean total advantage in the first half (recomputed as TRL does, as in `phase19_block0_inventory.py`) and y = the change in its log share from first half to second, with 0.5 added to every count. Fit one slope with a fixed effect per compound; bootstrap over compounds, 10,000 draws. Prediction: slope above 0, with the 95% interval excluding 0, in both primary runs.
- Subtract regression to the mean: compute the same slope under the visit shuffle and report observed minus shuffled mean. P-26-2 is judged on that difference.

### Measurements, no prediction
- For recipes first seen in visit 2 or later: their share in later visits against the shuffle. This asks whether RL lifts a newcomer once it has been sampled.
- New recipes by third of training, per run.

### How to read it
| outcome | what the paper says |
|---|---|
| both hold | On the compounds it trained on, RL moved weight toward rewarded recipes and added none beyond chance. The equation explains the result. |
| 1 fails | RL did add recipes where it trained. The paper says so, and the RL section becomes "gains did not carry over to new compounds." |
| 2 fails | The equation stays as an idealized picture only. The paper does not say it explains our RL runs. |
| gate fails | No new claim. The RL section keeps the "unseen compounds, small runs" wording. |

Record the prereg commit in the JSON. Tag anything decided after it [E].