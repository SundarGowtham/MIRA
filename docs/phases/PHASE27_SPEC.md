# Phase 27 spec: does thinking push the model back to the textbook?

Copied verbatim from `misc/PHASE27_INSTRUCTIONS.md` Part 2 (written 2026-12-26 from the chat; updated 2026-12-27 after Gate S27 to add P-27A-5 and the matching outcome rows, and the 27B clipping/answer-budget rule). Inference only. No training.


### Question

Q9 (new): does thinking push the model back to the textbook answer?

25A scored ingredients with thinking off. 22D counted answers with thinking on. A post-hoc comparison of the two [E] showed a higher carbonate share with thinking on for 12 of 14 phosphates, but the two were measured in different ways. 27A is the matched version.

### Why this is not a repeat

- 25A scored one slot with thinking off. It never sampled whole recipes that way.
- 22D sampled with thinking on only.
- The engine classes 27A as `first` on Q9 and `tight?` on Q8 (same data, new method). Not a circle.
- The engine will flag 27A as re-proposing X_xfer (23C). That match is on question and dataset only. 23C was cancelled because it needed training; 27A trains nothing. Record this in the node's `note`.

### Rules

- CLAUDE.md applies. New files only: code in `research/phase27_*.py` and `data_curation/phase27_sample.py`, raw output in `data/novelty/phase27/`, results in `results/phase27/`, docs in `docs/phases/`.
- Import the 22D code. Do not edit `phase22_*`, `phase23_*` or `phase25_*`.
- Run in tmux in the `mira-vllm` env. Resume-safe. One GPU job at a time.
- Every number carries its n. Anything not predicted below is tagged [E]. A failed prediction is reported as failed.

---

### 27C. Does the model favor the missing ingredient, or keep whatever it is offered? (CPU, [E], first)

No new sampling. The engine classes a fresh decoy run as a **circle**, because 25C already offered thousands of other ingredients. Read the stored 25C children, arms (e) and (f).

From the committed totals in `p25c.json`, chat computed these keep rates (offered ingredient appears in the child's recipe):

| arm | missing ingredient offered | any other ingredient offered |
|---|---|---|
| (e) | 196/239 = 0.820 | 5,421/6,481 = 0.836 |
| (f) | 193/241 = 0.801 | 5,244/6,479 = 0.809 |

1. Reproduce the table from the raw children. If it does not match, stop and report.
2. Repeat it within the 17 blocked compounds only, paired by compound, with a 95% cluster-bootstrap CI over compounds.
3. Among those 17, compare validity when the missing ingredient was kept against when another was kept.
4. Report how many of the "other" offers were already in either parent, and repeat step 2 without them.

Reading: if the two rates match, 25C shows the model follows an offer. It does not show the model recognizes the right ingredient. Say so in the results doc and add the result to the object as evidence bearing on `C_assoc`, with a `note`. Propose the edge weight and let the user confirm it.

---

### 27A. Thinking on vs off (GPU, sampling)

**Model and settings.** Base Qwen3-8B, bf16, vLLM, `TASK_PROMPT`, T 0.9, top-p 0.95, 8,192 max new tokens, 35 ASTRAL compounds. Same in both arms. The only difference is `enable_thinking`.

| arm | samples per compound | seed base |
|---|---|---|
| ON | 128, fresh | 2701 |
| OFF | 1,024 | 2702 |

`seed_for` packs the child index into 100 slots per generation, so check that no two requests share a seed.

Why ON is fresh: the 18 "never written" compounds were chosen using the stored ON samples, so any other sample looks better on them. The stored 22D samples are used only as a check on the fresh ON arm.

**Definitions (fixed now).**
- **Textbook ingredients of a compound:** those in ASTRAL's `traditional` set and not in its `predicted` set, dropping any made only of C, H, O, N, P and B (ammonium phosphates, B2O3, H3BO3). All 35 compounds have at least one.
- **Textbook share:** the share of parsed answers that contain all of that compound's textbook ingredients. Normalize formulas as in 25A.
- **Robot share:** the share of parsed answers whose set is exactly the `predicted` set.
- **Effect:** textbook share ON minus OFF, one number per compound.
- **CIs:** 95%, cluster bootstrap over compounds, 10,000 draws, seed 20261227.
- **Hint compounds (14):** the blocked compounds missing LiPO3 or KPO3. The hint came from these.
- **Clear winners (13), robot recipe at least 10 points purer:** BaLiBO3, Li3Pr2(BO3)3, LiGeBO4, Li3Sc2(PO4)3, KMgPO4, K3Bi2(PO4)3, K2Zr(PO4)2, K3Al2(PO4)3, KNiPO4, K3Fe2(PO4)3, Na2Al2B2O7, LiNbWO6, LiZnBO3.

**Predictions.**
- **P-27A-1 (main).** Across the 35 compounds, the mean effect is at least +0.05 and its CI is above 0.
- **P-27A-2 (holds away from the hint).** On the 21 compounds that are not hint compounds, the mean effect is above 0 and its CI is above 0.
- **P-27A-3 (not just sharpening).** Among compounds whose OFF textbook share is below 0.50, the mean effect is above 0 and its CI is above 0. If thinking only sharpened the model's favorite answer, these would fall. Untestable if fewer than 8 compounds qualify.
- **P-27A-4 (it costs the better answer).** On the 13 clear winners, mean robot share is higher OFF than ON, and the CI on the difference is above 0.

- **P-27A-5 (not just sloppier answers; added after Gate S27, before the prereg commit).** Repeat P-27A-1 using only answers whose every ingredient is recognized: used at least once in the 17.6k literature recipes (`build_precursor_frequency`), or part of any ASTRAL set, and not H2O, O2, N2 or CO2. The mean effect is at least +0.05 and its CI is above 0. Drop a compound with fewer than 20 such answers in either arm and report which. Reason: the gate's OFF answers included H2O as an ingredient. A sloppier OFF arm would lower its textbook share and fake the effect.

**Measurements.** Per compound and per arm:
- parse rate, validity, clipped share, median output tokens;
- number of distinct recipes and exp(entropy), at 128 samples in both arms;
- recipes recovered out of 35, on the first 128 OFF samples against the 128 ON samples;
- of the 18 never-written recipes, how many appear in 1,024 OFF samples. Print the selection caveat beside it;
- P-27A-1 again, counting unparsed answers as not textbook;
- share of OFF answers with prose before the JSON. Thinking can leak into the visible answer;
- fresh ON textbook share against the stored 22D share.

**Gate S27 (stop and report).** 4 compounds (LiZnPO4, KNiPO4, BaLiBO3, Li3Fe2(PO4)3), 16 samples per arm, gate-only seeds, kept out of the main run. Report:
- OFF renders exactly as `EMPTY_THINK` in `phase25_tf.py`, and ON as in 22D;
- parse rate is at least 0.70 in both arms;
- share of OFF answers with prose before the JSON;
- three full OFF answers, for reading by eye;
- projected wall time.

Do not report textbook or robot shares at the gate.

**Expected time.** 25C ran 13,440 thinking-on answers in about 22 hours, so the ON arm (4,480) should take roughly 7 hours. The gate measures OFF.

**What each outcome means.**

| result | what the paper does |
|---|---|
| 1, 2, 3 and 5 hold | thinking pulls toward the textbook; go to 27B |
| 1, 2, 3, 4 and 5 hold | "thinking hides the better answer" becomes the headline |
| 1 holds, 5 fails | thinking-off answers are just sloppier; not a headline |
| 1 holds, 2 fails | limited to the phosphates; not a headline |
| 1 holds, 3 fails | thinking sharpens; say that and no more |
| 1 fails | drop the question. Use the fallback: where does the better recipe get lost, and what brings it back? |

Stop after 27A and report.

---

### 27B. Is it the content of the thoughts, or just the extra tokens? (GPU, only if P-27A-1, 2, 3 and 5 hold and the user says go)

Third arm, FILLER: the think block is filled with "Let me think. " repeated to the token length of a fresh ON trace for the same compound, one to one, 128 per compound, seed base 2703. The model then writes its answer. Everything else is as in 27A.

If an ON sample was cut off while still thinking, skip its FILLER partner and leave both out of P-27B-1. Report the count per compound. The filler goes in as input, not output. The answer gets at most 2,048 new tokens, or less if the context limit requires it; report any answers clipped. *(Added 2026-12-27 by the user, before the prereg commit.)*

- **P-27B-1.** Mean textbook share is higher ON than FILLER, and the CI on the difference is above 0.

If it holds, the content of the thoughts does it. If it fails and FILLER sits near ON, extra tokens are enough.

---

### Argument object

Add before running: question `Q9`; claim `C_think` (candidate: "With thinking on, the model writes the textbook ingredient more often than with thinking off"); methods `M_toggle`, `M_filler`; experiments `X_27A` and `X_27B` (planned) and `X_27C`. 27A and 27B ask Q9 and Q8 and use D_ASTRAL and D_INT. After each block, add its results, rebuild, and report the flags.

### Not in this phase

- A fresh decoy run (circle; 27C answers it).
- Steering (lowest swing of the options scored; revisit after 27A).
- Qwen3-32B, and the RL and SFT models. These come next if 27A holds.
- Training.
