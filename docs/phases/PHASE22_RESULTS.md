# Phase 22 results

Pre-registration: `docs/phases/PHASE22_PREREG.md`, saved unedited from `misc/PHASE22_INSTRUCTIONS.md` Part 2 on 2026-11-26 (blob `96b1c041`). Every analysis script waits until that blob is committed before it computes a P-22 number, and every results JSON records `prereg_commit`. Anything decided after that commit is labeled **[E]**. RL = on-policy GDPO; SFT = supervised training on a fixed set.

---

## 2026-11-26: Stage 0 (inventory, gates, estimates)

Code: `research/phase22_common.py`, `research/phase22_prompts.py` (the fixed mutation prompt, saved before generation), `data_curation/phase22_search.py` (22A, floor, 22D), `research/phase22_gate_s.py`, `research/phase22_stage0.py`, `research/phase22_verifier.py` (22B features, V1, V2, the V3 sandbox), `data_curation/phase22_eureka.py` (V3), `core/novelty.py` (22C-1's added channel; hooked into `experiments/grpo.py` behind `--novelty-bonus`), `scripts/run_gdpo_e1_novelty.sh` (a copy of `run_gdpo_e1.sh` with that one flag), `data_curation/phase22_c1_sampling.py`, `research/phase22_analysis.py`, `scripts/run_phase22_chain.sh` + `scripts/phase22_stages/`. Outputs: `results/phase22/stage0.json`, `gate_s.json`, `e1_training_targets.json`.

**Inventory:** every input exists: Base, the E1 adapters (old and full), `sft-rssft-full`, `sft-corpus-full`, both 232-sample references for Base and `sft-rssft-full`, ASTRAL, ARROWS3, `data/sft_v3`, Kononova. E1's training targets: `data/rl_run3/rl3_train.jsonl`, 1,200 rows over 114 unique targets (sha256 `6cd90e65…`), listed in `e1_training_targets.json`.

**Finding 34's 0.523** (the spec says "finding 32"; the number is finding 34): ranker v2 agreement 0.523, 95% CI [0.444, 0.601], on n = 1,112 YBCO tie-stratum pairs (`results/phase17/rf_information_bound.json`). The file carries its own CI, so no [E] bootstrap was needed.

**Tie-stratum pair counts** (carbonate set = finding 34's `CARBONATES`; ARROWS3 pairs: same temperature, |Δ wt%| ≥ 5):

| split | test pairs | status |
|---|---|---|
| primary: train ARROWS3 (2,059 pairs), test ASTRAL tie | **0** | **P-22B-1 untestable** (< 30) |
| secondary: train ASTRAL (35), test ARROWS3 tie | 1,203 (YBCO 1,112, LTOPO 48, NTMO 43) | testable |
| secondary: leave-one-target-out within ASTRAL | 35 (1 per fold) | — |

ASTRAL has 0 tie pairs because every traditional route uses a carbonate precursor and no predicted route does. The same fact makes P-22D-2's ASTRAL half untestable. No ARROWS3 target is in Base's reference, so its ARROWS3 half is also expected to be untestable.

**Gate S: PASS.** One child generation on 4 targets (2 ASTRAL, 2 held-out): 32/32 children parsed (bar 0.70), 32/32 valid, median 5,319 completion tokens, median 1,756 prompt tokens, 0 clipped. Generation 0 parse rate 63/64.

**GPU estimates** (Gate S timing 678 calls/h; 700 used, the batch runs faster):

| stage | calls | GPU h |
|---|---|---|
| 22A search (generation 0 shared, arms F and R) | 10,800 | 15.4 |
| 22A floor | 6,000 | 8.6 |
| 22D (1,024 per ASTRAL target; ≤ 60 h, so 1,024 kept) | 35,840 | 51.2 |
| 22B V3 (two searches of 160 programs) | 320 | ~1.5 |
| 22C-1 RL (from E1-full's measured run) | — | ~121 |
| 22C-1 sampling | 7,200 | 10.3 |
| 22C-2 | runs only if P-22B-1 passes (it cannot: untestable) | — |

**Implementation choices the spec leaves open, fixed before generation:**
- Validity = every ranker v2 gate passes with `validator_version=2`, the gate E1 trained under.
- 22A generation 0 is shared by arms F and R, so the arms differ only in parent selection.
- Tournament size 2. Fitness of a recipe = its best ranker score.
- Each request gets its own vLLM seed, derived from the spec's seed base (2201 generation 0, 2202 children, 2203 floor, 2204 22D, 2205 V3).
- New-recipe share is computed over parsed samples; the parse rate is reported separately.
- V3 runs one program search per training set (ARROWS3, ASTRAL).
- The level classification ("Phase 21's definitions") is not computed: no Phase 21 file exists in the repo.

---

## 2026-11-27: 22A (Base as a search operator)

Prereg committed at `611e12d` (blob `96b1c041`, matches the saved spec). Source: `results/phase22/p22a.json`. Budget per target: 80 calls in each arm (16 shared generation-0 samples + 8 generations × 8 children); floor = 80 independent Base samples per target (6,000 calls, parse 0.986).

**P-22A-1: HOLDS.** New-recipe share, 22A-F minus the floor, held-out targets: **+7.2 points**, 95% CI [+4.5, +10.2], n = 40 targets (F 9.2% vs floor 2.0%). ASTRAL (not registered): +9.7 points, CI [+6.3, +13.3].

**P-22A-2: HOLDS.** 22A-F's n32 set (children of generations 5–8) hits 9/35 ASTRAL rule-picked routes vs Base's 7/35; exact McNemar 4 vs 2, p = 0.69. Search adds recipes without a detectable change in hits.

**Measurements (not registered as predictions):**

| | F (tournament on ranker) | R (uniform parents) |
|---|---|---|
| new-recipe share − floor, held-out | +7.2 [+4.5, +10.2] | +11.3 [+7.4, +15.3] |
| new-recipe share − floor, ASTRAL | +9.7 [+6.3, +13.3] | +11.3 [+8.0, +14.7] |
| ASTRAL n32 hits | 9/35 (McNemar vs Base p = 0.69) | 10/35 (p = 0.38) |
| mean ranker fitness of valid children, gen 0 → 8 | 0.421 → 0.472 | 0.421 → 0.461 |
| children that copy a parent's recipe | 77.9% | 77.8% |
| distinct new (target, recipe) pairs | 178 | 214 |
| new recipes found in neither `data/sft_v3` nor Kononova | 177/178 | 212/214 |

- The ranker-guided arm raises ranker fitness slightly more than random parent choice, but finds fewer new recipes than it on both target sets; the registered comparison is F vs the floor, so F vs R is descriptive only.
- About 78% of children reproduce a parent's precursor set exactly in both arms: most of the operator's output is copying, and the gain over the floor comes from the remaining ~22%.
- Level classification (structural / compositional / transformational): not computed, no Phase 21 definitions file exists.

---

## 2026-11-28: 22D (Base at n = 1,024 on ASTRAL)

Source: `results/phase22/p22d.json`. 1,024 Base samples per ASTRAL target (35,840 in all; 36.9 GPU h, under the 51 h estimate); parse rate 97.3–100% per target.

**P-22D-1: DOES NOT HOLD.** 17/35 ASTRAL-picked sets appear at least once in 1,024 samples; the bar was 18. For the 18 unseen sets the rule-of-three upper bound on Base's per-sample rate is ≈ 0.003 each.

Where the misses are (measurement, not registered):
- 14 of the 18 unseen sets are phosphates whose ASTRAL route uses an alkali metaphosphate: 7/7 LiPO3 targets and 7/9 KPO3 targets have count 0 (KTiPO5 and KTa2PO8 were seen once each; KLi(PO3)2, which needs both, 13 times). Base writes H3PO4, ammonium phosphates, Li3PO4/K3PO4 or FePO4 instead. Metaphosphates do appear in its reasoning (e.g. KPO3 in 141 KNiPO4 reasoning traces) and occasionally in a three-precursor answer, but rarely as the two-precursor ASTRAL set.
- The other 4 unseen sets: Li3Pr2(BO3)3 (Pr6O11 + LiBO2), Li2TiSiO5 and Li2TiGeO5 (Li2TiO3 + an oxide), KNbWO6 (KNbO3 + WO3). For Li2TiSiO5, Li2TiO3 appears in 306 of 1,024 answers, always as a listed competing phase, never as a precursor (checked by hand, so the zero is not a parsing artifact).
- Every ASTRAL borate route built on LiBO2 or NaBO2 is seen except Li3Pr2(BO3)3: Base's support covers the borate half of ASTRAL and almost none of the metaphosphate half.

**P-22D-2: UNTESTABLE** on both halves, as Stage 0 expected: ASTRAL has 0 tie-stratum pairs, and no ARROWS3 target is in Base's 232-sample reference.

**Measurements:**
- Richness: distinct recipes per target, 1,024 samples vs Base's 232: median Good–Turing unseen mass 0.008 vs 0.022. More sampling keeps finding a few new recipes, but the tail is thin.
- 22A's new ASTRAL recipes that also appear somewhere in these 1,024 samples: F 29/97 (30%), R 45/106 (42%). The other 70% (F) and 58% (R) are outside Base's 1,024-sample support for that target, so search reaches recipes sampling alone does not reach at 13× the budget.

---

## 2026-11-28: 22B (learned and program verifiers)

Sources: `results/phase22/p22b.json`, `runs/phase22/v3_selected_{arrows3,astral}.json`, `data/novelty/phase22/v3_programs_*.jsonl`; [E] `results/phase22/e_v3_astral_none_coerced.json`. Pairs: ARROWS3 2,059 (tie stratum 1,203), ASTRAL 35 (tie stratum 0).

**P-22B-1: UNTESTABLE.** The primary test split (ASTRAL tie stratum) has 0 pairs. **22C-2 is skipped**, per its own rule.

**Secondary split (registered as a measurement): train on ASTRAL's 35 pairs, test on ARROWS3's 1,203 tie-stratum pairs.**

| verifier | agreement | 95% CI | minus ranker [CI] |
|---|---|---|---|
| V1 (logistic) | 0.510 | [0.425, 0.593] | −0.008 [−0.100, +0.083] |
| V2 (gradient boosting) | 0.490 | [0.393, 0.592] | −0.027 [−0.185, +0.140] |
| V3 (selected program) | 0.500 | [0.500, 0.500] | −0.017 [−0.091, +0.061] |
| ranker v2 | 0.517 | [0.439, 0.591] | — |
| carbonate-free rule | 0.500 (no signal by construction in the tie stratum) | | |

Nothing clears chance or the ranker. The ranker's 0.517 on all three ARROWS3 targets matches finding 34's 0.523 on YBCO alone. Leave-one-target-out within ASTRAL (35 one-pair folds): V1 0.400, V2 0.514, ranker 0.429, all with CIs spanning 0.15–0.79. [E] Dropping the two precursor-count features (finding 23's confound) changes nothing: V1 0.496, V2 0.488.

**V3's ASTRAL search was degenerate.** `rk_temperature_economy` is None on every ASTRAL record (ungradeable there, finding 19). 120/129 programs that compiled used `f.get(k, 0.0) * w`, which raises on a None value, and the harness scores an exception as a tie. So every program read 0.5 on training, the top-4 feedback carried no signal, and the selected program raised on all 35 training pairs. **[E] re-score** of the same 129 programs with None → 0.0: none exceeds 0.5 on the 35 training pairs (median 0.457, max 0.5). The selected program then ties every test pair (agreement 0.500, no exceptions), so it acts as a constant. This is a null, not only a crash: no LLM-written program beats a coin flip on ASTRAL's own pairs.

**V3's ARROWS3 search ran cleanly** (143/160 programs ran; 142 of them never raised): training agreement rose 0.570 → 0.603 over 10 rounds. It has no test split, because its registered test is the empty ASTRAL tie stratum, so its 0.603 is a training number only and is not a result.

---

## 2026-12-03: 22C-1 (RL paid to explore) and the closing summary

Run: `runs/gdpo-qlora-gdpo-e1-novelty-rssft-full`, GDPO from `sft-rssft-full/final`, 300 steps (2026-11-28 18:02 → 2026-12-03 12:47 UTC, ~114.7 h). Training args differ from E1-full's (`gdpo-qlora-gdpo-e1-ranker-rssft-full`) only by the added novelty channel's reward weight (checked on the saved `training_args.bin`); same data (`rl3_train`, sha `6cd90e65…`), same LoRA, 0 completions at the 8,192 cap in the sampled logs. Source: `results/phase22/p22c1.json`; sampling `data/novelty/phase22/` (n32 × 75 targets × 3 checkpoints, parse 99.5–99.6%).

**P-22C-1 (the thesis prediction): HOLDS.** At step 300 the held-out new-recipe rate against `sft-rssft-full`'s floor is **10.1%** [5.2, 14.8]; the floor is **16.1%** [9.8, 22.1]. It does not exceed the floor; the point estimate sits below it.

**P-22C-2: HOLDS.** ASTRAL hits at step 300: **11/35** vs `sft-rssft-full`'s 6/35; exact McNemar 6 vs 1, p = 0.125. (This P-22C-2 is the 22C-1 hits test; the 22C-2 run and its P-22C-3 did not run, because P-22B-1 is untestable.)

**Measurements:**

New-recipe rate next to E1-full's at the same checkpoint (floor: held-out 16.1% [9.8, 22.1], ASTRAL 8.6% [4.3, 13.1]):

| | step 100 | step 200 | step 300 |
|---|---|---|---|
| 22C-1, held-out | 9.9 [5.3, 14.6] | 12.6 [4.9, 21.2] | 10.1 [5.2, 14.8] |
| E1-full, held-out | 6.0 [2.4, 9.6] | 9.3 [4.3, 13.9] | 14.7 [7.6, 20.5] |
| 22C-1, ASTRAL | 7.9 [4.0, 12.3] | 12.0 [8.2, 16.1] | 10.6 [6.5, 14.8] |
| E1-full, ASTRAL | 9.8 [5.3, 14.0] | 9.9 [5.7, 14.1] | 10.8 [6.8, 14.8] |

- No checkpoint of either run clears the floor on either target set; every interval overlaps E1-full's. The novelty channel did not change the new-recipe rate measurably.
- The channel stayed live, so this is not a dead-reward null: the share of training groups with nonzero novelty-channel variance rose over training (steps 1–100: 0.58, 101–200: 0.72, 201–300: 0.76; probe-eval step keys excluded). Its logged mean fell from 0.62 (step 25) to ~0.26 (step 200) as recipes were re-counted.
- Validity rate 0.819 at every checkpoint; parse 99.5%.
- Distinct new (target, recipe) pairs vs `sft-rssft-full`'s reference: 27 / 38 / 31 at steps 100 / 200 / 300; 24/27, 37/38 and 31/31 appear in neither `data/sft_v3` nor Kononova. (The JSON's `definition` string for these tiers says "vs Base's reference", a copy-paste label; the key and computation use `sft-rssft-full`'s reference.)
- Alkali-source share at step 300 (per alkali choice, n = 1,182): carbonate 65.4%, bare oxide 19.8%, other 14.8%.
- Level classification: not computed (no Phase 21 definitions file).

### Registered summary

| prediction | result |
|---|---|
| P-22A-1 (search beats the floor, held-out) | **holds** |
| P-22A-2 (search's hits = Base's) | **holds** |
| P-22B-1 (a verifier beats chance and the ranker on ASTRAL tie pairs) | **untestable** (0 test pairs) |
| P-22D-1 (≥ 18/35 ASTRAL sets in Base's 1,024 samples) | **does not hold** (17/35) |
| P-22D-2 (Base frequency as a verifier) | **untestable** |
| P-22C-1 (RL + novelty does not beat the floor, held-out) | **holds** |
| P-22C-2 (22C-1's hits = `sft-rssft-full`'s) | **holds** |
| P-22C-3 | not run (22C-2 is conditional on P-22B-1) |

### What this does to the Phase 20 headline

Phase 20's headline is that new support has to come from outside the policy's own on-policy loop: SFT on outside data adds recipes, RL does not. **P-22A-1 holding** adds a second route that needs no outside data: support can come from search, with Base as the mutation operator and a fitness-guided population. It adds ~7 points of new recipes over the floor, most of them outside Base's own 1,024-sample support, though random parent choice did as well as ranker-guided choice. **P-22C-1 holding** means paying on-policy RL directly for unseen recipes did not change this: the bonus stayed live within groups to step 300 and the new-recipe rate stayed at or below `sft-rssft-full`'s floor, indistinguishable from E1-full. So the limit is in the on-policy update itself, not in the reward's lack of an exploration term; the search result says the difference is the explicit population and reseeding, not the reward. **P-22B-1 could not be tested** (ASTRAL has no tie-stratum pairs), and on the secondary split no verifier learned from 35 ASTRAL pairs beat chance or the ranker, so this phase gives no evidence that a lab-agreeing reward is learnable from the existing data. **P-22D-1 failing** (17/35, just under the bar) means the better-than-convention recipes are not reliably in Base's tail: the borate half of ASTRAL is, the metaphosphate half almost entirely is not. So for those targets the bottleneck is support, not only finding and ranking.
