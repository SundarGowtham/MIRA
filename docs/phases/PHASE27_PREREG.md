# Phase 27 pre-registration: does thinking push the model back to the textbook?

Written 2026-12-27, before any 27A or 27B sample exists. P-27A-5 added the same day, after Gate S27 and before the commit (see the disclosure under the predictions). Spec: `docs/phases/PHASE27_SPEC.md`
(copied word for word from `misc/PHASE27_INSTRUCTIONS.md` Part 2). The spec governs; this
file repeats its predictions word for word and fixes the analysis details the spec leaves
open. Sampling only, Base Qwen3-8B, no training of any kind.

Question: **Q9**, "Does thinking push the model back to the textbook answer?" (argument
object; 27A and 27B also ask Q8). Candidate claim: **C_think**, "With thinking on, the
model writes the textbook ingredient more often than with thinking off".

27C (CPU, stored 25C data, [E]) ran before this prereg and is reported in
`docs/phases/PHASE27_RESULTS.md`. It has no predictions.

---

## 27A. Thinking on vs off

**Model and settings (from the spec).** Base Qwen3-8B, no adapter, bf16, vLLM, `TASK_PROMPT`
(`research/phase22_prompts.py`), T 0.9, top-p 0.95, 8,192 max new tokens, the 35 ASTRAL
compounds (`results/astral_validation_set.json`, file order). The only difference between
the arms is `enable_thinking` in the chat template.

| arm | samples per compound | seed base | total |
|---|---|---|---|
| ON | 128, fresh | 2701 | 4,480 |
| OFF | 1,024 | 2702 | 35,840 |

- **Rendering.** ON = `apply_chat_template(..., add_generation_prompt=True)`, as in 22D
  (`data_curation/phase22_search.py::Gen.run`). OFF = the same call with
  `enable_thinking=False`. The code asserts that this equals the ON rendering +
  `EMPTY_THINK` (`"<think>\n\n</think>\n\n"`, `research/phase25_tf.py`). The answer is
  generated after the empty think block.
- **Seeds.** Each request gets its own vLLM seed: `seed_for(base, t_idx, 0, 0) + k`, the
  22D rule, with `t_idx` the compound's ASTRAL index and `k` the sample index (k < 1,024 <
  10,000, so the per-compound blocks cannot overlap). Before generating, the code asserts
  that the ON, OFF and gate seeds (bases 2701, 2702, 2711, 2712) are pairwise distinct
  across all requests.
- **Code.** `data_curation/phase27_sample.py` (generation; imports 22D's `Gen`,
  `seed_for`, `read_rows`, `append_rows`, and does not edit them), then
  `research/phase27_analysis.py` (written after this prereg, before the main run is
  analyzed). Raw output: `data/novelty/phase27/{on,off}_astral.jsonl`. Resume-safe per
  compound. Run in tmux with the `mira-vllm` env. One GPU job at a time.

**Definitions (fixed in the spec).**
- **Textbook ingredients of a compound:** those in ASTRAL's `traditional` set and not in
  its `predicted` set, dropping any made only of C, H, O, N, P and B (ammonium phosphates,
  B2O3, H3BO3). All 35 compounds have at least one. *(Checked 2026-12-27: all 35 have at
  least one. 29 have exactly one, Li2CO3, K2CO3 or Na2CO3. Six have two: K3LiP2O7 and
  KLi(PO3)2 {K2CO3, Li2CO3}; Li2TiSiO5 and Li2TiGeO5 {Li2CO3, TiO2}; LiNbGeO5, LiNbWO6
  and KNbWO6 {A2CO3, Nb2O5}; KTiNbO5 {K2CO3, Nb2O5}.)*
- **Textbook share:** the share of parsed answers that contain all of that compound's
  textbook ingredients. Normalize formulas as in 25A.
- **Robot share:** the share of parsed answers whose set is exactly the `predicted` set.
- **Effect:** textbook share ON minus OFF, one number per compound.
- **CIs:** 95%, cluster bootstrap over compounds, 10,000 draws, seed 20261227.
- **Hint compounds (14):** the blocked compounds missing LiPO3 or KPO3: LiZnPO4, LiMnPO4,
  Li2CuP2O7, LiMgPO4, Li3Sc2(PO4)3, Li3V2(PO4)3, Li3Fe2(PO4)3, KBaPO4, KMgPO4,
  K3Bi2(PO4)3, K2Zr(PO4)2, K3Al2(PO4)3, KNiPO4, K3Fe2(PO4)3 (checked against
  `research/phase25_common.py::blocked_17`).
- **Clear winners (13), robot recipe at least 10 points purer:** BaLiBO3, Li3Pr2(BO3)3,
  LiGeBO4, Li3Sc2(PO4)3, KMgPO4, K3Bi2(PO4)3, K2Zr(PO4)2, K3Al2(PO4)3, KNiPO4,
  K3Fe2(PO4)3, Na2Al2B2O7, LiNbWO6, LiZnBO3 (checked: exactly the compounds with
  `pred_best_purity − trad_best_purity ≥ 0.10`).

**Analysis details fixed here (the spec leaves them open).**
1. *Parsing.* `research/phase23_common.py::parse_one` (the 22D/23/25 parser: `core.reward.parse_completion` → `precset_of`). A parsed answer's set is a sorted tuple of formulas normalized by `validator.SynthesisValidator._normalize_formula` (`phase25_common.norm`, the 25A normalization). Textbook and `predicted` formulas are normalized the same way.
2. *Contains.* An answer is textbook if every normalized textbook ingredient is in its set. Other ingredients may also be present.
3. *Per-compound effect.* Textbook share ON (128 samples) minus textbook share OFF (all 1,024), each over parsed answers. A compound with zero parsed answers in either arm is dropped from that prediction and reported by name.
4. *Mean and CI.* The unweighted mean of per-compound values over the compounds in the set. CI: resample compounds with replacement (10,000 draws, `numpy.random.default_rng(20261227)`), take the mean each draw, and report the 2.5/97.5 percentiles. "CI above 0" means the 2.5 percentile is > 0.
5. *P-27A-3 selection.* "OFF textbook share" is the share over all 1,024 OFF samples (parsed answers), computed before the effect. The set is fixed by OFF alone.
6. *P-27A-4.* Per clear winner: robot share OFF (1,024) minus robot share ON (128). Mean over the 13, with the CI as in item 4. Holds if the mean is > 0 and the 2.5 percentile is > 0.
7. *Validity* (a measurement, not a prediction) uses the 22D/25C checker (`research/phase22_common.Scorer`, `valid` field), scored after generation, with `PYTHONHASHSEED=0`.
8. *Prose before the JSON.* After removing any `<think>…</think>` block and code-fence markers, an answer has prose before the JSON if any non-whitespace character precedes the first `{`.
9. *exp(entropy).* Over distinct parsed sets, from the plug-in entropy (natural log) of the parsed sets among the first 128 samples. Unparsed answers are excluded from the distribution, and their count is reported. "First 128 OFF" means OFF sample indices k = 0..127.

**Predictions (copied word for word from the spec).**
- **P-27A-1 (main).** Across the 35 compounds, the mean effect is at least +0.05 and its CI is above 0.
- **P-27A-2 (holds away from the hint).** On the 21 compounds that are not hint compounds, the mean effect is above 0 and its CI is above 0.
- **P-27A-3 (not just sharpening).** Among compounds whose OFF textbook share is below 0.50, the mean effect is above 0 and its CI is above 0. If thinking only sharpened the model's favorite answer, these would fall. Untestable if fewer than 8 compounds qualify.
- **P-27A-4 (it costs the better answer).** On the 13 clear winners, mean robot share is higher OFF than ON, and the CI on the difference is above 0.
- **P-27A-5 (not just sloppier answers; added after Gate S27, before the prereg commit).** Repeat P-27A-1 using only answers whose every ingredient is recognized: used at least once in the 17.6k literature recipes (`build_precursor_frequency`), or part of any ASTRAL set, and not H2O, O2, N2 or CO2. The mean effect is at least +0.05 and its CI is above 0. Drop a compound with fewer than 20 such answers in either arm and report which. Reason: the gate's OFF answers included H2O as an ingredient. A sloppier OFF arm would lower its textbook share and fake the effect.

**P-27A-5 details fixed here.**
- *Recognized ingredient.* A normalized formula (item 1) that is (a) a key with count ≥ 1 in `core.ranker.build_precursor_frequency("data/raw/synthesis_clean.json")`, which uses the same `_normalize_formula` keys, or (b) in the union of all 35 compounds' normalized `traditional` and `predicted` sets, **and** (c) not one of normalized H2O, O2, N2, CO2. Condition (c) overrides (a) and (b).
- *Recognized answer.* A parsed answer whose every ingredient is recognized. Unparsed answers are excluded, as in P-27A-1.
- *Effect.* The P-27A-1 effect (items 3–4), computed over recognized answers only. A compound needs ≥ 20 recognized answers in **each** arm (ON from 128, OFF from 1,024). Otherwise it is dropped and named. The mean and CI are over the compounds that remain, and n is reported.
- *Measurement beside it.* The share of parsed answers that are recognized, per arm and per compound.

**Disclosure.** P-27A-5 was added on 2026-12-27, after Gate S27 and before this file was
committed. The gate's three full OFF answers (`results/phase27/gate_s27_off_answers.md`) were
read before it was added: one listed H2O as an ingredient for BaLiBO3. No textbook share,
robot share or recognized-answer share was computed on any gate sample. The gate computed
only parse rate, clipped share, output tokens and prose before the JSON.

**Measurements (from the spec; not predictions; anything else reported is [E]).** Per
compound and per arm: parse rate, validity, clipped share, median output tokens; number of
distinct recipes and exp(entropy), at 128 samples in both arms; recipes recovered out of
35, on the first 128 OFF samples against the 128 ON samples; of the 18 never-written
recipes, how many appear in 1,024 OFF samples, printed beside the selection caveat (the 18
were chosen using the stored ON samples, so any other sample looks better on them); P-27A-1
again, counting unparsed answers as not textbook; share of OFF answers with prose before the
JSON; fresh ON textbook share against the stored 22D share (`data/novelty/phase22/d1024_astral.jsonl`, parsed the same way).

**What each outcome means (from the spec).**

| result | what the paper does |
|---|---|
| 1, 2, 3 and 5 hold | thinking pulls toward the textbook; go to 27B |
| 1, 2, 3, 4 and 5 hold | "thinking hides the better answer" becomes the headline |
| 1 holds, 5 fails | thinking-off answers are just sloppier; not a headline |
| 1 holds, 2 fails | limited to the phosphates; not a headline |
| 1 holds, 3 fails | thinking sharpens; say that and no more |
| 1 fails | drop the question. Use the fallback: where does the better recipe get lost, and what brings it back? |

**Gate S27 (stop and report; run before this prereg is committed).** 4 compounds (LiZnPO4,
KNiPO4, BaLiBO3, Li3Fe2(PO4)3), 16 samples per arm, gate-only seed bases 2711 (ON) and
2712 (OFF), written to `data/novelty/phase27/gate_{on,off}.jsonl` and kept out of the main
run. Reported: OFF renders exactly as `EMPTY_THINK` and ON as in 22D; parse rate ≥ 0.70 in
both arms; share of OFF answers with prose before the JSON; three full OFF answers; projected
wall time. Textbook and robot shares are not computed at the gate.

The 27A run does not start until the user has committed this file and given the commit hash.
Order: 27A ON, then 27A OFF, one GPU job at a time.

---

## 27B. Content of the thoughts, or just the extra tokens? (only if P-27A-1, 2, 3 and 5 hold and the user says go)

Third arm, FILLER: the think block is filled with "Let me think. " repeated to the token
length of a fresh ON trace for the same compound, one to one, 128 per compound, seed base
2703. The model then writes its answer. Everything else is as in 27A.

If an ON sample was cut off while still thinking, skip its FILLER partner and leave both out of P-27B-1. Report the count per compound. The filler goes in as input, not output. The answer gets at most 2,048 new tokens, or less if the context limit requires it; report any answers clipped. *(Spec text, added 2026-12-27 before this file was committed.)*

- **P-27B-1.** Mean textbook share is higher ON than FILLER, and the CI on the difference is above 0.

If it holds, the content of the thoughts does it. If it fails and FILLER sits near ON, extra
tokens are enough.

*Fixed here:* the k-th FILLER sample for a compound is paired with the k-th fresh ON sample. An ON sample counts as "cut off while still thinking" if it hit 8,192 tokens and its completion has no `</think>`. Such a sample and its FILLER partner are skipped (no FILLER request is made) and left out of P-27B-1, with the count reported per compound. Otherwise, let L be the token count of the ON think content (the text strictly between `<think>` and `</think>` in the ON completion, tokenized alone). The FILLER input is the ON rendering + `<think>` + F + `</think>\n\n`, where F is the decode of the first L tokens of "Let me think. " repeated. The achieved filler token counts are reported against L, since a decode/re-encode can differ by a few tokens at the edges. The answer is generated after that, with max new tokens = min(2,048, 12,288 − prompt tokens), where 12,288 is the vLLM context limit used in 27A. Clipped answers are reported per compound. Seeds: `seed_for(2703, t_idx, 0, 0) + k`. The difference is per compound (ON − FILLER, over the pairs kept, textbook share over parsed answers), with the mean and CI as in 27A item 4.
