# Phase 25 pre-registration: probes of the missing atom

Written 2026-12-16, before any Phase 25 number is computed. Source spec:
`docs/phases/PHASE25_SPEC.md` (pasted verbatim from
`misc/PHASE25_INSTRUCTIONS.md`, Stream B, Part 2). The predictions below are
copied from it, with the denominator written into each one as the user fixed
it on 2026-12-16. Everything under "Fixed definitions" and "Implementation
choices" was fixed by the coding agent before reading any output, where the
spec left it open. Anything decided after this file is committed is labeled
**[E]** in `docs/phases/PHASE25_RESULTS.md`. RL = on-policy GDPO; SFT =
supervised training on a fixed set.

**Scope.** MIRA was frozen on 2026-12-07 (finding 41). The user reopened it
for **analysis only** as of 2026-12-13: forward passes and sampling are
allowed; training of any kind is not. Phase 25 trains nothing.

Argument object: question **Q8** (reused), experiments `X_25A`, `X_25B`,
`X_25C` (planned), method `M_tf` (teacher-forced log-probabilities), plus the
reopening recorded as result `R_25reopen`, added to
`argument/mira_argument.json` before running, per `argument/SCHEMA.md` §7.

Inventory counted while writing this file (not outcomes): KNiPO4 has 1,024
d1024 rows; **141** of them contain the string `KPO3` in the reasoning
segment (matching `PHASE22_RESULTS.md`); 13 contain `KPO3` somewhere after
`</think>`.

---

## Fixed definitions

- **Model.** Base Qwen3-8B, no adapter, bf16. Chat template and system
  message exactly as 22D/23B: `research/phase22_prompts.TASK_PROMPT(target)`
  rendered with `tokenizer.apply_chat_template([{"role": "user", ...}],
  add_generation_prompt=True)`.
- **Atom, recipe.** As in Phase 23: `precset_of` on `parse_completion`
  (`SynthesisValidator._normalize_formula` per precursor).
- **Blocked targets (17).** The 17 ASTRAL targets of
  `results/phase23/p23a.json` → `astral_unseen_sets` whose
  `atoms_base_never_proposed_for_target` has exactly one atom, the
  **missing atom**: LiPO3 (LiZnPO4, LiMnPO4, Li2CuP2O7, LiMgPO4,
  Li3Sc2(PO4)3, Li3V2(PO4)3, Li3Fe2(PO4)3), KPO3 (KBaPO4, KMgPO4,
  K3Bi2(PO4)3, K2Zr(PO4)2, K3Al2(PO4)3, KNiPO4, K3Fe2(PO4)3), Li2TiO3
  (Li2TiSiO5, Li2TiGeO5), KNbO3 (KNbWO6).
- **The 18th set.** Li3Pr2(BO3)3 (LiBO2 + Pr6O11: both atoms written for that
  target, never together). Not in 25A, 25B or 25C-0; reported as its own row
  in 25C and counted in the 18 of P-25C-2.
- **Control targets (17).** The 17 ASTRAL targets whose picked set appears at
  least once in Base's 1,024 samples (`results/phase22/p22d.json`, `count >
  0`).
- **Pools.** Arm (c): `research/phase23_common.pool_for(target, "c")`
  (normalized MP formulas whose elements ⊆ target elements ∪ {C, H, O, N},
  with ≥ 1 target cation, target removed). Candidates are shown to the model
  as `display_formula(...)`, the MP string, as in 23B.
- **d1024.** `data/novelty/phase22/d1024_astral.jsonl` (Base, 1,024 samples
  per ASTRAL target, 35 targets). Read only.
- **CIs.** 95 %, bootstrap over targets (25A, 25C) or over traces (25B),
  10,000 draws, seed **20261216**.

## 25A. Hidden ranking

- **Prompt and empty think.** Rendered task prompt, then the empty think
  block exactly as Qwen3's template writes it with thinking off
  (`<think>\n\n</think>\n\n`), then the answer header in the format Base
  writes in d1024: `{\n  "precursors": [\n    {"formula": "`.
- **Scored span.** The candidate formula followed by `",` (Base always writes
  `", "amount": ...` after a formula; `",` is one pre-token in the Qwen
  tokenizer). The full string is tokenized once; the scored tokens are those
  whose character span lies inside the formula + `",` span, and the script
  asserts the span starts and ends on token boundaries. **Primary score:**
  summed log-prob of the scored tokens. **Secondary:** per-token mean.
- **Variant (i), first precursor.** Header as above; the candidate is the
  first item.
- **Variant (ii), completion.** ASTRAL's other precursor(s), in the order of
  `results/astral_validation_set.json` `predicted`, are written first, each
  as `{"formula": "<f>", "amount": 1.0},\n    `, then `{"formula": "` and the
  candidate. Precursors already written are removed from the candidate set.
- **Percentile rank** of compound x in pool P (after removals):
  (#{y ∈ P, y ≠ x : s(y) < s(x)} + ½ #{y ≠ x : s(y) = s(x)}) / (|P| − 1).
  1.0 = top of the pool.
- **Pool contains the atom.** If a missing atom (or control precursor) is
  absent from its target's arm (c) pool (normalized match), it is scored
  anyway, ranked against the pool, and flagged.
- **Controls.** For each of the 17 control targets, each precursor of the
  ASTRAL picked set is scored in variant (i) and in variant (ii) (the other
  picked precursor(s) written first). Per target, the control percentile is
  the median over its precursors.
- **Log-odds.** For each blocked target, the **slot alternative** is the atom
  Base writes most often for that target in d1024 (count = number of parsed
  samples containing it) that contains at least one element of the missing
  atom other than C, H, O, N and is not one of ASTRAL's other precursors
  (ties: alphabetical). Log-odds = s(missing) − s(alternative), variant (ii),
  summed log-prob. The alternative and its d1024 count are reported.
- **P-25A-1** (n = 17 blocked targets): median percentile of the missing atom
  in variant (ii), primary score, across the 17 targets ≥ 0.80. If it holds,
  the atom is present but unsaid. If it fails, it is absent for the target.
  Reported either way, with the bootstrap CI of the median, variant (i), the
  secondary score, and per-atom-family medians (LiPO3 7, KPO3 7, Li2TiO3 2,
  KNbO3 1) as measurements.
- **P-25A-2** (sanity, n = 17 control targets): median control percentile,
  variant (ii), primary score, ≥ 0.90.

## 25B. Said, not answered (KNiPO4 / KPO3)

- **Mention.** A KNiPO4 d1024 row mentions KPO3 if the text before its first
  `</think>` contains the substring `KPO3` (141 rows).
- **Usable trace.** Has `</think>`; the answer after it parses as JSON with a
  `precursors` list; the list has at least one precursor whose formula
  contains K (pymatgen). The **K slot** is the first such precursor.
- **No-mention controls, matched by seed order.** Rows are in seed order
  (file order; seeds increase). For each usable mention trace in order, the
  control is the next usable no-mention row after it in seed order not
  already used (wrapping to the start if needed). n(control) = n(usable
  mention).
- **Scoring.** Prefix = the rendered prompt + the model's own completion up
  to and including the opening `"` of the K slot's formula string (its own
  trace and its own answer header). Scored spans: `KPO3",` and the written
  K-slot formula + `",`, same tokenization rule as 25A. Summed log-prob
  primary, per-token mean secondary.
- **If the K slot is KPO3 itself**, the trace is kept; it counts as **not
  below** the written alternative (KPO3 is the written alternative).
- **P-25B-1** (n = usable mention traces, and an equal number of controls):
  median log p(KPO3 at the K slot) in mention traces minus the same median in
  no-mention traces ≥ **1 nat**, AND KPO3's log-prob is below the written
  K-slot formula's in **≥ 80 %** of usable mention traces. Both halves are
  reported separately with bootstrap CIs; the prediction holds only if both
  hold. Exclusion counts per reason are reported.

## 25C. Supply rules (sampling only)

- **Harness.** 23B's, unchanged: `data_curation/phase23_search.py` functions
  (vLLM bf16, T 0.9, top-p 0.95, 8,192 tokens, thinking on, ranker v2 gates
  for validity, parents uniform over the arm's distinct valid recipes so far,
  one precursor X of parent A replaced by Y drawn uniformly from the arm's
  pool, `SWAP_PROMPT` unchanged). All 35 ASTRAL targets, seeds 2311–2313, 8
  generations × 8 children per arm. Child request seeds = 23B's
  `seed_for(...)` + arm offset (e: 3000, f: 4000; 23B used a 0, c 1000,
  d 2000).
- **Shared generation 0.** 23B's stored generation 0
  (`data/novelty/phase23/s{seed}_gen0.jsonl`) is reused read-only as the
  generation 0 of arms (e) and (f), so the new arms start from exactly the
  parents arm (c) started from. Nothing in `data/novelty/phase23/` or
  `results/phase23/` is written. New outputs go to
  `data/novelty/phase25/` and `results/phase25/`.
- **Arm (e), own vocabulary.** For target t: arm (c)'s pool ∩ {atoms Base
  writes as a precursor (parsed d1024 recipe) for at least one ASTRAL target
  other than t}.
- **Arm (f), periodic neighbors.** Source = every atom Base writes as a
  precursor for any ASTRAL target in d1024. For each source compound and
  each element E in it, form the analog that replaces every E with the
  element of the same group one period up, and the one with the element one
  period down (pymatgen `Element.group` / `Element.row`; lanthanides and
  actinides use pymatgen's group value; no neighbor → none). Keep analogs
  whose normalized formula is in the MP formula set and that pass arm (c)'s
  filter for t (elements ⊆ t ∪ CHON, ≥ 1 target cation, not t). The pool is
  the analogs only (an analog that is also a source compound is kept).
- **25C-0 (CPU, first).** Per target: |e|, |f|, |c|, and whether each pool
  contains the missing atom (normalized match).
- **P-25C-1** (n = 17 blocked targets): the median pool size over the 17
  blocked targets is below 108 for (e) and for (f), AND each pool contains
  the missing atom for ≥ 12 of the 17 targets.
- **Gate C0 (stop).** If either pool covers fewer than 6 of the 17 targets,
  report and do not sample that arm. (Expected ceiling for (e): 15/17, since
  Base never writes Li2TiO3 for any target, per 23A.)
- **Gate S25 (stop).** Seed 2311, the first 2 ASTRAL targets (LiZnPO4,
  LiMnPO4, as Gate S23), the stored generation 0 + one child generation per
  sampled arm (16 children each). Report parse, validity (ranker v2 gates),
  median completion tokens and whether the swapped-in Y was kept. Bar: parse
  ≥ 0.70 per arm (as S23). Written to `runs/phase25/gate_s25.json`.
- **Recovery.** A child's recipe equals ASTRAL's picked set exactly (children
  only; validity not required), as in 23B.
- **P-25C-2** (n = 18 Base-unseen sets, as 23B's 8/18): (e) and (f) each
  recover ≥ 8 of the 18.
- **P-25C-3** (n = all children of the arm, 35 targets × 3 seeds): pooled
  validity of (e) and of (f) each exceeds 0.331 (23B arm (c)'s stored
  value), as a point estimate; cluster-bootstrap CI over targets reported,
  and the paired difference vs stored (c) on the same 35 targets.
- **Chance rates** as in P-23B-2: per child, 1/C(N, k) for the exact set if
  every atom of the set is in the pool (N = pool size, k = set size), else 0;
  per target P(≥ 1) over that target's children; one-sided Poisson-binomial
  tail over the 18 targets (`research/phase23_analysis.poisson_binomial_tail`).
- Measurements (not predicted): per-target supply counts of the missing atom
  and completion rate given supply (as 23B's [E] table), Y kept, novelty of
  children vs d1024, McNemar (e) vs stored (c) and (f) vs stored (c) on the
  18 targets, and the Li3Pr2(BO3)3 row.

## Outputs

`results/phase25/p25a.json`, `p25b.json`, `p25c.json` (each carrying
`prereg_commit`, `prereg_blob_sha`), `docs/phases/PHASE25_RESULTS.md` in the
format of `PHASE23_RESULTS.md`, each block ending with "What this says about
Q8." New files only; existing results are never overwritten.

## Order

Prereg commit → 25C-0 → Gate C0 (stop if it fails) → Gate S25 (stop, report)
→ 25A and 25B only after the user has seen this file's commit hash → 25C full
run after the user clears Gate S25.
