# Phase 27 results

Spec: `docs/phases/PHASE27_SPEC.md`. Prereg: `docs/phases/PHASE27_PREREG.md`.
Every number carries its n. Anything not predicted is tagged [E].

---

## 27C. Does the model favor the missing ingredient, or keep whatever it is offered? (2026-12-27, CPU, [E])

No new sampling. Source: the stored 25C children, arms (e) and (f), 3 seeds × 35 compounds
× 64 children = 6,720 per arm (`data/novelty/phase25/s{2311,2312,2313}_{e,f}.jsonl`, read
only). Code: `research/phase27_c.py`. Output: `results/phase27/p27c.json`.

**Definitions.** *Keep* means the offered ingredient (`swap.y`) appears in the child's
recipe. This is the stored `kept_y` field, computed at search time by
`data_curation/phase25_search.py`. *Missing* means the offered ingredient is the atom Base
never proposed for that compound (`results/phase23/p23a.json`); every child is offered
exactly one ingredient. CIs: 95%, cluster bootstrap over compounds, 10,000 draws, seed
20261227.

### Step 1: the committed table reproduces exactly

| arm | missing ingredient offered | any other ingredient offered (all 35 compounds) |
|---|---|---|
| (e) | 196/239 = 0.820 | 5,421/6,481 = 0.836 |
| (f) | 193/241 = 0.801 | 5,244/6,479 = 0.809 |

### Step 2: within the blocked compounds, paired by compound

Of the 17 blocked compounds, 15 were ever offered their missing atom. Li2TiSiO5 and
Li2TiGeO5 (missing Li2TiO3) were never offered it in either arm, so they cannot be paired.

| arm | keep, missing | keep, other (same 15) | mean per-compound diff | pooled diff | missing higher / lower |
|---|---|---|---|---|---|
| (e) | 196/239 = 0.820 | 2,024/2,641 = 0.766 | +0.043 [−0.041, +0.120] | +0.054 [−0.038, +0.129] | 8 / 5 |
| (f) | 193/241 = 0.801 | 2,007/2,639 = 0.761 | +0.030 [−0.025, +0.087] | +0.040 [−0.015, +0.094] | 8 / 7 |
| (e)+(f) | 389/480 = 0.810 | 4,031/5,280 = 0.763 | +0.031 [−0.030, +0.085] | | |

### Step 3: validity once the ingredient is kept (the 15 compounds)

| arm | valid, kept missing | valid, kept other | mean per-compound diff | compounds lower |
|---|---|---|---|---|
| (e) | 81/196 = 0.413 | 1,343/2,024 = 0.664 | −0.313 [−0.422, −0.195] | 13 of 15 |
| (f) | 71/193 = 0.368 | 1,141/2,007 = 0.569 | −0.202 [−0.306, −0.094] | 11 of 15 |

### Step 4: offers already present in a parent

Within the 17 blocked compounds, 464/3,025 (e) and 382/3,023 (f) of the "other" offers were
already in one of the two parents. So were 16/239 (e) and 13/241 (f) of the missing-atom
offers, carried in from earlier generations. An "other" offer is kept 0.920 (427/464, e) and
0.929 (355/382, f) of the time when it is already in a parent, against 0.764 (e and f) when
it is not. With every parent-present offer removed (both kinds):

| arm | keep, missing | keep, other | mean per-compound diff |
|---|---|---|---|
| (e) | 180/223 = 0.807 | 1,711/2,296 = 0.745 | +0.060 [−0.022, +0.136] |
| (f) | 182/228 = 0.798 | 1,735/2,343 = 0.741 | +0.051 [−0.001, +0.107] |

### Reading

The two keep rates match within about 3–6 points, and no CI excludes 0. The data do not
rule out a modest preference: the CI upper bounds reach +0.09 to +0.14, and in (f) without
parent offers the CI lower bound sits at −0.001. **25C shows the model follows an offer. It
does not show the model recognizes the right ingredient.** 25C's 15/18 recovery
(P-25C-2) comes from putting the atom in front of the model, not from the model choosing it
over other atoms. This matches 25C follow-up F1, which found the gain fully explained by
supply.

Step 3 adds a second point [E]. When the model does keep the missing atom, its recipe passes
the checker less often, by 20–31 points, in 13 of 15 (e) and 11 of 15 (f) compounds.
Two readings are possible and this phase does not separate them. Either the model does not
know how to build a recipe around the atom, or the checker scores metaphosphate routes worse
for its own reasons (balance solver, competing phases). The second is not ruled out. Finding
25 shows the balance solver already mis-scores one phosphate precursor class (ammonium).

**Argument object.** `X_27C` (done) yields `R_27C1` (steps 1, 2, 4) and `R_27C2` (step 3).
`R_27C1` attacks `C_assoc` at **w = 0.15 (confirmed by the user 2026-12-27)**: the
result removes 25C as evidence that the model picks out the atom, but does not touch
25A's rank evidence that the atom is present. `R_27C2` has no claim edge yet, because of the
checker caveat above. Because 27C weakens 25C's reading, `R_25C2 → C_assoc` was lowered from
w = 0.5 to 0.2 on the user's decision (2026-12-27). The engine classes `X_27C` as a **circle** on Q8: it uses the same
data and method as `X_25C`. It is a reanalysis that the spec ordered in place of a fresh
decoy run, which would also be a circle.

---

## 27A. Does thinking push the model back to the textbook answer? (2026-12-27, GPU)

Base Qwen3-8B, no adapter, vLLM, T 0.9, top-p 0.95, 8,192 new tokens. ON: 128 fresh samples
per compound (seed base 2701). OFF: 1,024 per compound (seed base 2702). The two arms differ
only in `enable_thinking`. Prereg `900e66f` (provenance pinned in the JSON; prereg blob
`3754331`); run code `fc1a707`. ON ran 06:05–10:50 UTC and OFF 10:50–11:36 UTC; scoring and
analysis finished at 11:40. Code: `data_curation/phase27_sample.py`,
`research/phase27_score.py`, `research/phase27_analysis.py`, chain
`scripts/run_phase27_chain.sh`. Output: `results/phase27/p27a.json`. Samples are in
`data/novelty/phase27/` (gitignored). CIs: 95%, cluster bootstrap over compounds, 10,000
draws, seed 20261227. Effect = textbook share ON minus OFF.

### Predictions

| id | statement (short) | n compounds | value | 95% CI | verdict |
|---|---|---|---|---|---|
| P-27A-1 | mean effect ≥ +0.05, CI above 0 | 35 | −0.079 | [−0.176, +0.020] | **FAIL** |
| P-27A-2 | non-hint compounds: effect > 0, CI above 0 | 21 | −0.023 | [−0.149, +0.118] | **FAIL** |
| P-27A-3 | OFF textbook share < 0.50: effect > 0, CI above 0 (needs ≥ 8) | 7 | +0.390 | [+0.264, +0.546] | **UNTESTABLE** (7 < 8) |
| P-27A-4 | clear winners: robot share OFF − ON > 0, CI above 0 | 13 | −0.009 | [−0.018, −0.001] | **FAIL** (opposite direction) |
| P-27A-5 | P-27A-1 on recognized-only answers (≥ 20 per arm) | 35, none dropped | −0.129 | [−0.203, −0.054] | **FAIL** (opposite direction) |

**Pre-registered outcome row: "1 fails: drop the question. Use the fallback: where does the
better recipe get lost, and what brings it back?"** 27B was not run. It required P-27A-1, 2,
3 and 5 to hold. Chain stage S4 exited 99 (`go_27B_by_rule = False`), and no FILLER samples
were generated.

### Measurements (pooled; per compound in the JSON)

| | ON | OFF |
|---|---|---|
| answers | 4,480 | 35,840 |
| parse rate | 0.994 | 0.999 |
| checker validity | 0.883 | 0.733 |
| clipped | 0.0067 | 0 |
| median output tokens | 4,893 | 383 |
| prose before the JSON | 0.0031 | 0 |
| parsed answers with every ingredient recognized | 0.978 | 0.826 |
| distinct recipes per compound, first 128 | 10.6 | 7.7 |
| exp(entropy), first 128 | 4.64 | 3.84 |
| robot recipe written (answers) | 91 | 0 |
| robot recipe recovered, first 128, of 35 | 12 | 0 |

- **P-27A-1 with unparsed answers counted as not textbook:** −0.083 [−0.179, +0.016], n = 35.
- **The 18 never-written sets in 1,024 OFF samples:** 0/18. *Selection caveat: the 18 were
  chosen because they never appeared in the stored 22D thinking-on samples, so any other
  sample, including OFF, looks better on them (regression to the mean).* Even so, none
  appear.
- **Fresh ON vs stored 22D textbook share:** diff −0.010 [−0.022, +0.002], Spearman 0.969
  (35 compounds). The fresh ON arm reproduces 22D.
- [E] **Hint compounds (14):** effect −0.164 [−0.295, −0.032].
- Per compound, 25 of 35 effects are negative, 9 positive and 1 is zero (Li2TiSiO5, both arms
  1.000). OFF writes the textbook ingredients in every parsed answer for 16 compounds. The
  large positive effects (KTiPO5 +0.798, KTa2PO8 +0.403, KTiNbO5 +0.375, Li3Pr2(BO3)3
  +0.230, BaLiBO3 +0.146) come from compounds where OFF validity is low (0.11–0.44) and
  many OFF answers contain unrecognized ingredients. Under the P-27A-5 filter they shrink or
  reverse: +0.177, −0.132, +0.116, −0.060, −0.003.

### Reading

The question is answered in the opposite direction from the hypothesis. **With thinking
off, the model writes the textbook ingredient more often, not less.** On recognized answers
the difference is −0.13 with a CI that excludes 0. The post-hoc comparison that motivated
Q9 (a higher carbonate share with thinking on for 12 of 14 phosphates, measured in
different ways) does not replicate in a matched design. On the hint compounds it reverses
(−0.16).

Thinking-off answers are sloppier: lower validity, more unrecognized ingredients such as
H2O. They are also more conservative: fewer distinct recipes, and the textbook set in every
answer for 16 compounds. P-27A-5 was added to catch the first of these. It made the result
more negative, not less, so sloppiness does not explain it.

[E] **The robot recipe appears only with thinking on.** It shows up in 91 of 4,480 ON
answers across 12 compounds, and in 0 of 35,840 OFF answers. P-27A-4 predicted the reverse
("thinking costs the better answer"). None of these 12 compounds is among the 18 Base-unseen
sets, and 0/18 appear in OFF either. So thinking does not unlock the blocked sets (Q8).
Within what Base can already write, the reasoning trace is where the non-textbook recipes
come from. The single-slot, thinking-off log-probability reads of 25A therefore describe a
*more* conservative distribution than the one the model actually samples. This is
consistent with finding 28's caveat about empty-think teacher forcing.

**Argument object.** `X_27A` → done. It yields `R_27A1`–`R_27A5` (P-27A-1..5) and `R_27A6`,
`R_27A7` ([E]). `R_27A1` (w 0.6), `R_27A5` (w 0.6) and `R_27A2` (w 0.2) attack `C_think`,
whose credence falls to 0.18. `X_27B` → cancelled by rule. No new edge to `C_assoc`: none of
the robot recipes that thinking produces is a Base-unseen set.
