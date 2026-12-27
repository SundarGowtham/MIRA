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
