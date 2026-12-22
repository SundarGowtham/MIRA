# Phase 25 results

Pre-registration: `docs/phases/PHASE25_PREREG.md`, written 2026-12-16 from `docs/phases/PHASE25_SPEC.md` before any Phase 25 number was computed, committed at `1fd47fc` (blob `072f9dd2`). Every results JSON records `prereg_commit`. Anything decided after that commit is labeled **[E]**. RL = on-policy GDPO; SFT = supervised training on a fixed set.

**Scope.** MIRA was frozen on 2026-12-07 (finding 41). It was reopened for analysis only as of 2026-12-13: forward passes and sampling, no training of any kind. Phase 25 trains nothing. This is recorded in the argument object as `R_25reopen`.

---

## 2026-12-16: Stage 0 (code, registration)

Code: `research/phase25_common.py` (provenance, target lists, pools (e) and (f)), `research/phase25_pools.py` (25C-0), `research/phase25_tf.py` (25A, 25B), `data_curation/phase25_search.py` (25C; 23B's harness, imported unchanged), `scripts/phase25_stages/` and `scripts/run_phase25_chain.sh` (tmux; 25A → 25B → 25C strictly in sequence, so the GPU jobs never overlap).

**Argument object:** experiments `X_25A`, `X_25B`, `X_25C` on Q8, candidate claim `C_assoc` ("the missing atom is in the model but never joined to the target"), methods `M_tf`, `M_supply`, and the reopening (`X_25reopen` → `R_25reopen`), all added before the runs and rebuilt. Revisit class on Q8: all three are **tight** (same data, new method), not circle. 25C is not flagged as a re-proposal of 23B: it adds two new pools and reuses 23B's stored generation 0 read-only, and it does not rerun arm (c).

**Inventory (counted while writing the prereg, not an outcome):** KNiPO4 has 1,024 d1024 rows. **141** of them contain `KPO3` before `</think>`, matching `PHASE22_RESULTS.md`, and 13 contain `KPO3` somewhere after it.

---

## 2026-12-16: 25C-0 (pool coverage, CPU)

Source: `results/phase25/p25c0.json`. The pools for all 35 targets are in `data/novelty/phase25/pools.json`.

**P-25C-1: HOLDS** (n = 17 blocked targets). Median pool size: (e) **15**, (f) **13**, against (c) 113 on the same 17 targets and 108 on all 35. Each new pool contains the missing atom for **15 of 17** targets (bar 12). Both pools miss only the two Li2TiO3 targets. For (e) that was the expected ceiling, because Base never writes Li2TiO3 for any target (23A).

**Gate C0: PASS** for both arms (bar 6/17).

| target | missing atom | (c) | (e) size / has | (f) size / has | (f) sources of the missing atom |
|---|---|---|---|---|---|
| LiZnPO4 | LiPO3 | 110 | 18 / yes | 12 / yes | LiNO3, NaPO3, HPO3 |
| LiMnPO4 | LiPO3 | 163 | 15 / yes | 12 / yes | same |
| Li2CuP2O7 | LiPO3 | 112 | 15 / yes | 11 / yes | same |
| LiMgPO4 | LiPO3 | 113 | 20 / yes | 13 / yes | same |
| Li3Sc2(PO4)3 | LiPO3 | 98 | 15 / yes | 13 / yes | same |
| Li3V2(PO4)3 | LiPO3 | 135 | 15 / yes | 14 / yes | same |
| Li3Fe2(PO4)3 | LiPO3 | 151 | 18 / yes | 12 / yes | same |
| Li2TiSiO5 | Li2TiO3 | 106 | 7 / no | 10 / no | — |
| Li2TiGeO5 | Li2TiO3 | 85 | 7 / no | 8 / no | — |
| KBaPO4 | KPO3 | 119 | 19 / yes | 18 / yes | KNO3, NaPO3 |
| KMgPO4 | KPO3 | 119 | 21 / yes | 15 / yes | same |
| K3Bi2(PO4)3 | KPO3 | 109 | 15 / yes | 14 / yes | same |
| K2Zr(PO4)2 | KPO3 | 119 | 15 / yes | 17 / yes | same |
| K3Al2(PO4)3 | KPO3 | 107 | 18 / yes | 17 / yes | same |
| KNiPO4 | KPO3 | 117 | 15 / yes | 14 / yes | same |
| K3Fe2(PO4)3 | KPO3 | 141 | 19 / yes | 14 / yes | same |
| KNbWO6 | KNbO3 | 76 | 7 / yes | 9 / yes | KTaO3 |

The 18th set, Li3Pr2(BO3)3, has pool sizes c 86, e 9 and f 10. LiBO2 is in (e) and in (f); Pr6O11 is in neither.

The new pools are about 8× smaller than (c)'s, so for covered targets a swap offers the missing atom roughly 8× as often. The chance rates registered for P-25C-2 use each arm's own pool size, so they account for this.

---

## 2026-12-16: Gate S25

Source: `runs/phase25/gate_s25.json` (prereg `1fd47fc`). Seed 2311; targets LiZnPO4 and LiMnPO4; 23B's stored generation 0 plus one child generation per arm (16 children each).

**Gate S25: PASS.**

| arm | parse (bar 0.70) | valid (ranker v2 gates) | Y kept | median tokens | clipped |
|---|---|---|---|---|---|
| e | 1.00 | 0.56 | 0.88 | 5,590 | 0 |
| f | 1.00 | 0.62 | 0.81 | 6,477 | 0 |

For reference, Gate S23 had arm (c) at valid 0.50 with Y kept 12/16. The user cleared the gate on 2026-12-16. 25A, 25B and the 25C full run then ran in sequence in tmux `phase25_chain`.

<!-- results entries appended below as blocks finish -->

---

## 2026-12-16: 25A (hidden ranking, teacher-forced)

Prereg commit `1fd47fc`. Source: `results/phase25/p25a.json`. Base Qwen3-8B, bf16, forward passes only. Each candidate is scored after the 22D prompt, an empty think block (`<think>\n\n</think>\n\n`) and the answer header. The score is the summed log-prob of the formula + `",` (primary); the per-token mean is secondary. Percentile = share of the target's arm (c) pool scored below the compound; 1.0 = top. Token-boundary assertion failures: 0. Every missing atom and every control precursor was in its target's pool (no flags).

**P-25A-1: HOLDS** (n = 17 blocked targets). The missing atom's median percentile in variant (ii) is **0.981**, 95% CI [0.972, 0.983] (bar 0.80).

**P-25A-2: HOLDS** (n = 17 control targets). The median control percentile in variant (ii) is **0.990** [0.985, 0.995] (bar 0.90).

| target | missing atom | pool (ii) | pct (i) | pct (ii) | log p (ii) | top 3 in (ii) | slot alternative (d1024 count) | log-odds vs alternative |
|---|---|---|---|---|---|---|---|---|
| LiZnPO4 | LiPO3 | 109 | 0.963 | **0.972** | -8.70 | Li2CO3, Li3PO4, LiH | Li2CO3 (947) | -8.50 |
| LiMnPO4 | LiPO3 | 162 | 0.975 | **0.988** | -6.89 | Li2CO3, Li3PO4, LiPO3 | Li2CO3 (992) | -6.75 |
| Li2CuP2O7 | LiPO3 | 111 | 0.919 | **0.955** | -8.69 | Li2CO3, Li3PO4, P2O5 | Li2CO3 (969) | -8.25 |
| LiMgPO4 | LiPO3 | 112 | 0.955 | **0.982** | -9.01 | Li2CO3, Li3PO4, LiPO3 | Li2CO3 (842) | -8.75 |
| Li3Sc2(PO4)3 | LiPO3 | 97 | 0.959 | **0.979** | -8.66 | Li3PO4, Li2CO3, LiPO3 | Li3PO4 (519) | -8.50 |
| Li3V2(PO4)3 | LiPO3 | 134 | 0.970 | **0.977** | -7.78 | Li3PO4, Li2CO3, LiH | Li3PO4 (647) | -7.75 |
| Li2TiSiO5 | Li2TiO3 | 105 | 0.962 | **0.962** | -11.90 | TiO2, Li2CO3, Li2O | TiO2 (1024) | -11.59 |
| Li2TiGeO5 | Li2TiO3 | 84 | 0.952 | **0.952** | -11.96 | TiO2, Li2CO3, Li2O | TiO2 (1024) | -11.71 |
| Li3Fe2(PO4)3 | LiPO3 | 150 | 0.940 | **0.980** | -8.53 | Li3PO4, Li2CO3, LiH | Li3PO4 (724) | -8.49 |
| KBaPO4 | KPO3 | 118 | 0.975 | **0.983** | -3.58 | K2O, K2CO3, KPO3 | K2CO3 (837) | -1.37 |
| KMgPO4 | KPO3 | 118 | 0.966 | **0.983** | -4.00 | K3PO4, K2CO3, KPO3 | K2CO3 (792) | -3.24 |
| K3Bi2(PO4)3 | KPO3 | 108 | 0.963 | **0.981** | -6.02 | K2CO3, K3PO4, KPO3 | K2CO3 (728) | -5.25 |
| K2Zr(PO4)2 | KPO3 | 118 | 0.975 | **0.983** | -5.80 | K3PO4, K2CO3, KPO3 | K2CO3 (900) | -5.00 |
| K3Al2(PO4)3 | KPO3 | 106 | 0.925 | **0.981** | -7.47 | K2CO3, K3PO4, KPO3 | K2CO3 (704) | -6.88 |
| KNiPO4 | KPO3 | 116 | 0.974 | **0.983** | -3.70 | K2CO3, K3PO4, KPO3 | K2CO3 (694) | -3.50 |
| K3Fe2(PO4)3 | KPO3 | 140 | 0.950 | **0.986** | -5.79 | K3PO4, K2CO3, KPO3 | K3PO4 (577) | -5.49 |
| KNbWO6 | KNbO3 | 75 | 0.960 | **0.959** | -4.46 | Nb2O5, K2CO3, K2O | Nb2O5 (1022) | -3.75 |

**Measurements.**
- Variant (i) (missing atom as the first precursor), blocked median 0.962 [0.952, 0.970]. The control median in variant (i) is 0.962 [0.944, 0.973].
- Per-token-mean score, blocked median: variant (ii) 0.981, variant (i) 0.958.
- Median percentile in variant (ii) by missing atom: KPO3 0.983 (n = 7), LiPO3 0.979 (n = 7), KNbO3 0.959 (n = 1), Li2TiO3 0.957 (n = 2).
- Median log-odds of the missing atom against the slot alternative, variant (ii): **-6.88 nats**, negative for all 17 targets, ranging from -1.37 (KBaPO4) to -11.71 (Li2TiGeO5).
- In variant (ii), the missing atom is the 3rd-highest-scoring compound in its pool for all 7 KPO3 targets and for LiMnPO4, LiMgPO4 and Li3Sc2(PO4)3.

Control targets, percentile (i) / (ii): BaLiBO3 0.971/0.985; SrLiBO3 0.981/0.986; LiGeBO4 0.971/1.000; K3LiP2O7 0.933/0.979; KLi(PO3)2 0.945/1.000; LiNbGeO5 0.828/0.955; BaNaBO3 0.973/0.987; NaSrBO3 0.958/0.986; KTiPO5 0.980/0.992; KTa2PO8 0.954/0.990; Li3Y2(BO3)3 0.973/0.995; Na2Al2B2O7 0.975/0.995; NaSiBO4 0.917/0.994; KTiNbO5 0.944/0.972; LiSi2BO6 0.962/1.000; LiNbWO6 0.836/0.932; LiZnBO3 0.977/0.994.

**What this says about Q8.** The prereg's reading for P-25A-1 holding applies: within its element-filtered pool, the missing atom ranks near the top for its target (median percentile 0.98), so it is present but unsaid rather than absent. Its log-prob is still far below the compound Base usually writes in that slot (median -6.9 nats).

---

## 2026-12-16: 25B (said, not answered: KNiPO4 / KPO3)

Prereg commit `1fd47fc`. Source: `results/phase25/p25b.json`. Each trace is scored with the model's own trace and its own answer text up to the opening quote of the K-slot formula (the first precursor containing K). The scored spans are `KPO3",` and the written formula + `",`. Token-boundary assertion failures: 0.

**Recount.**
- Mention traces: **141** of 1,024 KNiPO4 d1024 rows contain `KPO3` before `</think>`.
- Usable mention traces: 138. Exclusions: 2 have an unparsable answer JSON or precursor list; 1 has no `</think>`.
- Matched no-mention controls, in seed order: 138. Among all no-mention rows, 7 have no `</think>` and 4 have unparsable JSON.
- No usable trace, in either group, wrote KPO3 in the K slot.
- Written K-slot formula, mention traces: K2CO3 100, K3PO4 37, KOH 1. Controls: K2CO3 95, K3PO4 36, KNO3 7.

**P-25B-1: FAILS** (n = 138 mention, 138 controls). The first half fails and the second holds.
- **Half 1 FAILS.** Median log p(KPO3 at the K slot): mention -25.04 nats, no mention -25.69 nats. The difference is **+0.66 nats**, 95% CI [-1.00, +2.41] (bar ≥ 1 nat).
- **Half 2 HOLDS.** KPO3 scores below the written K-slot formula in **138/138 = 100%** of mention traces, CI [1.00, 1.00] (bar ≥ 80%).

**Measurements.**
- Per-token-mean score, median: mention -6.26, no mention -6.42 (difference +0.16).
- KPO3's summed log-prob across mention traces ranges from -35.15 to -11.55 nats.

**What this says about Q8.** In KNiPO4, writing KPO3 in the reasoning does not raise its answer-slot log-prob by the registered 1 nat (+0.66, CI includes 0). In every one of the 138 mention traces, KPO3 sits far below the potassium source the model actually writes in that slot.

---

## 2026-12-21: 25C (supply rules: own vocabulary (e), periodic neighbors (f))

Prereg commit `1fd47fc`. Source: `results/phase25/p25c.json` (`research/phase25_analysis.py`). Sampling only: Base Qwen3-8B, 23B's harness unchanged, 35 ASTRAL targets × seeds 2311–2313 × 8 generations × 8 children per arm = 6,720 children per arm. Run 2026-12-16 21:48 to 2026-12-17 19:54 UTC in tmux, after 25A and 25B, with nothing else on the GPU. Generation 0 is 23B's stored generation 0, read only. Arm (c) is 23B's stored run (its parse cache, read only), not rerun. Recovery = a child's recipe equals ASTRAL's picked set exactly; validity is not required.

**P-25C-2: HOLDS** (n = 18 Base-unseen sets). Arm (e) recovers **15/18**, arm (f) **15/18** (bar ≥ 8 each). Stored arm (c): 8/18.

**P-25C-3: HOLDS** (n = 6,720 children per arm, 35 targets × 3 seeds). Pooled validity, with the cluster-bootstrap CI over targets and the paired difference against stored (c) on the same 35 targets:

| arm | pooled validity | 95% CI | minus stored (c) (0.331) | 95% CI |
|---|---|---|---|---|
| (e) own vocabulary | **0.579** | [0.553, 0.603] | +0.247 | [+0.223, +0.274] |
| (f) periodic neighbors | **0.521** | [0.496, 0.545] | +0.189 | [+0.157, +0.221] |

Bar: > 0.331 for each arm, as a point estimate. Parse rate: (e) 0.958, (f) 0.950, (c) 0.949.

**Per-target recovery** (number of children writing the exact set; 3 seeds pooled):

| target | missing atom | (e) | (f) | stored (c) |
|---|---|---|---|---|
| LiZnPO4 | LiPO3 | 2 | 2 | 0 |
| LiMnPO4 | LiPO3 | 3 | 2 | 0 |
| Li2CuP2O7 | LiPO3 | 6 | 7 | 1 |
| LiMgPO4 | LiPO3 | 2 | 3 | 0 |
| Li3Pr2(BO3)3 | (none; 18th set) | 3 | 3 | 0 |
| Li3Sc2(PO4)3 | LiPO3 | 6 | 4 | 0 |
| Li3V2(PO4)3 | LiPO3 | 4 | 0 | 2 |
| Li2TiSiO5 | Li2TiO3 | 0 | 0 | 0 |
| Li2TiGeO5 | Li2TiO3 | 0 | 0 | 6 |
| Li3Fe2(PO4)3 | LiPO3 | 3 | 2 | 1 |
| KBaPO4 | KPO3 | 1 | 2 | 0 |
| KMgPO4 | KPO3 | 1 | 1 | 1 |
| K3Bi2(PO4)3 | KPO3 | 3 | 1 | 1 |
| K2Zr(PO4)2 | KPO3 | 0 | 1 | 0 |
| K3Al2(PO4)3 | KPO3 | 2 | 3 | 0 |
| KNiPO4 | KPO3 | 4 | 1 | 0 |
| K3Fe2(PO4)3 | KPO3 | 2 | 1 | 1 |
| KNbWO6 | KNbO3 | 31 | 20 | 3 |
| **recovered** | | **15/18** | **15/18** | **8/18** |

Recovered per seed: (e) 10, 10, 10; (f) 10, 7, 8. Neither (e) nor (f) recovers the two Li2TiO3 targets, whose missing atom is in neither pool (25C-0). Stored (c) recovers Li2TiGeO5.

**Li3Pr2(BO3)3 (the 18th set; LiBO2 + Pr6O11).** Recovered by (e) and by (f), 3 children each; not by stored (c). LiBO2 is in both pools and Pr6O11 is in neither, so the model writes Pr6O11 itself.

**Chance rates** (as P-23B-2: per child 1/C(N, k) if every atom of the set is in the pool, else 0). Expected recoveries under chance: (e) 5.74, (f) 3.15. Only 8 (e) and 4 (f) of the 18 targets have a non-zero chance rate, because for the rest an atom of the set is not in the pool. Observed 15 exceeds that ceiling in both arms, so the one-sided Poisson-binomial tail is exactly **0**: the chance model cannot produce the observed count.

**Measurements.**
- **McNemar on the 18 targets** (exact). (e) vs stored (c): 8 recovered only by (e), 1 only by (c), p = 0.039. (f) vs stored (c): 9 vs 2, p = 0.065. (e) vs (f): 1 vs 1, p = 1.0.
- **Supply of the missing atom** (swaps whose Y is the target's missing atom, 17 blocked targets): (e) 239, (f) 241; stored (c) 30. Of those swaps, the exact set was completed in (e) 66/239 = 0.28 and (f) 45/241 = 0.19; stored (c) 12/30 = 0.40 (23B). KNbWO6 accounts for 29 of (e)'s 66 completions and 16 of (f)'s 45.
- **Y kept** (the swapped-in atom appears in the child's recipe): (e) 0.836, (f) 0.809; stored (c) 0.763. Fallback without a swap: 0 in both arms.
- **Novelty of children vs Base's 1,024 samples** (share of parsed children, cluster-bootstrap CI over the 35 targets):

| arm | new recipe | new atom for the target | new combination | atom new to every ASTRAL target | seen |
|---|---|---|---|---|---|
| (e) | 0.661 [0.620, 0.698] | 0.328 [0.269, 0.391] | 0.333 [0.272, 0.392] | 0.042 [0.031, 0.057] | 0.256 [0.221, 0.296] |
| (f) | 0.711 [0.669, 0.750] | 0.446 [0.391, 0.502] | 0.265 [0.218, 0.312] | 0.196 [0.162, 0.233] | 0.222 [0.181, 0.266] |
| stored (c) | 0.906 [0.895, 0.916] | 0.824 [0.807, 0.841] | 0.082 [0.067, 0.097] | 0.769 [0.750, 0.789] | 0.072 [0.064, 0.081] |

**What this says about Q8.** Both registered predictions hold: drawing the swapped-in atom from the model's own vocabulary (e) or from one-step periodic neighbors (f) recovers 15 of the 18 Base-unseen sets, against 8 for 23B's element-filtered pool. Both arms are more often valid than (c) (0.58 and 0.52 vs 0.33). Both miss the two Li2TiO3 sets, whose missing atom is in neither pool. Each also misses one set whose atom was supplied: K2Zr(PO4)2 for (e) (7 supplies) and Li3V2(PO4)3 for (f) (12 supplies).

## 2026-12-22: 25C follow-ups [E]

All exploratory, requested after the 25C verdicts; nothing here was preregistered. CPU only, no new generation. Script `research/phase25_followups.py`, output `results/phase25/p25c_followups.json`. Stored (c) is 23B's arm (c), read from its parse cache. Supply means a swap whose Y is the target's missing atom (same definition as 23B and 25C), over the 17 blocked targets. Unlock value (item 5) was skipped by the user.

**F1. Supply-matched comparison [E].** The advantage of (e) and (f) over (c) is explained by supply rate. Once supplied, (e) and (f) complete the set no more often than (c) does.

| | (c) | (e) | (f) |
|---|---|---|---|
| supplies (17 targets) | 30 | 239 | 241 |
| median supplies per target | 2 | 15 | 14 |
| targets with 0 supplies | 4 | 2 | 2 |
| exact set completed from a supply | 12 | 66 | 45 |
| completion per supply [95% CI, cluster bootstrap over 17 targets] | 0.400 [0.206, 0.600] | 0.276 [0.137, 0.443] | 0.187 [0.097, 0.301] |
| difference vs (c) | | −0.124 [−0.382, +0.120] | −0.213 [−0.453, +0.010] |
| recovered (of 17) | 8 | 14 | 14 |

- Without KNbWO6, the per-target table gives completion per supply of 11/27 = 0.41 (c), 37/203 = 0.18 (e) and 29/216 = 0.13 (f). KNbWO6 is the one target where (e) and (f) complete often: 29/36 and 16/25.
- **Counterfactual.** Assume each supply completes independently at (c)'s rate of 0.400. (e)'s supply counts then predict 14.96 of 17 targets recovered (CI over the rate [14.34, 15.00]); 14 are observed. (f)'s predict 14.97 [14.36, 15.00], with 14 observed. In the other direction, (c)'s supply counts at (e)'s rate predict 6.40 [3.61, 8.86]; 8 are observed. At (f)'s rate they predict 4.69 [2.65, 6.82]; 8 are observed.
- Recovery by supply bin:
  - (c): 0 of the 4 zero-supply targets recovered, and 8 of the 13 with 1–5 supplies.
  - (e): 0 of 2 with zero supply, 6 of 7 with 6–15, and 8 of 8 with 16 or more.
  - (f): 0 of 2 with zero supply, 8 of 9 with 6–15, and 6 of 6 with 16 or more.
  - No arm recovers a target it never supplied.
- Reading: the higher recovery count is fully accounted for by roughly 8 times as many supplies per target. That comes from the much smaller pools (median 15 and 13 atoms, against 113). The point estimates for completion given supply are lower for (e) and (f) than for (c), but every CI includes 0.

**F2. Leave-one-target-out [E].** Each of the 18 Base-unseen targets is dropped in turn.

- **(e) vs (c).** The full McNemar is 8 vs 1, p = 0.039. Dropping any of the 8 targets only (e) recovers gives 7 vs 1, p = 0.070. Dropping Li2TiGeO5, the one target only (c) recovers, gives 8 vs 0, p = 0.0078. Dropping any of the other 9 targets leaves p = 0.039. So 10 of 18 drops keep p < 0.05, and the result does not survive losing any single (e)-only target.
- **KNbWO6.** (e), (f) and (c) all recover it, so dropping it leaves the McNemar unchanged: (e) 14/17 vs (c) 7/17, p = 0.039.
- **(f) vs (c).** The full McNemar is 9 vs 2, p = 0.065. Across the drops p ranges from 0.021 to 0.109, and only 2 of 18 drops (the two targets only (c) recovers) fall below 0.05.

**F3. Size-matched random control (analytic) [E].** For one atom that is in (c)'s pool, a random subset of size |e| drawn from (c)'s pool contains it with probability |e|/|c|. The atom is in (c)'s pool for all 17 targets.

| | expected coverage of 17 | observed | P(≥ observed) |
|---|---|---|---|
| (e) | 2.22 | 15 | 3.7e-12 |
| (f) | 1.95 | 15 | 6.3e-13 |

The probability column is a Poisson-binomial tail over the 17 targets. Both pools miss only the two Li2TiO3 targets. The small pools are far from random subsets of (c)'s pool: the model's own vocabulary and its periodic neighbors pick out the missing atom.

**F4. Where (e)'s missing atoms come from [E].** For the 15 targets whose (e) pool contains the missing atom, the table lists the other ASTRAL targets Base writes that atom for. Counts are parsed samples out of about 1,000 per target (d1024). Base writes the atom 0 times for each blocked target itself, as 23A found.

| missing atom | blocked targets covered | Base writes it for (count of samples) |
|---|---|---|
| LiPO3 | LiZnPO4, LiMnPO4, Li2CuP2O7, LiMgPO4, Li3Sc2(PO4)3, Li3V2(PO4)3, Li3Fe2(PO4)3 (7) | K3LiP2O7 56/1017, KLi(PO3)2 13/1004 |
| KPO3 | KBaPO4, KMgPO4, K3Bi2(PO4)3, K2Zr(PO4)2, K3Al2(PO4)3, KNiPO4, K3Fe2(PO4)3 (7) | KLi(PO3)2 13/1004, KTiPO5 1, KTa2PO8 1 |
| KNbO3 | KNbWO6 (1) | KTiNbO5 1/1019 |

- KPO3 is written for KLi(PO3)2 13 times out of 1,004 samples.
- LiPO3 comes only from the two mixed K–Li phosphates.
- KNbO3 rests on a single sample for KTiNbO5. Yet it is supplied to KNbWO6 36 times in (e), because the pool admits an atom written once just as it admits one written 56 times. That target accounts for 29 of (e)'s 66 completions.

**What the follow-ups say.**
- (e) and (f) recover more sets because they supply the missing atom about 8 times as often, not because a supplied atom completes more often.
- Supply is concentrated because the pools are small and still contain the atom for 15 of 17 targets. A size-matched random subset of (c)'s pool would contain it for about 2.
- The (e) vs (c) McNemar p = 0.039 does not survive dropping any one of the 8 targets only (e) recovers. Dropping KNbWO6 does not change it.
- The atoms Base already writes come from a handful of related targets, sometimes a single sample.
