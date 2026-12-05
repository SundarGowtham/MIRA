# Phase 23 results

Pre-registration: `docs/phases/PHASE23_PREREG.md`, written 2026-12-04 from `misc/PHASE23_PROMPTS.md` Part 2 before any Phase 23 number was computed (blob `7efb72f3`). Every analysis waits until that blob is committed, and every results JSON records `prereg_commit`. Anything decided after that commit is labeled **[E]**. RL = on-policy GDPO; SFT = supervised training on a fixed set.

---

## 2026-12-04: Stage 0 (inventory, code, pools)

Code: `research/phase23_common.py` (provenance, condition bins, pools), `research/phase23_prompts.py` (the fixed swap prompt for arms c and d, saved before generation), `data_curation/phase23_search.py` (23B; reuses 22A's harness), `research/phase23_analysis.py` (parse caches, 23A, 23B), `scripts/run_phase23_chain.sh` + `scripts/phase23_stages/` (GPU: gate, 23B run, 23B analysis), `scripts/run_phase23_cpu_23A.sh` (CPU: parse, 23A).

**Inventory: every 23A source exists.** Parsed rows (parse cache `runs/phase23/cache/`):

| source | rows | parsed |
|---|---|---|
| Base d1024, ASTRAL (reference) | 35,840 | 35,557 |
| Base 232, held-out (reference) | 9,280 | 9,086 |
| Base floor (80/target) | 6,000 | 5,916 |
| 22A-F (gen 0 + arm F) | 6,000 | 5,812 |
| 22A-R (gen 0 + arm R) | 6,000 | 5,846 |
| E1-full @100 / 200 / 300 | 2,400 each | 2,380 / 2,373 / 2,371 |
| 22C-1 @100 / 200 / 300 | 2,400 each | 2,390 / 2,389 / 2,389 |
| `sft-rssft-full` n32 | 2,400 | 2,384 |
| Corpus SFT (`sft-corpus-full`) n32 | 2,400 | 2,288 |

**23B pools** (element sets only; `data/novelty/phase23/pool_sizes.json`): arm (c) 68–163 compounds per target (median 108); arm (d) 4,583–8,747 (median 7,268). Every atom of the 18 Base-unseen ASTRAL sets (LiPO3, KPO3, LiBO2, Pr6O11, Li2TiO3, KNbO3 and their oxide partners) is in the Materials Project formula set.

**Choices the spec leaves open, fixed in the prereg before computing:** hottest-step condition bin; (c)'s pool also requires ≥ 1 target cation (as (d)'s does), so (c) and (d) differ only in the element-subset filter; generation 0 shared by the three arms within a seed (21,840 calls, not 25,200); recovery counted on children only; chance rate = 1/C(N, k) per child for the exact set, Poisson-binomial tail over the 18 targets.

**Argument object:** Q8 (subquestion of Q2), candidate claim `C_atoms`, dataset `D_MP`, method `M_dbatom`, experiments `X_atoms`, `X_ops`, `X_xfer` added before the runs; rebuilt. Planner swing: X_atoms 0.364, X_ops 0.333, X_xfer 0.175; all three classify as `first` on Q8.

**Gate S23: PASS** (`runs/phase23/gate_s23.json`). Seed 2311, 2 ASTRAL targets (LiZnPO4, LiMnPO4), generation 0 (32 calls, parse 32/32) + one child generation per arm (16 children each): parse 1.00 in every arm (bar 0.70); valid 1.00 (a), 0.50 (c), 0.00 (d); median completion tokens 4,705 / 5,876 / 5,150; the swapped-in compound kept in 12/16 (c) and 14/16 (d) children. Full 23B run launched 2026-12-04 ~15:45 UTC in tmux `phase23_chain`.

---

## 2026-12-05: 23A (novelty decomposition and Heaps curves)

Prereg committed at `6c9516d` (blob `7efb72f3`). Source: `results/phase23/p23a.json`, figure `results/phase23/heaps.png`. Reference: Base d1024 (ASTRAL), Base 232 (held-out). CIs: cluster bootstrap over targets, 10,000 draws.

**P-23A-1: FAILS.** 22A-F's 81 distinct new recipes on held-out targets: type 2 (new combination) **63.0%** [43.5, 77.2], type 1 (new atom) **37.0%** [22.8, 56.5]; bars were ≥ 80% and ≤ 10%. Sample-weighted: 54.1% / 45.9%. Search's new recipes are not mostly recombinations: more than a third bring an atom Base never wrote for that target.

**P-23A-2: FAILS.** Share of parsed samples containing a globally new atom exceeds 1% in five method × set cells: corpus SFT held-out 3.8% and ASTRAL 1.9%, 22A-R held-out 2.4%, 22A-F held-out 2.0%, 22C-1 @100 held-out 1.2%. Every other cell is ≤ 1% (Base floor 0.3% / 0.0%; `sft-rssft-full` 0.9% / 0.0%; E1-full @300 0.6% / 0.1%).

**P-23A-3: FAILS**, in the opposite direction from the prediction. Median β, 22A-F minus floor, all 75 targets: recipes **−0.086** [−0.134, −0.032], atoms **−0.087** [−0.117, −0.065]. Both CIs exclude 0, both negative; the same holds on each target set separately. [E] Final distinct counts per target over 80 calls (median, Base floor vs F vs R): recipes 7 / 7 / 7, atoms 10 / 7 / 8. Search's distinct-recipe curve is flatter than the floor's and its atom vocabulary is smaller, because ~78% of children copy a parent (22A). Its higher new-vs-reference share (22A) comes from a narrower set of recipes that sits further from Base's reference, not from faster discovery.

**P-23A-4: HOLDS** (point estimates). Median β_atoms: E1-full @300 0.217, 22C-1 @300 0.199, `sft-rssft-full` 0.234. The paired differences' CIs include 0 (E1-full −0.017 [−0.049, +0.034]; 22C-1 −0.034 [−0.078, +0.021]). On ASTRAL alone E1-full's 0.261 is above SFT's 0.235.

**Decomposition** (share of parsed samples, %; held-out / ASTRAL):

| method | new atom | new combination | new conditions | seen |
|---|---|---|---|---|
| Base floor | 1.0 / 0.2 | 1.0 / 0.4 | 6.1 / 3.2 | 92.0 / 96.1 |
| 22A-F | 4.2 / 3.1 | 5.0 / 5.4 | 14.3 / 6.9 | 76.5 / 84.5 |
| 22A-R | 4.5 / 1.7 | 8.8 / 5.8 | 14.9 / 8.0 | 71.8 / 84.5 |
| E1-full @300 | 1.0 / 0.4 | 0.8 / 1.0 | 9.0 / 4.4 | 89.3 / 94.3 |
| 22C-1 @300 | 1.0 / 0.5 | 0.6 / 0.6 | 9.8 / 5.2 | 88.5 / 93.6 |
| `sft-rssft-full` | 1.2 / 0.1 | 1.1 / 0.4 | 6.9 / 5.7 | 90.8 / 93.8 |
| Corpus SFT | 6.4 / 3.4 | 3.4 / 2.0 | 19.7 / 19.1 | 70.4 / 75.6 |

(E1-full and 22C-1 @100/200 are in the JSON; all within ~1 point of @300 on types 1–2.)

- RL at every checkpoint sits on Base's floor for new atoms and new combinations; what it changes is conditions (new-conditions share 9–10% held-out vs the floor's 6.1%).
- Corpus SFT, which trained on outside data, is the method with the most new atoms (6.4% held-out) and the most new conditions (~19%). Search comes second.
- Literature check on new (target, atom) pairs: 22A-F 72% (held-out) / 67% (ASTRAL) are in `data/sft_v3` or Kononova; corpus SFT 63% / 30%; RL and `sft-rssft-full` 33–63% on 1–12 pairs.

**ASTRAL's 18 Base-unseen sets (measurement).** 17/18 need an atom Base never proposed for that target in 1,024 samples: LiPO3 (7 targets), KPO3 (7), Li2TiO3 (2), KNbO3 (1). The exception is Li3Pr2(BO3)3: Base proposed both LiBO2 and Pr6O11 for it, never together. For 15 of the 17, Base does propose the missing atom for **another** target, so it is in Base's global vocabulary but not in that target's. Li2TiO3 is never proposed as a precursor for its two targets; 22D found it only as a listed competing phase. KPO3 is tagged "in no literature corpus" by the normalized-formula check. That may reflect how Kononova writes potassium metaphosphate, not true absence; this was not checked further.

**What this says about Q8.** New recipes from search and from corpus SFT are not just new combinations of a fixed set of atoms: about 40% bring new atoms, mostly atoms that exist in the literature. RL and SFT on own samples add almost no atoms or combinations; their novelty is in conditions. The ASTRAL sets Base misses are almost all blocked by one atom per target, and that atom is usually one Base writes elsewhere. 23B tests whether supplying it directly helps.

<!-- results entries appended below as blocks finish -->

---

## 2026-12-05: 23B (search operators: LLM mutation vs database-atom swap)

Prereg commit `6c9516d` (blob `7efb72f3`). Source: `results/phase23/p23b.json`; [E] detail `results/phase23/p23b_e_recovery.json` (`research/phase23_e_recovery.py`). 35 ASTRAL targets × 3 seeds (2311–2313) × 8 generations × 8 children per arm = 6,720 children per arm, plus a shared generation 0 (1,680 samples, parse 0.99, no unseen set recovered). Recovery = any child's recipe equals ASTRAL's picked set exactly. Validity is not a condition for recovery, as registered.

**P-23B-1: HOLDS.** Of the 18 Base-unseen sets, arm (c) (database-atom swap, element-subset pool) recovers **8**: Li2CuP2O7, Li3V2(PO4)3, Li2TiGeO5, Li3Fe2(PO4)3, KMgPO4, K3Bi2(PO4)3, K3Fe2(PO4)3, KNbWO6. Arm (a) (22A mutation prompt) recovers **1**, Li3Pr2(BO3)3: the one set whose two atoms Base already wrote for that target, never together. Per seed, (c) recovers 3 / 4 / 4; Li2TiGeO5 and KNbWO6 each recur in two seeds and Li3V2(PO4)3 in two.

**P-23B-2: HOLDS.** Under the registered chance model (a uniform random k-set from the pool), (c) would recover 0.58 targets; observed 8, one-sided Poisson-binomial p = **3.0 × 10⁻⁸**.

**(c) vs (d), the key measurement (not predicted).** Arm (d) (any compound with ≥ 1 target cation, pools of 4,583–8,747) recovers **0** (chance 1.4 × 10⁻⁴). On the 18 targets, c-only 8, d-only 0, exact McNemar p = 0.0078. The element-subset filter is what makes the swap work.

| arm | children | parse | valid (ranker v2 gates) | Y kept | unseen sets recovered | ASTRAL sets hit, all 35 |
|---|---|---|---|---|---|---|
| a, mutation | 6,720 | 0.98 | **0.957** | n/a | 1 | 11 |
| c, DB swap (element subset) | 6,720 | 0.95 | **0.331** | 0.76 | **8** | **21** |
| d, DB swap (any) | 6,720 | 0.99 | **0.019** | 0.87 | 0 | 8 |

Validity is stable across seeds (a 0.954–0.961; c 0.325–0.338; d 0.016–0.021). All 16 (c) children and all 3 (a) children that hit an unseen set pass the gates.

**Novelty of children** (share of parsed children vs the d1024 reference; cluster bootstrap CI over targets):

| arm | new atom | new combination | new conditions | seen | globally new atom |
|---|---|---|---|---|---|
| a | 2.2% | 8.1% | 8.0% | 81.7% | 0.5% |
| c | 82.4% | 8.2% | 2.2% | 7.2% | 76.9% |
| d | 97.3% | 1.3% | 0.4% | 1.0% | 96.3% |

Median Heaps β (atoms / recipes): a 0.147 / 0.392, c 0.613 / 0.923, d 0.812 / 0.949. Every pairwise difference's CI excludes 0. Arm (a)'s β_atoms, 0.15, is below 22A's floor-era values: the mutation prompt barely adds atoms.

**[E] Where the 8 recoveries come from** (post-hoc, `p23b_e_recovery.json`):
- In (c), on the 18 unseen targets, a swap offered the missing atom (LiPO3, KPO3, Li2TiO3, KNbO3) **30 times**. If Y is uniform over the pool, the expected count is **29.0**. Supply happens at the pool's base rate, about 1 per 115 children per target.
- Given the atom, the model kept it 25/30 times and wrote ASTRAL's exact set **12/30** times, covering all 8 recovered targets.
- 4 more recovering children (Li2TiGeO5 ×2, KNbWO6 ×2) had a different Y. Each target is also recovered through a supplied atom.
- So the registered chance model is a weak null. Supplying the atom is chance at the pool's rate. What the model adds is completing the set once the atom is in hand, about 40% of the time.
- Arm (d) had an expected supply of ~0.5 needed atoms per run. Its 0 is what its pool size predicts, and 98% of its children fail the gates.
- 10 unseen targets had the atom supplied 0–3 times and were not recovered. Recovery looks supply-limited; more children or a pool weighted toward atoms Base writes for other targets is the obvious lever. Untested.

**What this says about Q8.** Base misses these ASTRAL sets because a missing atom blocks them, not because it cannot assemble them. Supply the atom from outside the model, from an element-filtered database pool, and the model writes the full set at about 40% per supply. That takes 8 of 18 never-written sets from zero, against 1 for LLM mutation. Unfiltered supply (d) is mostly noise: 98% invalid, no recoveries. The price of (c) is validity, 0.33 vs 0.96. This supports `C_atoms` and `C_outside` within search. It says nothing about training. 23C (transfer) is still held for direction.
