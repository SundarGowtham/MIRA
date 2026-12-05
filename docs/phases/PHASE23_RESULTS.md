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

<!-- results entries appended below as blocks finish -->
