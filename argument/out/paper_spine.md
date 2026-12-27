# Paper spine generated from the argument object

Each section is a claim. Height in the 3D view = credence. Evidence is sorted by effective weight
(strength x data quality x validity after bugs). Edit the JSON, rerun, and this outline changes.

##  Innovation = new x better; MIRA measures both halves
Credence 0.06 (not defensible).
Limits (assumptions): 'Better' is a single scalar

### 1. NEW: the model only reweights; new recipes come from outside
Credence 0.25 (not defensible).

#### 1.1. RL reweights inside base support; adds no recipes
Credence 0.48 (contested).
Evidence for: RL paid to explore: new recipes 10.1% vs floor 16.1% [PHASE22_RESULTS.md P-22C-1] (w=0.45); Yue et al.: RLVR sharpens [arXiv 2504.13837] (w=0.40); pass@k: +1.0 pt, bar 5 (sharpening) [finding 4; DECISIONS row 1] (w=0.31); P-26-1 holds: on its own training compounds RL adds no recipes beyond visit-order chance (second-half new recipes E1-full 83 vs null 98 [85,112]; 22C-1 91 vs 88 [75,100]); Phase 12 and E1 below the null [docs/phases/PHASE26_RESULTS.md; results/phase26/p26.json P-26-1] (w=0.26); New-recipe rate flat over checkpoints [finding 33] (w=0.23); E1: richer reward still only reweights [finding 30] (w=0.22); Invisible Leash [arXiv 2507.14843] (w=0.20); RL beta_atoms <= SFT-on-own-samples (P-23A-4 holds; CIs overlap) [PHASE23_RESULTS.md P-23A-4] (w=0.16); GDPO redistributes inside RS-SFT support [finding 26] (w=0.15); ~2 sets per group; temperature no lever [finding 2] (w=0.12); 26 measurements: newcomers (first seen at visit >= 2) not lifted beyond shuffle in E1-full (0.033 vs 0.039) or 22C-1 (0.043 vs 0.044), lifted in E1 (0.065 vs 0.050, p=0.019); new recipes per visit fall by third (E1-full 1.50, 0.57, 0.39), no null [docs/phases/PHASE26_RESULTS.md; results/phase26/p26.json measurements] (w=0.07)
Evidence against: ProRL: expansion at long scale [ProRL] (w=0.30); [E] Old Phase 12 RL wrote the missing ingredient for 2 of the 17 blocked compounds, one answer each (Li3V2(PO4)3, Li2TiSiO5) [results/phase20/_astral_dump_phase12_ckpt300_t09.json] (w=0.13); Two runs were still moving at step 300: E1-full 6.0, 9.3, 14.7% (start 16.1%); old E1 9.3, 9.5, 10.0% [PHASE20_RESULTS.md P-20-2; results/support_growth_by_checkpoint.json] (w=0.10); Phase 12: hits 10 -> 14/35 [finding 22] (w=0.09); Reach test inconclusive: RL -0.084 [-0.236, +0.268]; neither SFT step clears 0 (P-20-3 fails) [PHASE20_RESULTS.md P-20-3; results/phase20/p20_3_final.json] (w=0.07); 'RL reaches unreachable recipes' (withdrawn) [finding 34] (w=0.00)
Limits (assumptions): QLoRA on one 8B model is representative; Absent from a 200-sample reference = cannot write; What RL does on compounds it never trained on = what it does on the ones it did; 4,800 answers per RL run (42 per training compound) is enough RL to judge; One training seed per model is representative
Caveats (bugs touching this evidence): HF T=1.0 vs vLLM T=0.9 samples mixed (2026-11-17); Probability tail biased up to ~1.7M x (2026-10-28); Every SFT before Phase 20 truncated (2026-11-16)

#### 1.2. SFT on own samples adds no support
Credence 0.64 (contested).
Evidence for: Phase 20: full SFT adds no support (P-20-1 fails) [PHASE20_RESULTS.md] (w=0.52)
Evidence against: E3: self-distillation adds recipes (old) [finding 31] (w=0.08)
Limits (assumptions): One training seed per model is representative
Caveats (bugs touching this evidence): HF T=1.0 vs vLLM T=0.9 samples mixed (2026-11-17); Every SFT before Phase 20 truncated (2026-11-16)

#### 1.3. New support must come from outside the model
Credence 0.81 (strong).
Evidence for: Search adds +7.2 pts new recipes, hits flat [PHASE22_RESULTS.md P-22A-1/2] (w=0.45); Phase 20 headline: support from outside [claude/PHASE20_STATUS.md] (w=0.33); RL paid to explore: new recipes 10.1% vs floor 16.1% [PHASE22_RESULTS.md P-22C-1] (w=0.33); DB-atom swap (c) recovers 8/18 Base-unseen ASTRAL sets; mutation (a) 1 (P-23B-1 holds) [PHASE23_RESULTS.md P-23B-1] (w=0.21); Base n=1,024: 17/35 sets (bar 18) [PHASE22_RESULTS.md P-22D-1] (w=0.18); Globally new atoms >1% for corpus SFT and search (P-23A-2 fails) [PHASE23_RESULTS.md P-23A-2] (w=0.16)
Evidence against: Own-vocabulary (e) and periodic-neighbor (f) supply each recover 15/18 Base-unseen ASTRAL sets vs stored (c) 8/18 (P-25C-2 holds) [PHASE25_RESULTS.md P-25C-2; results/phase25/p25c.json] (w=0.12)
Limits (assumptions): Absent from a 200-sample reference = cannot write

### 2. BETTER: no available judge agrees with the lab
Credence 0.25 (not defensible).

#### 2.1. No judge beats a carbonate heuristic on lab data
Credence 0.62 (contested).
Evidence for: ARROWS3: no judge beats 'avoid carbonates' [finding 27] (w=0.46); PG tie stratum: checker 0.513 [0.413,0.611], n=77; finding 34 does not replicate (P-24-4 fails) [docs/phases/PHASE24_RESULTS.md P-24-4] (w=0.36); PG matched T: no judge beats carbonate rule (P-24-1 holds, uninformative: n=86, CI uppers to +0.14) [docs/phases/PHASE24_RESULTS.md P-24-1] (w=0.14); [E] PG Tammann-normalized arm: judges 0.62-0.64 but below 'hotter' 0.77; they pick the hotter recipe 75-79% [docs/phases/PHASE24_RESULTS.md secondary arm [E]] (w=0.09); 22B: every judge at chance (0.49-0.52) [PHASE22_RESULTS.md] (w=0.06); Ranker v2 gate: 21/35, bar 24 [finding 19; DECISIONS row 6] (w=0.05); Comparator: zero power on ASTRAL pairs [finding 23] (w=0.02)
Evidence against: Tie stratum: only 5-ch checker beats chance (0.584) [finding 34] (w=0.24)
Limits (assumptions): Judges must be scored on whole recipes; Compare routes at the same temperature
Caveats (bugs touching this evidence): 22B design: empty tie stratum, confounded training (2026-12-02); Comparator C7 scale: 99.99% of margins (2026-09-19); ASTRAL label = precursor class (confound) (2026-09-19)

#### 2.2. RL optimizes a correct but wrong construct
Credence 0.71 (defensible).
Evidence for: Carbonate shift real, wrong construct [finding 24] (w=0.20); Policy shift is class-based, yield-blind [finding 28] (w=0.17); Ammonium avoidance is a solver bug [finding 25] (w=0.07)
Caveats (bugs touching this evidence): Every SFT before Phase 20 truncated (2026-11-16)

#### 2.3. Public lab data is too small to judge a judge
Credence 0.57 (contested).
Evidence for: PG matched T: no judge beats carbonate rule (P-24-1 holds, uninformative: n=86, CI uppers to +0.14) [docs/phases/PHASE24_RESULTS.md P-24-1] (w=0.36); Altrove: temperature carries rankings [arXiv 2611.22623] (w=0.30); A-Lab correction: noisy XRD labels [Nature 2026] (w=0.30); Tie stratum: only 5-ch checker beats chance (0.584) [finding 34] (w=0.18); PG matched T: paper DFT reaction energy ranks at chance, 0.529 [0.430,0.627] (P-24-2 fails) [docs/phases/PHASE24_RESULTS.md P-24-2] (w=0.18); Comparator: zero power on ASTRAL pairs [finding 23] (w=0.09); 22B: every judge at chance (0.49-0.52) [PHASE22_RESULTS.md] (w=0.07)
Limits (assumptions): Public lab data only; Judges must be scored on whole recipes
Caveats (bugs touching this evidence): 22B design: empty tie stratum, confounded training (2026-12-02); Comparator C7 scale: 99.99% of margins (2026-09-19)

## Outside the spine (candidates, side results)

### - New recipes recombine known atoms; new atoms need outside supply
Credence 0.90 (strong).
Evidence for: DB-atom swap (c) recovers 8/18 Base-unseen ASTRAL sets; mutation (a) 1 (P-23B-1 holds) [PHASE23_RESULTS.md P-23B-1] (w=0.29); Search's new recipes: 37% bring a new atom (P-23A-1 fails) [PHASE23_RESULTS.md P-23A-1] (w=0.27); 17/18 Base-unseen ASTRAL sets blocked by one atom; 15 of those atoms Base writes for other targets [PHASE23_RESULTS.md 23A] (w=0.22); [E] Needed atom supplied at pool base rate (30 vs 29 expected); model completes the set 12/30 [PHASE23_RESULTS.md 23B [E]] (w=0.21); (c) recovery 8 vs 0.58 expected under random-set chance, p=3e-8 (P-23B-2 holds) [PHASE23_RESULTS.md P-23B-2] (w=0.17); Unfiltered DB swap (d) recovers 0/18, 98% invalid; element filter is what works (McNemar p=0.008) [PHASE23_RESULTS.md 23B (c) vs (d)] (w=0.12)
Evidence against: Search's Heaps exponents are lower than the floor's (P-23A-3 fails) [PHASE23_RESULTS.md P-23A-3] (w=0.11); Own-vocabulary (e) and periodic-neighbor (f) supply each recover 15/18 Base-unseen ASTRAL sets vs stored (c) 8/18 (P-25C-2 holds) [PHASE25_RESULTS.md P-25C-2; results/phase25/p25c.json] (w=0.08)

### - Corpus SFT trades away base capabilities
Credence 0.68 (defensible).
Evidence for: SFT redistributes capability by stratum [finding 10] (w=0.16); Corpus SFT destroys a base capability [finding 16] (w=0.15); RS-SFT retains base hits (10/35) [finding 18; DECISIONS row 8] (w=0.07)
Caveats (bugs touching this evidence): Every SFT before Phase 20 truncated (2026-11-16)

### - The missing atom is in the model but never joined to the target (association, not vocabulary)
Credence 0.63 (contested).
Evidence for: Missing atom ranks at median percentile 0.981 [0.972, 0.983] of its element-filtered pool, n=17 (P-25A-1 holds) [PHASE25_RESULTS.md P-25A-1; results/phase25/p25a.json] (w=0.25); Missing atom vs slot alternative: median log-odds -6.88 nats, negative for 17/17 [PHASE25_RESULTS.md 25A measurements; results/phase25/p25a.json] (w=0.10); Own-vocabulary (e) and periodic-neighbor (f) supply each recover 15/18 Base-unseen ASTRAL sets vs stored (c) 8/18 (P-25C-2 holds) [PHASE25_RESULTS.md P-25C-2; results/phase25/p25c.json] (w=0.08); [E] 25C supply-matched: (e)/(f) supply the missing atom ~8x as often as (c) (239/241 vs 30); completion per supply is not higher (0.28, 0.19 vs 0.40, CIs of the difference include 0); at (c)'s rate, (e)'s supply predicts 15.0 of 17 recovered, 14 observed: the gain is fully explained by supply [PHASE25_RESULTS.md 25C follow-ups [E]; results/phase25/p25c_followups.json F1] (w=0.08); [E] 25C size-matched random control: a random size-|e| subset of (c)'s pool would contain the missing atom for 2.22 of 17 targets (f: 1.95); observed 15 for both, P=3.7e-12 / 6.3e-13 [PHASE25_RESULTS.md 25C follow-ups [E]; results/phase25/p25c_followups.json F3] (w=0.08); Pooled validity (e) 0.579 [0.553, 0.603], (f) 0.521 [0.496, 0.545] vs stored (c) 0.331 (P-25C-3 holds) [PHASE25_RESULTS.md P-25C-3; results/phase25/p25c.json] (w=0.06); [E] 25C provenance: (e)'s missing atoms are written by Base only for a few related targets: LiPO3 for K3LiP2O7 (56) and KLi(PO3)2 (13); KPO3 for KLi(PO3)2 (13), KTiPO5 (1), KTa2PO8 (1); KNbO3 for KTiNbO5 (1); 0 times for each blocked target [PHASE25_RESULTS.md 25C follow-ups [E]; results/phase25/p25c_followups.json F4] (w=0.04)
Evidence against: Mentioning KPO3 in reasoning raises its answer-slot log-prob +0.66 nats [-1.00, +2.41] (bar 1); below written K source in 138/138 (P-25B-1 fails) [PHASE25_RESULTS.md P-25B-1; results/phase25/p25b.json] (w=0.10); [E] Offered the missing atom, the model keeps it about as often as any other offer: within the 15 blocked compounds that were ever offered it, 0.82 vs 0.77 (e) and 0.80 vs 0.76 (f); paired diff +0.04 [-0.04, +0.12] and +0.03 [-0.02, +0.09]; without offers already in a parent +0.06 [-0.02, +0.14] and +0.05 [-0.00, +0.11]. 25C shows the model follows an offer, not that it recognizes the right ingredient [PHASE27_RESULTS.md 27C steps 1, 2, 4; results/phase27/p27c.json] (w=0.08)
Limits (assumptions): The missing atom's rank, scored with its partner already written, reflects what the model would say

### - On the compounds RL trained on, it moves weight toward recipes with higher advantage (sign tested; proportionality and size not tested)
Credence 0.59 (contested).
Evidence for: P-26-2 holds: log-share change rises with first-half advantage beyond the shuffle (observed minus shuffled slope E1-full 0.180 [0.096,0.272], 22C-1 0.197 [0.119,0.282]; secondaries 0.156, 0.136) [docs/phases/PHASE26_RESULTS.md; results/phase26/p26.json P-26-2] (w=0.33)
Limits (assumptions): One training seed per model is representative

### - SFT and RL write different update signatures
Credence 0.51 (contested).
Evidence for: Phase 19: RL written later (19E-1 holds) [PHASE19_RESULTS.md] (w=0.26); SFT and RL leave different signatures [finding 34] (w=0.22)
Evidence against: On the calibrated range every step's slope is positive, SFT and RL alike: the SFT-vs-RL signature does not hold [REVIEW_RESULTS.md check 2; results/review/c_calibrated_range.json] (w=0.33); Phase 18: 18A-1, 18B-1, 18C-1 fail [PHASE18_RESULTS.md] (w=0.13)
Caveats (bugs touching this evidence): Every SFT before Phase 20 truncated (2026-11-16)

### - Reward capacity was not the limit on new recipes
Credence 0.51 (contested).
Evidence for: Ranker capacity 46.3% [finding 32] (w=0.32); E1: richer reward still only reweights [finding 30] (w=0.12)
Evidence against: Reward capacity 14% [CLAUDE.md finding 1] (w=0.08)
Limits (assumptions): 4,800 answers per RL run (42 per training compound) is enough RL to judge
Caveats (bugs touching this evidence): HF T=1.0 vs vLLM T=0.9 samples mixed (2026-11-17); Every SFT before Phase 20 truncated (2026-11-16)

### - M1 (missing piece: absent, unjoined or unsaid; what supply closes it) is the paper's highest-priority central question
Credence 0.47 (contested).
Evidence against: M1 first-rank acceptability b1 0.007; highest Q3 0.262 (P-25P-1 fails; internal decision support) [results/priority/REPORT.md P-25P-1; results/priority/stage2.json] (w=0.05)

### - With thinking on, the model writes the textbook ingredient more often than with thinking off
Credence 0.18 (not defensible).
Evidence against: P-27A-1 fails: mean effect (textbook share ON minus OFF) over 35 compounds -0.079 [-0.176, +0.020]; bar was >= +0.05 with CI above 0. Point estimate is in the opposite direction (25 compounds lower ON, 9 higher, 1 tied) [PHASE27_RESULTS.md 27A; results/phase27/p27a.json P-27A-1] (w=0.33); P-27A-5 fails, in the opposite direction: on answers whose every ingredient is recognized, mean effect -0.129 [-0.203, -0.054], n = 35 compounds, none dropped; CI entirely below 0 [PHASE27_RESULTS.md 27A; results/phase27/p27a.json P-27A-5] (w=0.33); P-27A-2 fails: on the 21 non-hint compounds, mean effect -0.023 [-0.149, +0.118] [PHASE27_RESULTS.md 27A; results/phase27/p27a.json P-27A-2] (w=0.11)

### - Learned judges do not beat hand-built ones
Credence 0.12 (not defensible).
Evidence for: PG matched T: no judge beats thermo rule (P-24-3 holds, uninformative) [docs/phases/PHASE24_RESULTS.md P-24-3] (w=0.09); 22B: every judge at chance (0.49-0.52) [PHASE22_RESULTS.md] (w=0.06)
Evidence against: ARROWS3: data-updated physics judge finds routes [Nat. Commun. 2023] (w=0.50); Walters 2026: learned model beats Tammann [arXiv 2611.23527] (w=0.50)
Limits (assumptions): Judges must be scored on whole recipes
Caveats (bugs touching this evidence): 22B design: empty tie stratum, confounded training (2026-12-02)

### - The judge, not generation, is the bottleneck
Credence 0.10 (not defensible).
Evidence for: Math discovery works with exact verifiers [Lean-certified proof, Nov 2026] (w=0.40); Hardening: capacity 17.7%, bar 40% [finding 9; DECISIONS row 2] (w=0.20); Low-T objective: 23.8%, just under bar [finding 15; DECISIONS row 3] (w=0.12)
Caveats (bugs touching this evidence): Every SFT before Phase 20 truncated (2026-11-16)
