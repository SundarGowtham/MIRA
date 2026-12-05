# Phase 23 pre-registration: where do new precursors ("atoms") come from?

Written 2026-12-04, before any Phase 23 number is computed. Source spec:
`misc/PHASE23_PROMPTS.md` Part 2. The predictions below are copied verbatim
from it. Everything under "Fixed definitions" and "Implementation choices"
was fixed by the coding agent before reading any output, where the spec left
it open. Anything decided after this file is committed is labeled **[E]** in
`docs/phases/PHASE23_RESULTS.md`. RL = on-policy GDPO; SFT = supervised
training on a fixed set.

Argument object: question **Q8** ("Where do new precursors come from?") with
experiments `X_atoms` (23A), `X_ops` (23B) and `X_xfer` (23C, held), added to
`argument/mira_argument.json` before running, per `argument/SCHEMA.md` §7.

---

## Fixed definitions

- **Atom**: one precursor compound, normalized by
  `research/support_growth_by_checkpoint.py::precset_of`
  (`SynthesisValidator._normalize_formula` on each precursor formula), the
  helper 22A/22D used. No new normalizer.
- **Recipe**: a precursor set, `precset_of(route)` (sorted tuple of atoms).
- **Parsed sample**: `core.reward.parse_completion` returns a route with at
  least one precursor. Shares are over parsed samples; parse rates are
  reported separately.
- **Conditions**: (temperature bin, time bin) of the sample's **hottest
  heating step**: T = max over operations of `conditions.heating_temperature`;
  temperature bin = floor(T / 100 °C); time = that step's longest
  `heating_time` (h), binned {≤ 4 h, 4–12 h, > 12 h}. Missing T or time →
  bin `na` (an `na` bin counts as a bin like any other).
- **Reference for a target**: atoms, recipes and (recipe, condition-bin)
  pairs in Base's samples for that target. ASTRAL targets: Base n = 1,024
  (`data/novelty/phase22/d1024_astral.jsonl`; recipes cached in
  `results/phase22/_recipes_d1024_astral.json`). Held-out targets: Base's
  232-sample reference (`data/novelty/base_reference_heldout.jsonl`, all
  232 rows).
- **Novelty type** of each parsed output sample for its target:
  1. **new atom**: contains ≥ 1 atom absent from the target's reference.
     **Globally new atom**: absent from the union of all 75 targets'
     references (ASTRAL d1024 ∪ held-out 232).
  2. **new combination**: every atom in the target's reference, recipe
     absent from it.
  3. **new conditions**: recipe in the reference, condition bin never seen
     with that recipe for that target in the reference.
  4. **seen**: recipe and condition bin both in the reference.
- **Literature-known atom**: appears in any precursor set of `data/sft_v3`
  (sft_train/val/test completions) or of Kononova
  (`data/raw/synthesis_clean.json`), via the cached
  `results/phase22/_corpus_recipe_sets.json` (same normalizer).
- **New recipe** (as in Phase 16–22): type 1 or type 2.
- **CIs**: 95 %, cluster bootstrap over targets (paired: the same resampled
  targets for both sides of a difference), 10,000 draws, seed 20261204.

## Implementation choices (fixed before computing)

- **Methods (23A)**, files (all existing):
  - Base floor: `data/novelty/phase22/floor_n80.jsonl` (80/target, 75 targets).
  - Base d1024: the 22D file (ASTRAL only; it is the ASTRAL reference, so its
    novelty types are trivially "seen"; used for Heaps curves only).
  - 22A-F, 22A-R: `search_gen0.jsonl` + `search_{F,R}.jsonl` (80 calls/target).
  - E1-full @100/200/300: `data/novelty/phase20/e1full_ckpt{100,200,300}_{astral,heldout}_n32.jsonl`.
  - 22C-1 @100/200/300: `data/novelty/phase22/novelty_ckpt{100,200,300}_{astral,heldout}_n32.jsonl`.
  - SFT on own samples: `data/novelty/phase20/sft_rssft_full_{astral,heldout}_n32.jsonl`.
  - Corpus SFT: `data/novelty/phase20/sft_corpus_full_{astral,heldout}_n32.jsonl`.
- **Shares**: per method, per target set, over parsed samples, pooled
  (sum / sum) with cluster-bootstrap CIs.
- **P-23A-1 unit**: distinct (target, recipe) pairs among 22A-F's 80 calls per
  held-out target (generation 0 included, as in 22A) that are new recipes;
  share of those that are type 2 and type 1 (point estimates; CI reported).
  The sample-weighted share is reported as a measurement.
- **P-23A-2**: holds only if the share of parsed samples containing ≥ 1
  globally new atom is ≤ 1 % for every method on each target set separately
  (Base d1024 excluded: it is the reference).
- **Heaps curves**: per (method, target), parsed samples in a fixed random
  order (`random.Random(f"2301|{method}|{target}")`), D_a(t) and D_r(t) for
  t = 1..n. Fit log D = log c + β log t by OLS over all t (n ≥ 4 parsed
  samples required, else the target is dropped for that method). Median β
  per method over targets, CI by cluster bootstrap. β values are compared
  only between methods with equal per-target budgets (floor vs 22A: 80;
  n32 methods: 32). **P-23A-3 and P-23A-4 are evaluated on all 75 targets
  pooled**; per-set values are reported. Differences of medians use the
  paired bootstrap (targets present in both methods).
- Figure: `results/phase23/heaps.png`, two panels (atoms, recipes), median
  D(t) over targets per method, log–log.
- **ASTRAL unseen sets** (the 18 at n = 1,024, from `results/phase22/p22d.json`):
  for each, the atoms of ASTRAL's set Base never proposed for that target in
  its 1,024 samples, whether Base proposed them for any other target, and
  whether they are literature-known.

### 23B harness

- 22A's harness (`data_curation/phase22_search.py`) reused: Base Qwen3-8B,
  vLLM bf16, T 0.9, top-p 0.95, 8,192 new tokens, thinking on; 35 ASTRAL
  targets; per target per seed: 16 generation-0 samples + 8 generations × 8
  children = 80 calls per arm. **Generation 0 is shared by the three arms
  within a seed** (as 22A shared it between F and R), so the arms differ only
  in the operator. Calls: 3 seeds × 35 × (16 + 3 × 64) = 21,840.
- Seeds 2311, 2312, 2313. Per-request vLLM seed: 22A's `seed_for(seed, target
  index, generation, child)`, plus 1000 for arm (c), 2000 for arm (d).
- **Parent selection (all arms)**: uniform over distinct valid recipes so far
  in that arm and seed (generation 0 included), exactly 22A arm R. Each child
  is shown a random pair (A, B) of the generation's 4 parents.
- **Arm (a)**: 22A's mutation prompt, unchanged (`research/phase22_prompts.py`).
- **Arms (c) and (d)**: before the call, one precursor X of parent A (uniform
  over A's atoms) is replaced by a compound Y drawn uniformly from the arm's
  pool (redrawn if Y is already in A, up to 50 tries). The prompt is the
  mutation prompt with the fixed swap instruction in
  `research/phase23_prompts.py` (saved before generation): it shows parents A
  and B as in 22A, states the swap, and asks for one recipe that uses Y in
  place of X, with the model writing the conditions and free to adjust the
  other precursors. Identical prompt for (c) and (d).
- **Pools** (element sets only; never ASTRAL routes, papers or labels).
  From `data/cache/mp_formula_set.pkl`, formulas pymatgen parses, deduplicated
  after `_normalize_formula`, the target's own formula removed.
  "Target cations" = the target's elements other than C, O, H, N.
  - (c): elements ⊆ target's elements ∪ {C, O, H, N}, **and** ≥ 1 target
    cation (so a swapped precursor always carries a cation; without this,
    pure C/H/N/O species such as CO2 or H2O would enter).
  - (d): ≥ 1 target cation, no other filter.
  Pool sizes per target are logged.
- **Gate S23** (before the full run): one seed, 2 ASTRAL targets, generation
  0 + one child generation in each arm. Children parse rate ≥ 0.70 in each
  arm, else stop.
- **Validity**: every ranker v2 gate passes with `validator_version=2`
  (`research/phase22_common.Scorer`), `PYTHONHASHSEED=0`.

### 23B primary metric and chance rate

- **Unseen targets**: the 18 ASTRAL targets whose picked set had count 0 in
  Base's 1,024 samples (`p22d.json`).
- **Recovery**: an unseen target is recovered by an arm if any **child**
  (generations 1–8) in any seed has recipe == ASTRAL's picked set (exact set
  match, `research/phase18_common.astral_lab` hit set, canonical). Generation-0
  recoveries are reported separately (shared by all arms).
- **Hypergeometric chance rate** per unseen target t for arm (c): drawing the
  set's k atoms without replacement, uniformly from the pool of size N_t, gives
  ASTRAL's set with probability 1 / C(N_t, k) if all k atoms are in the pool,
  else 0. Over the arm's n_t children (all seeds), chance of ≥ 1 match
  p_t = 1 − (1 − 1/C(N_t, k))^{n_t}. **P-23B-2 test**: exact Poisson-binomial
  tail P(X ≥ observed number of recovered targets) with X = Σ Bernoulli(p_t),
  one-sided, α = 0.05. Measurement (not the registered test): the
  atom-supply rate, the share of (c) children whose swap drew an atom of the
  target's ASTRAL set that Base never proposed for it.
- Secondary: novelty type shares (vs the d1024 reference), β_atoms per arm
  (per target, the 3 seeds' calls concatenated, 240 calls), validity rate of
  children, and the share of (c)/(d) children whose output keeps Y.
- **(c) vs (d)**: not predicted; reported as the key measurement.

---

## Predictions (verbatim from the spec)

### 23A — decomposition and adjacent-possible curves (CPU, existing files only)

- **P-23A-1**: Of 22A arm F's new recipes on held-out targets, ≥ 80% are type 2 (new combination) and ≤ 10% are type 1 (new atom).
- **P-23A-2**: For every method, globally new atoms make up ≤ 1% of parsed samples.
- **P-23A-3**: β_recipes(22A-F) − β_recipes(floor) > 0 with a 95% CI excluding 0, while the CI of β_atoms(22A-F) − β_atoms(floor) includes 0.
- **P-23A-4**: β_atoms for E1-full and 22C-1 at step 300 is ≤ β_atoms for `sft-rssft-full` (point estimates).

ASTRAL's sets that Base never wrote at n = 1,024: for each, list the atoms it needs that Base never proposed for that target. This is a measurement, not a prediction.

### 23B — search operators, including database atoms (GPU)

Primary metric: recovery of ASTRAL's predicted precursor sets (exact set match) among the sets Base never wrote at n = 1,024. Report per target with the hypergeometric chance rate given each target's pool size and number of samples. Secondary: novelty type shares, β_atoms, validity (ranker v2 gates, `validator_version=2`, `PYTHONHASHSEED=0`).

- **P-23B-1**: Arm (c) recovers ≥ 3 of the Base-unseen ASTRAL sets (pooled over seeds); arm (a) recovers ≤ 1.
- **P-23B-2**: Arm (c)'s recovery rate exceeds its hypergeometric chance rate (one-sided exact test, α = 0.05).
- (c) vs (d) is **not** predicted. Report it as the key measurement: whether the lever is atom supply or chemistry-aware atom supply.

### 23C — held until 23B reports.

## Outputs (new files only)

`results/phase23/p23a.json`, `results/phase23/p23b.json`,
`results/phase23/heaps.png`, `docs/phases/PHASE23_RESULTS.md`; generation
data in `data/novelty/phase23/`. Every JSON records `prereg_commit`.
