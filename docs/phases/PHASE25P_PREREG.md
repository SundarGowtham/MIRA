# Phase 25P pre-registration: scoring the question map

*Written 2026-12-16, after Stage 1 (candidates, OpenAlex counts, evidence
sheets, rating form) and **before any rating exists or any score is
computed**. The commit that adds this file is the proof of order; it must
precede the commit of `research/priority/ratings/gowtham.csv`. Spec:
`docs/phases/PHASE25P_SPEC.md` (verbatim from `misc/PHASE25_INSTRUCTIONS.md`,
Stream A, Part 2). Repo HEAD when written: `1fd47fc`. Everything under
"Implementation choices" was fixed by the coding agent where the spec left it
open; anything decided after this file is committed is labeled **[E]** in the
results. RL = on-policy GDPO; SFT = supervised training on a fixed set.*

## 0. What this phase is

Not an experiment on the model. It ranks the 18 candidate central questions
of the MIRA paper with a reproducible protocol: CHNRI-style anchored scoring
(12 yes / partial / no sub-questions in four criteria) by independent
blinded raters, a Krippendorff's α reliability gate, and SMAA-2 rank
acceptability over all criterion weights. Code: `research/priority/`.
Outputs: `results/priority/`.

## 1. Stage 1 (done before this file)

| item | file | how |
|---|---|---|
| candidates | `research/priority/candidates.yaml` | spec table verbatim (key, question, evidence) + counts |
| neutral IDs | `research/priority/id_map.json` (not rater-facing) | `random.Random(2512).shuffle` over keys in spec-table order; i-th shuffled key → `X{i+1:02d}` |
| crowding counts | `results/priority/openalex_counts.json`, `.md` | `research/priority/openalex_counts.py`, fetched 2026-12-16T21:11:33Z |
| phrase-adherence check | `results/priority/openalex_adherence.json` | `research/priority/openalex_adherence_check.py` (descriptive) |
| evidence sheets | `research/priority/sheets/X01.md` … `X18.md` | `research/priority/build_stage1.py` |
| MIRA number sources | `research/priority/sheet_sources.md` (not rater-facing) | each MIRA number → results file |
| rating form | `research/priority/rate_form.csv`, `RATING_INSTRUCTIONS.md` | rows X01–X18, 12 blank columns |
| rater prompt (draft) | `research/priority/rater_prompt.md` | not sent to any model |

The key → ID map is fixed before rating by committing `id_map.json` with this
file (SHA-256 `5d9e448b030db3d611bbfea5bab7e50e67e9a0b0716174225eb6bfd1b398aa5c`).
It is not printed here, so that a rater who reads this file is not unblinded;
the Gate G-A1 table below therefore lists keys without IDs.

### Gate G-A1 (automatic, report only): counts

Unfiltered OpenAlex total at fetch: **299,967,218** (spec's last-seen value
295,759,061 is stale; the check compares against the value fetched in the same
run). **No query was rejected**: no count equals the unfiltered total, and no
query returned a year outside 2021–2026.

Per candidate (crowding = larger 2024–26 count of its two queries; growth =
2024–26 / max(2021–23, 1) of that query):

| key | crowding | growth | query setting crowding |
|---|---|---|---|
| M1 | 253 | 18.07 | `"precursor" "language model"` |
| Q0 | 10 | 1.00 | `"synthesis recipes" "novel"` |
| Q2 | 12 | 3.00 | `"synthesis planning" "inorganic"` |
| Q3 | 106 | 106.0 | `"LLM-as-a-judge" "synthesis"` |
| Q8 | 2 | 2.00 | `"precursor selection" "language model"` |
| C1 | 87 | 87.0 | `"verifiable rewards" "pass@k"` |
| C2 | 94 | 11.75 | `"novelty" "reinforcement learning" "language models"` |
| C3 | 149 | 5.73 | `"latent knowledge" "language models"` |
| C4 | 24 | 8.00 | `"precursor selection" "solid-state"` |
| C5 | 91 | 91.0 | `"LLM-as-a-judge" "materials"` |
| C6 | 13 | 4.33 | `"anthropogenic biases"` |
| C7 | 12 | 6.00 | `"novelty" "generative models" "materials discovery"` |
| C8 | 25 | 2.78 | `"solid-state synthesis" "reaction pathway"` |
| C9 | 133 | 1.73 | `"scientific progress" "slowing"` |
| C10 | 21 | 21.0 | `"literature-based discovery" "materials"` |
| C11 | 91 | 45.5 | `"two-hop" "language models"` |
| C12 | 451 | 28.19 | `"chain-of-thought" "faithfulness"` |
| C13 | 195 | 9.75 | `"hypothesis generation" "knowledge graph"` |

**How OpenAlex parsed the quoted phrases (measured, not fixed):**
- Hyphens and "@" are treated as spaces inside quotes: `"LLM-as-a-judge"`
  and `"LLM as a judge"` both return 2,828 works (2021–26); `"pass@k"` and
  `"pass k"` both 591; `"chain-of-thought"` = `"chain of thought"` = 12,842;
  `"two-hop"`, `"open-endedness"`, `"literature-based discovery"`,
  `"solid-state"` likewise. Unquoted versions return far more (e.g. 11,037
  for unquoted LLM-as-a-judge), so the quotes are honored as phrases.
- Words inside quotes are **stemmed**. Among top-50 hits with an abstract,
  strict verbatim phrase matches are low for several queries (e.g.
  `"precursor" "language model"` 16/44, `"scientific progress" "slowing"`
  3/39), but a crude-stemmed match recovers almost all (44/44, 34/39):
  "language models", "slows", "faithful" etc. are counted.
- **Off-target queries (flagged, counts kept as fetched per the spec):**
  `"precursor" "language model"` (M1; sets M1's crowding; top hits include
  neuropeptide precursors and "precursor to emergent misalignment"),
  `"LLM-as-a-judge" "synthesis"` (Q3) and `"LLM-as-a-judge" "materials"` (C5)
  (mostly general LLM-evaluation papers; "synthesis"/"materials" in a generic
  sense), `"anthropogenic biases"` (C6; paleontology and ecology),
  `"scientific progress" "slowing"` (C9; stem drift),
  `"literature-based discovery" "materials"` (C10; medical/educational),
  `"argument mapping" "research"` (C13; education; does not set C13's
  crowding). Zero-hit query: `"world model" "materials synthesis"` (C8).
- 2026 is a partial year (fetched 2026-12-16).

## 2. Predictions (verbatim from the spec)

- **P-25P-1:** M1 has the highest first-rank acceptability b¹.
- **P-25P-2:** C1 ranks below the median.
- **P-25P-3:** Krippendorff's α ≥ 0.667 on Attack and Importance; Innovation is the least reliable criterion.

## 3. Fixed choices (from the spec)

- λ = 0.5 for Blue ocean: S′_iB = 0.5·S_iB + 0.5·(100 − percentile of crowding).
- Importance and Innovation from raters only (no external blend). Attack from
  raters only. S′ = S for I, N, A.
- Veto at S′_A < 40.
- SMAA-2: 10,000 draws of w ~ Dirichlet(1,1,1,1); scores bootstrapped over
  raters on each draw; seed **20251216**.
- Decision rule: highest b¹ among candidates with AEA ≥ 0.6; ties within ±1
  point broken by unlock value.
- Gate G-A2: Stage 2 waits until `research/priority/ratings/gowtham.csv` is
  committed; its hash is logged.
- Gate G-A3: if any criterion has α < 0.667, report its disagreements by
  sub-question and stop.

## 4. Implementation choices (fixed now; the spec leaves them open)

**Neutral IDs and sheets.** As in §1. Sheets carry the spec's evidence text
verbatim, except: Q8's "as in M1" is replaced by M1's MIRA sentence (a neutral
sheet cannot name another key); scope notes ("Notes on the numbers") on M1,
Q8, Q3, C3, C6, C12 restate the measurement behind a number already in the
text (sources in `sheet_sources.md`). Every sheet carries the same footer
(what MIRA, ASTRAL, Base and phase codes are; that OpenAlex stems quoted
words) and the top 3 titles per query, so B1 ("on-point papers") can be
judged. No sheet carries a score, a key, or a hint of the preferred question.

**Answer coding.** 1 / 0.5 / 0; blank = missing. Any other value in a cell is
treated as blank and logged.

**Gate G-A2 mechanics.** The Stage 2 script refuses to run unless
`research/priority/ratings/gowtham.csv` is tracked by git with no
uncommitted changes. It writes `results/priority/gowtham_ratings_hash.json`
(git blob SHA, SHA-256, the commit that added it, the commit of this prereg)
before reading any rating, and re-checks the SHA-256 at the end.

**Raters (Stage 2).** Five raters, four of them models from four families,
none Claude:
1. Gowtham (human; from `ratings/gowtham.csv`, one pass). He is not blind to
   which questions are MIRA's own; this is stated in the report.
2. OpenAI GPT: the current generally available flagship model at Stage 2
   start; the exact model ID string is logged.
3. Google Gemini: same rule.
4. Qwen3-32B, AWQ, served locally with vLLM.
5. Gemma-3-27B-it (4-bit AWQ), served locally with vLLM. Llama-3.3-70B AWQ
   (~40 GB of weights) does not fit the 32 GB card, so Gemma is the choice.
If any of the four model raters is unavailable, Stage 2 stops and reports;
no Claude model is ever substituted.

**Rater calls.** Prompt: `research/priority/rater_prompt.md`, frozen with
this file. One call per (rater, sheet, repeat), fresh context each call; 3
repeats at temperature 0.7; JSON-only output. Sheet order per rater:
`random.Random(f"20251216-{rater_name}").shuffle` of X01–X18. B2 ("after a
30-minute evidence check") is answered by model raters from their own
knowledge (stated in the prompt). A reply that is not valid JSON, lacks a
key, or has a value outside {1, 0.5, 0, null} is retried up to 2 more times;
if it still fails, that repeat is all-blank and the failure is logged. All
prompts and raw outputs are logged in `results/priority/rater_calls.jsonl`.

**Per-rater value.** For model raters, the per-sub-question value is the mean
of the non-blank repeats (blank if all three are blank). Gowtham's value is
his single answer.

**Scores.** S_ic = 100 × mean over all non-blank (rater, sub-question) values
for candidate i and criterion c (the spec's definition; blanks excluded).
If a candidate × criterion has no answers at all, S_ic = 50 and the cell is
flagged. RPS_i = mean of the four unblended S_ic (equal weights); the
blended version (with S′_B) is reported too.

**Agreement (AEA).** Per-rater values are rounded to {0, 0.5, 1} (values
< 0.25 → 0, 0.25–0.75 → 0.5, > 0.75 → 1). AEA_i = mean over the 12
sub-questions of n_mode / n_answered (n_mode = count of the most common
answer); AEA-e_i = mean over sub-questions of exp(−H), H = Shannon entropy
(natural log) of the answer distribution over {0, 0.5, 1}. A sub-question
with no answers is skipped.

**Reliability.** Ordinal Krippendorff's α per criterion (package
`krippendorff`, `level_of_measurement="ordinal"`), reliability matrix =
raters × units, units = the 18 × 3 (candidate, sub-question) pairs of that
criterion, values = per-rater values (unrounded means for model raters),
blanks = NaN. Primary α uses all five raters; α over the four model raters
alone is reported as secondary and does not enter G-A3. ICC(2,1) on S_ic
(package `pingouin`, `intraclass_corr`, row "ICC2"), targets = the 72
(candidate, criterion) cells, raters = the five raters, ratings = each
rater's own S_ic; targets with a missing rater are dropped
(`nan_policy="omit"`). `krippendorff` and `pingouin` are not installed in
the project environment yet; adding them is a Stage 2 step.

**Crowding percentile.** Over the 18 candidates, ascending by crowding,
average ranks for ties: percentile_i = 100 × (r_i − 1) / (18 − 1). Least
crowded → 0 (adds 50 to S′_B), most crowded → 100 (adds 0). Raw counts as
fetched are used; no relevance correction. If a candidate's two queries were
both rejected (none is), its percentile would be 50.

**Secondary crowding (sensitivity only; changes no verdict).** SMAA rerun
with each candidate's crowding taken from its other query wherever the
crowding-setting query is flagged off-target in §1 (M1, Q3, C5, C6, C9,
C10). Reported next to the primary b¹.

**SMAA-2.** `numpy.random.default_rng(20251216)`. On each of 10,000 draws:
w ~ Dirichlet(1,1,1,1); resample the five raters with replacement and
recompute every S_ic from the resampled raters (a cell left empty by the
resample falls back to its full-sample value); blend B; veto = S′_A < 40;
score = Σ_c w_c S′_ic. Non-vetoed candidates are ranked above vetoed ones;
within each group by score; exact ties broken at random with the same
generator. Reported: rank-acceptability matrix b_i^r; Monte Carlo SE
√(b(1−b)/10,000); holistic acceptability a_i^h = Σ_r α_r b_i^r with
α_r = (m − r)/(m − 1), m = 18; central weight vector of each candidate with
b¹ > 0 (mean w over the draws where it ranks first); confidence factor =
share of 10,000 further rater-bootstrap draws (generator seeded 20251217) in
which that candidate ranks first under its own central weights.

**Prediction operationalization.**
- P-25P-1 holds if M1's b¹ is the largest of the 18 (a tie at the maximum
  counts as holding and is reported as a tie).
- P-25P-2 holds if C1 is 10th–18th of 18 when candidates are ordered by
  holistic acceptability a^h (median position 9.5). b¹ and expected rank
  are reported alongside.
- P-25P-3 holds if α_A ≥ 0.667 and α_I ≥ 0.667 and α_N is strictly the
  lowest of the four α. Both parts are needed.
- If G-A3 stops the phase, P-25P-3 is still scored and P-25P-1/2 are
  recorded as "not reached".

**Decision rule details.** "Within ±1 point" = |b¹_i − b¹_j| ≤ 0.01. Unlock
value = number of downstream nodes (descendants) of the candidate in the
directed edge list of `research/priority/mira_question_map.html`; second
tie-break = betweenness on paths from MIRA result nodes to "a theory of
arrival" (`networkx.betweenness_centrality_subset`, unnormalized). If that
file is not supplied, no tie-break is applied and ties are reported as ties.
If no candidate has AEA ≥ 0.6, no candidate is chosen by the rule and the
report says so.

**Sensitivity (step 10).** At equal weights, point scores (no bootstrap),
veto applied: for each (candidate, criterion), the smallest |Δ| to that one
S′_ic that changes the first-place candidate; the minimum over all cells is
the headline.

## 5. Known weaknesses, stated before any score

- Claude drafted the sheets, the rater prompt and the off-target flags on
  the queries; hence no Claude rater.
- The human rater knows MIRA and can likely recover which questions are its
  own from the evidence text (several sheets cite MIRA phases).
  He also has repo access: `id_map.json`, `candidates.yaml`,
  `sheet_sources.md` and §1's table (whose queries also appear on the sheets)
  reveal the mapping. `RATING_INSTRUCTIONS.md` asks him not to open them
  before his ratings are committed; this is honor-system blinding only.
- The fixed queries are loose. M1's crowding (253) is set by a largely
  off-target query, which pushes M1's blended Blue-ocean score **down**, i.e.
  against P-25P-1. Per the spec, it is used as fetched; the secondary
  crowding run (§4) shows how much this matters.
- B1 asks raters about the same counts the λ-blend uses, so crowding enters
  Blue ocean twice.
- Five raters is a small reliability sample; α CIs are not computed.
- Stage 2 is out of scope until Gate G-A2.
