# Phase 25P spec: scoring the question map

*Pasted verbatim from `misc/PHASE25_INSTRUCTIONS.md` (Stream A, Part 2), written 2026-12-16 in the MIRA Project chat.*

**Goal.** Rank the candidate central questions of the MIRA paper with a reproducible protocol instead of judgment. The protocol is CHNRI-style anchored scoring by independent blinded raters, a Krippendorff's α reliability gate, and SMAA-2 rank acceptability over all criterion weights. Code goes in `research/priority/` and outputs in `results/priority/`.

**Candidates (18).** Supporting analyses (Q1, Q1a, Q1b, Q4, Q5, Q6, Q7) and the archetypes are not candidates. Give raters only neutral IDs X01–X18, assigned by a seeded shuffle (seed 2512) that is logged but not shown to raters.

| key | question | evidence for the sheet (neutral; no scores) |
|---|---|---|
| M1 | When a trained scientific generator never writes a better recipe, is the missing piece absent from the model, present but never joined to the target, or known but never said, and what structured outside supply closes the gap? | MIRA 23A/23B: 17 of 18 never-written ASTRAL sets blocked by one precursor; 15 of 17 written for other targets; element-filtered swap recovers 8/18, LLM mutation 1/18, unfiltered 0/18. Adjacent: Gekhman et al. 2025 (hidden knowledge); Allen-Zhu & Li (stored vs extractable); Swanson 1986 (ABC); Schaper & Louis 2014 (arrival of the frequent). |
| Q0 | Can a model of synthesis innovate, writing recipes that are both new and better in the lab? | MIRA 22D, 23A, 24. Adjacent: Simonton 2012; Boden. |
| Q2 | Where can new recipes come from: training, search or outside data? | MIRA 20, 22A, 22C, 23. |
| Q3 | Does any judge (model, rule, physics) agree with the lab on which recipe is better? | MIRA 24 (86 matched pairs; no evidence any beats chance; "pick the hotter" 0.771). van Tilborg et al. 2026 (0.72, temperature-driven). |
| Q8 | Where do new precursors (atoms) come from? | MIRA 23A/23B as in M1. |
| C1 | Does RL expand a model's capability boundary or only sharpen it? | Yue et al. NeurIPS 2025; ProRL 2025; MIRA 20, 22C. |
| C2 | Where does genuine novelty come from in scientific generators: selection or variation? | Replicator = Bayes identity (Harper 2009; Shalizi 2009); Wagner 2014; MIRA 22A (63% combinations, 37% new atoms). |
| C3 | Do scientific generators hold knowledge they do not express? | Gekhman et al. 2025 (40% gap); MIRA: KPO3 in 141 traces, never in the answer. |
| C4 | Can a generator write synthesis routes that a robot lab proved better than the textbook? | Chen et al. Nature Synthesis 2024 (ASTRAL); Prein et al. 2025; Kim, Jung & Schrier 2024; MIRA 22D. |
| C5 | Can any judge recognize a better experiment before it is run? | van Tilborg et al. 2026; MIRA 24. |
| C6 | Does training on the literature trap models in conventional practice, and how do they escape? | Jia et al. Nature 2019; Sun & David 2025; MIRA: corpus SFT hits 7/35 → 2/35. |
| C7 | How should innovation in a generative model be defined and measured (new × better)? | Uzzi 2013; CD index; MIRA innovation matrix. |
| C8 | Can a learned world model of solid-state reactions serve as the judge? | ReactCA 2024; McDermott reaction networks; Precursor Genome (Walters et al. 2026). |
| C9 | Has science slowed, and can machines change how questions are asked? | Park et al. 2023; Holst et al. 2026; Bloom et al. 2020. |
| C10 | Can literature-based discovery find new materials or routes? | Swanson 1986; Tshitoyan et al. 2019; Sourati & Evans 2023. |
| C11 | Do models leave their own A–B–C links unjoined (Swanson inside the weights)? | "Two-hop curse" line; MIRA 23A. |
| C12 | What happens to items a model mentions in its reasoning but drops from its answer? | CoT-faithfulness work (Turpin et al. 2023); MIRA KPO3. |
| C13 | Can a computable map of a project's argument steer research? | MIRA `argument/`; Sourati & Evans 2023. |

**Sub-questions** (answer 1 = yes, 0.5 = partial, 0 = no, blank = undecided):
- Importance. I1: Is it named, or clearly implied, as a priority in at least one roadmap or funding document? I2: Would a positive answer change what a materials or ML lab does within 3 years? I3: Does it bear on a decision worth more than one paper (a method, platform or policy)?
- Blue ocean. B1: Fewer than 20 on-point papers for 2024–26 in the fixed queries? B2: Still unanswered after a 30-minute evidence check? B3: Fewer than 3 distinct groups working on it directly?
- Innovation. N1: Would the answer create a new capability or measurement, not just a better number? N2: Does it connect two communities that rarely cite each other? N3: Would a positive answer surprise an expert in each community?
- Attack. A1: Can a first result come from MIRA's existing assets (its samples, the 35 ASTRAL targets, the 86 pairs)? A2: Can a decisive test run in under 4 weeks without a new lab? A3: Is there a clear falsification criterion?

**Stage 1 (CPU).**
1. `candidates.yaml` from the table; one Markdown evidence sheet per candidate (`sheets/X01.md` …), at most one page, neutral, with the crowding counts from step 2 included.
2. Crowding counts via the OpenAlex API: `https://api.openalex.org/works?filter=title_and_abstract.search:<QUERY>,publication_year:2021-2026&group_by=publication_year`. Sum 2021–23 and 2024–26. Quoted phrases only: no OR, no parentheses, no unquoted words. First fetch the unfiltered total; reject any count equal to it (a silently dropped filter returns the all-works total, last seen as 295,759,061). For each query, also log 5 sample titles and the number of distinct last-author institutions in the top 50 hits. Queries:
   - M1: `"precursor" "language model"`; `"hidden knowledge" "synthesis"`
   - Q0: `"inorganic synthesis" "language model"`; `"synthesis recipes" "novel"`
   - Q2: `"novel synthesis routes" "machine learning"`; `"synthesis planning" "inorganic"`
   - Q3: `"synthesis" "phase purity" "pairwise"`; `"LLM-as-a-judge" "synthesis"`
   - Q8: `"precursor selection" "language model"`; `"precursor recommendation" "solid-state"`
   - C1: `"verifiable rewards" "pass@k"`; `"reasoning boundary" "reinforcement learning"`
   - C2: `"open-endedness" "scientific discovery"`; `"novelty" "reinforcement learning" "language models"`
   - C3: `"hidden knowledge" "language models"`; `"latent knowledge" "language models"`
   - C4: `"language model" "synthesis recipes"`; `"precursor selection" "solid-state"`
   - C5: `"synthesis recipes" "phase purity"`; `"LLM-as-a-judge" "materials"`
   - C6: `"anthropogenic biases"`; `"literature bias" "materials"`
   - C7: `"novelty" "generative models" "materials discovery"`; `"measuring innovation" "generative"`
   - C8: `"solid-state synthesis" "reaction pathway"`; `"world model" "materials synthesis"`
   - C9: `"disruptive" "papers and patents"`; `"scientific progress" "slowing"`
   - C10: `"literature-based discovery" "materials"`; `"word embeddings" "materials science"`
   - C11: `"two-hop" "language models"`; `"latent multi-hop reasoning"`
   - C12: `"chain-of-thought" "faithfulness"`; `"unfaithful" "chain-of-thought"`
   - C13: `"argument mapping" "research"`; `"hypothesis generation" "knowledge graph"`
   Per candidate, crowding = the larger 2024–26 count of its two queries; growth = 2024–26 / max(2021–23, 1).
3. `rate_form.csv` for Gowtham: rows X01–X18 × the 12 sub-questions, in shuffled order, with links to the sheets.
4. Pre-registration `docs/phases/PHASE25P_PREREG.md`, committed before step 5. Predictions:
   - P-25P-1: M1 has the highest first-rank acceptability b¹.
   - P-25P-2: C1 ranks below the median.
   - P-25P-3: Krippendorff's α ≥ 0.667 on Attack and Importance; Innovation is the least reliable criterion.
   - Fixed choices: λ = 0.5 for Blue ocean; Importance and Innovation from raters only; veto at S′_A < 40; 10,000 draws; seed 20251216.

**Gate G-A1 (automatic, report only):** the counts table, rejected queries and sample titles.
**Gate G-A2 (stop):** wait until `research/priority/ratings/gowtham.csv` is committed. Log its hash.

**Stage 2 (after G-A2).**
5. LLM raters, at least 4 families, none of them Claude (Claude drafted the sheets). Prefer APIs: GPT, Gemini. Add open models served locally with vLLM: Qwen3-32B (AWQ), plus Gemma-3-27B-it or Llama-3.3-70B (AWQ), whichever fits. Each rater gets the 12 sub-questions and one sheet per call, neutral IDs, and order shuffled per rater (seeded). Run 3 repeats at temperature 0.7, output JSON only, and take the mean per rater. Log the prompts and raw outputs.
6. Scores. S_ic = 100 × mean of answers over raters and sub-questions (blanks excluded). RPS_i at equal weights. AEA_i = mean over sub-questions of n_mode / n_answered; also AEA-e = mean exp(−H). Ordinal Krippendorff's α per criterion (package `krippendorff`). ICC(2,1) on S_ic (package `pingouin`).
   **Gate G-A3 (stop):** if any criterion has α < 0.667, report its disagreements by sub-question and stop.
7. Blend: S′_iB = 0.5·S_iB + 0.5·(100 − percentile of crowding). Other criteria: S′ = S.
8. SMAA-2: 10,000 draws of w ~ Dirichlet(1,1,1,1). Scores are bootstrapped over raters on each draw. Veto: S′_A < 40. Report the rank-acceptability matrix b_i^r, holistic acceptability a_i^h with α_r = (m − r)/(m − 1), the central weight vector of each candidate that ever ranks first, and the confidence factor.
9. Unlock value: from the edge list in `mira_question_map.html` (Gowtham drops it into `research/priority/`), count the downstream nodes each candidate unlocks, and its betweenness on paths from MIRA's results to "a theory of arrival".
10. One-at-a-time sensitivity: the smallest change to any single S′ that flips first place.
11. `results/priority/REPORT.md`: tables, a b¹ bar chart with Monte Carlo error, a verdict on each prediction, and the decision rule (highest b¹ among candidates with AEA ≥ 0.6; ties within ±1 point broken by unlock value).

