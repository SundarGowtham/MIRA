# Crowding v2: on-point-weighted OpenAlex counts

Labeler `z-ai/glm-5.3:free` (temperature 0); check labeler `gemini-3.8-flash` (partial: free-tier quota). Made 2026-12-17T14:55:05.518001+00:00.

| cand | id | crowding v1 (raw) | crowding v2 | from query |
|---|---|---|---|---|
| M1 | X12 | 253 | 20.24 | `"precursor" "language model"` |
| Q0 | X10 | 10 | 3.0 | `"synthesis recipes" "novel"` |
| Q2 | X06 | 12 | 3.0 | `"synthesis planning" "inorganic"` |
| Q3 | X18 | 106 | 2.12 | `"LLM-as-a-judge" "synthesis"` |
| Q8 | X13 | 2 | 0.5 | `"precursor recommendation" "solid-state"` |
| C1 | X08 | 87 | 50.46 | `"verifiable rewards" "pass@k"` |
| C2 | X07 | 94 | 5.64 | `"novelty" "reinforcement learning" "language models"` |
| C3 | X09 | 149 | 74.5 | `"latent knowledge" "language models"` |
| C4 | X05 | 24 | 1.78 | `"precursor selection" "solid-state"` |
| C5 | X02 | 91 | 1.0 | `"synthesis recipes" "phase purity"` |
| C6 | X15 | 13 | 0.0 | `"anthropogenic biases"` |
| C7 | X17 | 12 | 5.14 | `"novelty" "generative models" "materials discovery"` |
| C8 | X01 | 25 | 0.74 | `"solid-state synthesis" "reaction pathway"` |
| C9 | X03 | 133 | 15.96 | `"scientific progress" "slowing"` |
| C10 | X14 | 21 | 3.96 | `"word embeddings" "materials science"` |
| C11 | X16 | 91 | 21.84 | `"two-hop" "language models"` |
| C12 | X04 | 451 | missing (computed 4.28) | `"unfaithful" "chain-of-thought"` |
| C13 | X11 | 195 | missing (computed 0.0) | `"argument mapping" "research"` |

- **C12 crowding is missing.** Set to missing (user decision 2026-12-17): the queries are off-target; the nearest literature, CoT faithfulness, studies the reverse case (an answer not caused by the stated reasoning), not items the reasoning mentions and the answer drops. Blue ocean for this candidate comes from rater scores only.
- **C13 crowding is missing.** Set to missing (user decision 2026-12-17): both queries are off-target (one returns teaching papers, the other knowledge-graph hypothesis generation, not argument maps). Blue ocean for this candidate comes from rater scores only.

| cand | query | 2024–26 | on-point / labeled | adjusted |
|---|---|---|---|---|
| M1 | `"precursor" "language model"` | 253 | 4/50 | 20.2 |
| M1 | `"hidden knowledge" "synthesis"` | 8 | 1/11 | 0.7 |
| Q0 | `"inorganic synthesis" "language model"` | 6 | 2/6 | 2.0 |
| Q0 | `"synthesis recipes" "novel"` | 10 | 6/20 | 3.0 |
| Q2 | `"novel synthesis routes" "machine learning"` | 4 | 0/4 | 0.0 |
| Q2 | `"synthesis planning" "inorganic"` | 12 | 4/16 | 3.0 |
| Q3 | `"synthesis" "phase purity" "pairwise"` | 2 | 1/3 | 0.7 |
| Q3 | `"LLM-as-a-judge" "synthesis"` | 106 | 1/50 | 2.1 |
| Q8 | `"precursor selection" "language model"` | 2 | 0/2 | 0.0 |
| Q8 | `"precursor recommendation" "solid-state"` | 1 | 1/2 | 0.5 |
| C1 | `"verifiable rewards" "pass@k"` | 87 | 29/50 | 50.5 |
| C1 | `"reasoning boundary" "reinforcement learning"` | 27 | 14/27 | 14.0 |
| C2 | `"open-endedness" "scientific discovery"` | 2 | 0/2 | 0.0 |
| C2 | `"novelty" "reinforcement learning" "language models"` | 94 | 3/50 | 5.6 |
| C3 | `"hidden knowledge" "language models"` | 30 | 11/34 | 9.7 |
| C3 | `"latent knowledge" "language models"` | 149 | 25/50 | 74.5 |
| C4 | `"language model" "synthesis recipes"` | 14 | 2/16 | 1.8 |
| C4 | `"precursor selection" "solid-state"` | 24 | 2/27 | 1.8 |
| C5 | `"synthesis recipes" "phase purity"` | 3 | 1/3 | 1.0 |
| C5 | `"LLM-as-a-judge" "materials"` | 91 | 0/50 | 0.0 |
| C6 | `"anthropogenic biases"` | 13 | 0/16 | 0.0 |
| C6 | `"literature bias" "materials"` | 1 | 0/2 | 0.0 |
| C7 | `"novelty" "generative models" "materials discovery"` | 12 | 6/14 | 5.1 |
| C7 | `"measuring innovation" "generative"` | 1 | 0/1 | 0.0 |
| C8 | `"solid-state synthesis" "reaction pathway"` | 25 | 1/34 | 0.7 |
| C8 | `"world model" "materials synthesis"` | 0 | — | 0.0 |
| C9 | `"disruptive" "papers and patents"` | 9 | 9/18 | 4.5 |
| C9 | `"scientific progress" "slowing"` | 133 | 6/50 | 16.0 |
| C10 | `"literature-based discovery" "materials"` | 21 | 3/21 | 3.0 |
| C10 | `"word embeddings" "materials science"` | 13 | 7/23 | 4.0 |
| C11 | `"two-hop" "language models"` | 91 | 12/50 | 21.8 |
| C11 | `"latent multi-hop reasoning"` | 8 | 6/8 | 6.0 |
| C12 | `"chain-of-thought" "faithfulness"` | 451 | 0/50 | 0.0 |
| C12 | `"unfaithful" "chain-of-thought"` | 107 | 2/50 | 4.3 |
| C13 | `"argument mapping" "research"` | 47 | 0/50 | 0.0 |
| C13 | `"hypothesis generation" "knowledge graph"` | 195 | 0/50 | 0.0 |

Labeler agreement (primary vs check): {"n_pairs": 130, "raw_agreement": 0.9153846153846154, "cohens_kappa": 0.443579766536965, "yes_rate_primary": 0.12307692307692308, "yes_rate_check": 0.038461538461538464}
