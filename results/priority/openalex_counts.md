# Phase 25P: OpenAlex crowding counts

Fetched 2026-12-16T21:11:33.302808+00:00 (UTC). Unfiltered total works: 299,967,218. Spec: `docs/phases/PHASE25P_SPEC.md`, Stage 1 step 2. Raw responses: `openalex_counts.json`.

Adherence = top-50 hits that have an abstract in OpenAlex and contain every quoted phrase in title+abstract (punctuation normalized), out of those with an abstract.

| cand | query | 2021–23 | 2024–26 | inst. (top 50) | no-inst. last authors | adherence | rejected |
|---|---|---|---|---|---|---|---|
| M1 | `"precursor" "language model"` | 14 | 253 | 41 | 15 | 16/44 | no |
| M1 | `"hidden knowledge" "synthesis"` | 3 | 8 | 10 | 2 | 9/10 | no |
| Q0 | `"inorganic synthesis" "language model"` | 0 | 6 | 8 | 0 | 0/4 | no |
| Q0 | `"synthesis recipes" "novel"` | 10 | 10 | 18 | 2 | 13/18 | no |
| Q2 | `"novel synthesis routes" "machine learning"` | 0 | 4 | 3 | 1 | 4/4 | no |
| Q2 | `"synthesis planning" "inorganic"` | 4 | 12 | 16 | 2 | 14/15 | no |
| Q3 | `"synthesis" "phase purity" "pairwise"` | 1 | 2 | 4 | 1 | 3/3 | no |
| Q3 | `"LLM-as-a-judge" "synthesis"` | 0 | 106 | 37 | 14 | 45/45 | no |
| Q8 | `"precursor selection" "language model"` | 0 | 2 | 2 | 0 | 0/0 | no |
| Q8 | `"precursor recommendation" "solid-state"` | 1 | 1 | 3 | 0 | 1/1 | no |
| C1 | `"verifiable rewards" "pass@k"` | 0 | 87 | 42 | 12 | 50/50 | no |
| C1 | `"reasoning boundary" "reinforcement learning"` | 0 | 27 | 17 | 8 | 21/27 | no |
| C2 | `"open-endedness" "scientific discovery"` | 0 | 2 | 0 | 2 | 0/2 | no |
| C2 | `"novelty" "reinforcement learning" "language models"` | 8 | 94 | 41 | 12 | 37/45 | no |
| C3 | `"hidden knowledge" "language models"` | 4 | 30 | 30 | 7 | 21/27 | no |
| C3 | `"latent knowledge" "language models"` | 26 | 149 | 43 | 11 | 45/47 | no |
| C4 | `"language model" "synthesis recipes"` | 2 | 14 | 13 | 4 | 1/11 | no |
| C4 | `"precursor selection" "solid-state"` | 3 | 24 | 26 | 2 | 22/22 | no |
| C5 | `"synthesis recipes" "phase purity"` | 0 | 3 | 1 | 2 | 2/3 | no |
| C5 | `"LLM-as-a-judge" "materials"` | 0 | 91 | 37 | 13 | 30/49 | no |
| C6 | `"anthropogenic biases"` | 3 | 13 | 17 | 2 | 6/10 | no |
| C6 | `"literature bias" "materials"` | 1 | 1 | 1 | 1 | 1/1 | no |
| C7 | `"novelty" "generative models" "materials discovery"` | 2 | 12 | 14 | 2 | 10/14 | no |
| C7 | `"measuring innovation" "generative"` | 0 | 1 | 0 | 1 | 0/1 | no |
| C8 | `"solid-state synthesis" "reaction pathway"` | 9 | 25 | 27 | 3 | 16/28 | no |
| C8 | `"world model" "materials synthesis"` | 0 | 0 | 0 | 0 | 0/0 | no |
| C9 | `"disruptive" "papers and patents"` | 9 | 9 | 16 | 3 | 5/11 | no |
| C9 | `"scientific progress" "slowing"` | 77 | 133 | 47 | 12 | 3/39 | no |
| C10 | `"literature-based discovery" "materials"` | 0 | 21 | 8 | 13 | 15/20 | no |
| C10 | `"word embeddings" "materials science"` | 10 | 13 | 22 | 5 | 15/20 | no |
| C11 | `"two-hop" "language models"` | 2 | 91 | 26 | 23 | 30/45 | no |
| C11 | `"latent multi-hop reasoning"` | 0 | 8 | 11 | 1 | 8/8 | no |
| C12 | `"chain-of-thought" "faithfulness"` | 16 | 451 | 33 | 15 | 44/48 | no |
| C12 | `"unfaithful" "chain-of-thought"` | 3 | 107 | 30 | 21 | 33/46 | no |
| C13 | `"argument mapping" "research"` | 29 | 47 | 41 | 4 | 42/46 | no |
| C13 | `"hypothesis generation" "knowledge graph"` | 20 | 195 | 45 | 4 | 30/44 | no |

## Per candidate

| cand | crowding (2024–26) | growth | query |
|---|---|---|---|
| M1 | 253 | 18.071 | `"precursor" "language model"` |
| Q0 | 10 | 1.0 | `"synthesis recipes" "novel"` |
| Q2 | 12 | 3.0 | `"synthesis planning" "inorganic"` |
| Q3 | 106 | 106.0 | `"LLM-as-a-judge" "synthesis"` |
| Q8 | 2 | 2.0 | `"precursor selection" "language model"` |
| C1 | 87 | 87.0 | `"verifiable rewards" "pass@k"` |
| C2 | 94 | 11.75 | `"novelty" "reinforcement learning" "language models"` |
| C3 | 149 | 5.731 | `"latent knowledge" "language models"` |
| C4 | 24 | 8.0 | `"precursor selection" "solid-state"` |
| C5 | 91 | 91.0 | `"LLM-as-a-judge" "materials"` |
| C6 | 13 | 4.333 | `"anthropogenic biases"` |
| C7 | 12 | 6.0 | `"novelty" "generative models" "materials discovery"` |
| C8 | 25 | 2.778 | `"solid-state synthesis" "reaction pathway"` |
| C9 | 133 | 1.727 | `"scientific progress" "slowing"` |
| C10 | 21 | 21.0 | `"literature-based discovery" "materials"` |
| C11 | 91 | 45.5 | `"two-hop" "language models"` |
| C12 | 451 | 28.188 | `"chain-of-thought" "faithfulness"` |
| C13 | 195 | 9.75 | `"hypothesis generation" "knowledge graph"` |

## Parse diagnostics (2021–2026 totals)

| phrase | quoted | quoted, spaces | unquoted |
|---|---|---|---|
| `"LLM-as-a-judge"` | 2828 | 2828 | 11037 |
| `"pass@k"` | 591 | 591 | 11921 |
| `"chain-of-thought"` | 12842 | 12842 | 20278 |
| `"two-hop"` | 1268 | 1268 | 15909 |
| `"open-endedness"` | 594 | 594 | 599 |
| `"literature-based discovery"` | 363 | 363 | 13759 |
| `"solid-state"` | 135514 | 135514 | 189444 |

## Sample titles (top 5 by relevance)

**M1** `"precursor" "language model"`
- Accurate prediction of synthesizability and precursors of 3D crystal structures via large language models (2025)
- A Microkernel Language Model: Design Principles and a Recurrent Binding Precursor (2026)
- Early Format Contamination as a Precursor to Emergent Misalignment in Small Language Models (2026)
- AI-based Large Language Model: The Precursor in Enhancing Student’s Communicative Skills (2025)
- DeepNeuropePred: A robust and universal tool to predict cleavage sites from neuropeptide precursors by protein language model (2023)

**M1** `"hidden knowledge" "synthesis"`
- Machine learning accelerates the investigation of targeted MOFs: Performance prediction, rational design and intelligent synthesis (2023)
- DATA MINING IN INFORMATION TECHNOLOGY-BASED ECONOMIC SYSTEMS (2026)
- Machine-learning-assisted analysis of transition metal dichalcogenide thin-film growth (2023)
- The invisible hand of generative AI: quasi-agency and knowledge transformation in data-driven decision-making (2026)
- From the Philosopher’s Stone to AI: Epistemologies of the Renaissance and the Digital Age (2025)

**Q0** `"inorganic synthesis" "language model"`
- Large Language Models for Inorganic Synthesis Predictions (2024)
- InSynth-R1: A reinforcement learning-based inorganic synthesis reasoner with large language models (2026)
- Language Models Enable Data-Augmented Synthesis Planning for Inorganic Materials (2025)
- Predicting Inorganic Material Synthesis Pathways Based on Language Models (2026)
- Coupling Language Models with Physics-based Simulation for Synthesis of Inorganic Materials (2026)

**Q0** `"synthesis recipes" "novel"`
- Development of a baseline model for MAX/MXene synthesis recipes extraction via pre-trained model with domain knowledge (2022)
- Novel surfactant-free microencapsulation of molten salt using TiO2 shell for high temperature thermal energy storage: Thermal performance and thermal reliability (2023)
- A critical reflection on attempts to machine-learn materials synthesis insights from text-mined literature recipes (2025)
- An autonomous laboratory for the accelerated synthesis of inorganic materials (2023)
- Retrieval-Guided Reinforcement Learning for Boolean Circuit Minimization (2024)

**Q2** `"novel synthesis routes" "machine learning"`
- On the use of chemical bonding descriptors in machine learning (2025)
- Machine Learning-Augmented Hypergraph Optimization for MultiPharmaceutical Green Synthesis: An Extension of the Graph-Theoretical Framework (2026)
- Aluminum Nanoparticles, a New Approach in Sustainable Chemistry and Usage in Medicine (2025)
- Current Advancements in Science and Technology (2026)

**Q2** `"synthesis planning" "inorganic"`
- Language Models Enable Data-Augmented Synthesis Planning for Inorganic Materials (2025)
- Retro-Rank-In: A Ranking-Based Approach for Inorganic Materials Synthesis Planning (2025)
- CondMSP: Condition-Informed and Resource-Aware Inorganic Materials Synthesis Planning (2026)
- MSP-LLM: A Structured Large Language Model Framework for Inorganic Material Synthesis Planning (2026)
- Interpretable physics-informed retrieval-augmented generation language model for end-to-end inorganic crystal synthesis planning (2026)

**Q3** `"synthesis" "phase purity" "pairwise"`
- What Do LLMs Use to Judge Synthesis Recipes? An Experimental Analysis on 240 Solid-State Syntheses (2026)
- Supramolecular Structure of Tris(1,10-phenanthroline)zinc(II)-Cation and N,N′,N″-tris(carboxymethyl)-1,3,5-benzenetricarboxamide-Anion: Synthesis, Crystal Structure, Vibrational Spectra, and Theoretical Investigations (2023)
- Agentic LLM Reasoning in a Self-Driving Laboratory for Air-Sensitive Lithium Halide Spinel Conductors (2026)

**Q3** `"LLM-as-a-judge" "synthesis"`
- Preference Leakage: A Contamination Problem in LLM-as-a-judge (2026)
- Evaluating Scoring Bias in LLM-as-a-Judge (2026)
- Improve LLM-as-a-Judge Ability as a General Ability (2025)
- Analysis of LLM-as-a-Judge Position Bias Mechanism Based on Controlled Synthesis Data (2026)
- Improve LLM-as-a-Judge Ability as a General Ability (2025)

**Q8** `"precursor selection" "language model"`
- InSynth-R1: A reinforcement learning-based inorganic synthesis reasoner with large language models (2026)
- Automated extraction of synthesis recipes from the literature using large language models: Application to zeolite ZSM-5 (2026)

**Q8** `"precursor recommendation" "solid-state"`
- Precursor recommendation for inorganic synthesis by machine learning materials similarity from scientific literature (2023)
- AI-driven synthesis route prediction and design for inorganic crystalline materials: past, present, and future (2026)

**C1** `"verifiable rewards" "pass@k"`
- Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs (2026)
- Negative-Only Policy Optimization for One-Sided Verifiable Rewards (2026)
- Margin-Guided Token Credit for Reinforcement Learning with Verifiable Rewards (2026)
- Learning from Failures: Correction-Oriented Policy Optimization with Verifiable Rewards (2026)
- Reinforcement Learning with Verifiable Rewards (RLVR) for Mathematical Reasoning in Large Language Models (2026)

**C1** `"reasoning boundary" "reinforcement learning"`
- ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models (2025)
- The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models (2025)
- Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs (2026)
- Beyond Pass@k: Breadth-Depth Metrics for Reasoning Boundaries (2025)
- When RLVR Shrinks the Reasoning Boundary: Diagnosing Pass@k Inversion (2026)

**C2** `"open-endedness" "scientific discovery"`
- BioResearcher: Scenario-Guided Multi-Agent for Translational Medicine (2026)
- Review of Artificial Life: The Quest for a New Creation by Steven Levy (2024)

**C2** `"novelty" "reinforcement learning" "language models"`
- Guiding Pretraining in Reinforcement Learning with Large Language Models (2023)
- Optimizing Novelty of Top-k Recommendations using Large Language Models and Reinforcement Learning (2024)
- Novelty Adaptation Through Hybrid Large Language Model (LLM)-Symbolic Planning and LLM-guided Reinforcement Learning (2026)
- DrugGen enhances drug discovery with large language models and reinforcement learning (2025)
- MAPoRL: Multi-Agent Post-Co-Training for Collaborative Large Language Models with Reinforcement Learning (2025)

**C3** `"hidden knowledge" "language models"`
- Uncovering Hidden Knowledge: Polygraph Techniques for Large Language Models (2026)
- The First to Know: How Token Distributions Reveal Hidden Knowledge in Large Vision-Language Models? (2024)
- Regularized Mask Tuning: Uncovering Hidden Knowledge in Pre-trained Vision-Language Models (2023)
- Zero-Shot Visual Question Answering Based on Large Language Model for Extracting Hidden Knowledge (2023)
- AiGet: Transforming Everyday Moments into Hidden Knowledge Discovery with AI Assistance on Smart Glasses (2025)

**C3** `"latent knowledge" "language models"`
- Discovering Latent Knowledge in Language Models Without Supervision (2023)
- Eliciting Latent Knowledge from "Quirky" Language Models (2024)
- Latent Knowledge Suppression and Epistemic Asymmetry in Language Models (2026)
- Evaluating Latent Knowledge Stability in Multimodal Large Language Models (2026)
- Unveiling Latent Knowledge in Chemistry Language Models through Sparse Autoencoders (2025)

**C4** `"language model" "synthesis recipes"`
- Automated extraction of synthesis recipes from the literature using large language models: Application to zeolite ZSM-5 (2026)
- What Do LLMs Use to Judge Synthesis Recipes? An Experimental Analysis on 240 Solid-State Syntheses (2026)
- Fine-tuning large language models to generate single-atom catalyst synthesis procedures (2025)
- An autonomous laboratory for the accelerated synthesis of inorganic materials (2023)
- Artificial Intelligence for Learning Material Synthesis Processes of Thermoelectric Materials (2023)

**C4** `"precursor selection" "solid-state"`
- Autonomous and dynamic precursor selection for solid-state materials synthesis (2023)
- Preparation and Optimization of Mn2+-Activated Na2ZnGeO4 Phosphors: Insights into Precursor Selection and Microwave-Assisted Solid-State Synthesis (2025)
- Selective formation of metastable polymorphs in solid-state synthesis (2024)
- Observing and Modeling the Sequential Pairwise Reactions that Drive Solid‐State Ceramic Synthesis (2021)
- Enhanced Electrochemical Performance of LMFP Cathodes: Insight into Manganese Precursor Selection and Phase Crystallization (2025)

**C5** `"synthesis recipes" "phase purity"`
- What Do LLMs Use to Judge Synthesis Recipes? An Experimental Analysis on 240 Solid-State Syntheses (2026)
- Navigating phase diagram complexity to guide robotic inorganic materials synthesis (2024)
- Physics-Informed Explainable Machine Learning for Crystallographic Prediction of Pure Hydroxyapatite Nanoparticles (2026)

**C5** `"LLM-as-a-judge" "materials"`
- Towards Fully-Automated Materials Discovery via Large-Scale Synthesis Dataset and Expert-Level LLM-as-a-Judge (2025)
- LLM-as-a-Judge for Scalable Test Coverage Evaluation: Accuracy, Operational Reliability, and Cost (2025)
- Effect of evaluation prompt strategies on LLM-as-a-judge reliability in critical care (2026)
- Predicting Disagreement with Human Raters in LLM-as-a-Judge Difficulty Assessment without Using Generation-Time Probability Signals (2026)
- Predicting Disagreement with Human Raters in LLM-as-a-Judge Difficulty Assessment without Using Generation-Time Probability Signals (2026)

**C6** `"anthropogenic biases"`
- Across space and time: A review of sampling, preservational, analytical, and anthropogenic biases in fossil data across macroecological scales (2023)
- Spatial sampling heterogeneity limits the detectability of deep time latitudinal biodiversity gradients (2021)
- Are We Missing the Point?: Reconsidering Methods for Detecting Referential Components of Ape Gestural Communication (2026)
- Accelerating Battery Material Optimization through iterative Machine Learning (2025)
- A comprehensive analysis of the rising sea levels in Tuvalu (2024)

**C6** `"literature bias" "materials"`
- Next-generation carbon-negative composites: A paradigm shift in materials science through CO₂–derived carbon fiber synthesis (2026)
- Generalized uncertainty in surrogate models for concrete strength prediction (2023)

**C7** `"novelty" "generative models" "materials discovery"`
- Transport novelty distance: a distributional metric for evaluating material generative models (2026)
- LeMat-GenBench: a unified evaluation framework for crystal generative models (2026)
- Toward Greater Autonomy in Materials Discovery Agents: Unifying Planning, Physics, and Scientists (2026)
- The Illusion of Novelty in Generative Materials Models (2023)
- GEM-x: Exploration-driven Materials Discovery using Gaussian Mixtures and Ensemble Learning (2026)

**C7** `"measuring innovation" "generative"`
- Artificial Intelligence and Innovation Capability in Firms: A Systematic Review with Bibliometric Mapping (2026)

**C8** `"solid-state synthesis" "reaction pathway"`
- Reaction Pathway Informed Strategy for Fast Solid-State Synthesis of Garnet-Type Solid Electrolyte (2025)
- Structural properties, thermodynamic stability and reaction pathways for solid-state synthesis of Bi 2 WO 6 polymorphs (2025)
- A high throughput synthetic workflow for solid state synthesis of oxides (2024)
- Effect of Reaction Equilibria Manipulation on Reaction Pathway for Fast Solid-State Synthesis of Li 6.5 La 3 Zr 1.5 Ta 0.5 O 12 (2026)
- Green precursor-assisted solid-state synthesis of LaFeO3 perovskite (2026)

**C8** `"world model" "materials synthesis"`

**C9** `"disruptive" "papers and patents"`
- Papers and patents are becoming less disruptive over time (2023)
- Papers and patents are becoming less disruptive over time (2022)
- Faculty Opinions recommendation of Papers and patents are becoming less disruptive over time. (2023)
- IS DISRUPTION DECREASING, OR IS IT ACCELERATING? (2023)
- Park Michael / Leahey Erin / Funk Russell J., « Papers and Patents Are Becoming Less Disruptive over Time » , Nature , vol. 613, n° 7942, 5 janvier 2023, p. 138-144. URL : https://www.nature.com/articles/s41586-022-05543-x . Consulté le 31 mars 2023 (2023)

**C9** `"scientific progress" "slowing"`
- Has scientific progress in accounting slowed down? (2025)
- Obsession with authorship hinders collaboration and slows scientific progress. (2026)
- Obsession with authorship hinders collaboration and slows scientific progress (2026)
- The Moving Bottleneck – Why Scientific Progress Looks Slow, and Why that is Good News (2026)
- Scientific progress (2021)

**C10** `"literature-based discovery" "materials"`
- Protocol-bounded semantic alignment of pain catastrophizing and traditional Korean medicine pattern constructs: a computational literature-based discovery study (2026)
- Automated extraction of synthesis parameters of pulsed laser-deposited materials from scientific literature (2024)
- Integrating resilience engineering into sustainability education: evaluating a SAMPL model for competency-driven building material selection (2026)
- Item Bank for the creation of the PRIVAT study appraisal tool (dataset) (2026)
- SciLitMiner: An Intelligent System for Scientific Literature Mining and Knowledge Discovery (2025)

**C10** `"word embeddings" "materials science"`
- Materials Word Embedding Models (2026)
- ARTS: autonomous research topic selection system using word embeddings and network analysis (2022)
- Diachronic word embeddings for mapping terminology change in dental restorative materials literature (2026)
- Quantifying the advantage of domain-specific pre-training on named entity recognition tasks in materials science (2022)
- Word embeddings as autonomous predictors in materials design—the effect of inherent variability on information transfer (2026)

**C11** `"two-hop" "language models"`
- Why Knowing Both Hops Is Not Enough: Understanding Two-Hop Generalization in Language Models (2026)
- Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning (2026)
- Cross-Loop Query Handoff: How Later Loops Redirect Two-Hop Retrieval in the Ouro Looped Language Models (2026)
- Bounded Numerical Experience Memory with Frozen Language Model Features: Local Correction, Two-Hop Queries, and State Interventions (2026)
- Lessons from Studying Two-Hop Latent Reasoning (2024)

**C11** `"latent multi-hop reasoning"`
- Do Large Language Models Perform Latent Multi-Hop Reasoning without Exploiting Shortcuts? (2025)
- Layer-Order Inversion: Rethinking Latent Multi-Hop Reasoning in Large Language Models (2026)
- Effect of Document Packing on the Latent Multi-Hop Reasoning Capabilities of Large Language Models (2025)
- Do Large Language Models Latently Perform Multi-Hop Reasoning? (2024)
- Back Attention: Understanding and Enhancing Multi-Hop Reasoning in Large Language Models (2025)

**C12** `"chain-of-thought" "faithfulness"`
- Faithful Chain-of-Thought Reasoning (2023)
- Measuring Faithfulness in Chain-of-Thought Reasoning (2023)
- Faithful Logical Reasoning via Symbolic Chain-of-Thought (2024)
- Chain-of-Thought Reasoning In The Wild Is Not Always Faithful (2026)
- Measuring Chain of Thought Faithfulness by Unlearning Reasoning Steps (2025)

**C12** `"unfaithful" "chain-of-thought"`
- Chain-of-Thought Unfaithfulness as Disguised Accuracy (2024)
- Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting (2023)
- Faithful and Unfaithful Error Recovery in Chain of Thought (2024)
- Multi-round, Chain-of-thought Post-editing for Unfaithful Summaries (2025)
- Analysing Chain of Thought Dynamics: Active Guidance or Unfaithful Post-hoc Rationalisation? (2025)

**C13** `"argument mapping" "research"`
- Research on the application strategy of chemistry teaching based on digital science argument mapping (2023)
- Research on the Effectiveness of Project-Based Learning Promoted by the Integration of Chat GPT and Argument Mapping (2024)
- Argument Mapping in Higher Education: A Systematic Review (2025)
- Design and empirical research of critical thinking training model based on digital science argument mapping (2024)
- Argumentation Mapping in Collaborative Spatial Decision Making (2023)

**C13** `"hypothesis generation" "knowledge graph"`
- Research hypothesis generation over scientific knowledge graphs (2025)
- Knowledge Graph-driven Drug Repurposing with Hypothesis-Generation (2024)
- Controllable Logical Hypothesis Generation for Abductive Reasoning in Knowledge Graphs (2026)
- Advancing Abductive Reasoning in Knowledge Graphs through Complex Logical Hypothesis Generation (2024)
- Knowledge Graph-Based Hypothesis Generation and Experimental Validation in Yeast (2026)

