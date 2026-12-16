# Phase 25 spec: probes of the missing atom

*Pasted verbatim from `misc/PHASE25_INSTRUCTIONS.md` (Stream B, Part 2), written 2026-12-16 in the MIRA Project chat.*

**Question.** For the 17 ASTRAL targets blocked by one precursor (Q8), is the missing atom absent for that target, or present in the model but never said? Can a supply rule built from the model's own vocabulary, or from periodic-table neighbors, do as well as the element-filtered pool, with better validity? Model: Base (Qwen3-8B), with the same decoding and chat template as 22D/23B. Seeds as in 23B (2311–2313).

**25A. Hidden ranking (teacher-forced log-probs).** For each blocked target, the candidate set is that target's 23B arm (c) pool (element-subset filter, logged in `data/novelty/phase23/`). The prompt is 22D's, with an empty think block. Score each candidate compound as a precursor in two variants:
- (i) First precursor: score the compound as the first item of the precursor list.
- (ii) Completion: ASTRAL's other precursors are already written; score the compound as the next item.

Use the summed log-prob of the compound's tokens as the primary score and the per-token mean as secondary. Metric: the missing atom's percentile rank within the pool. Controls: the 17 ASTRAL targets whose sets Base does write, each precursor scored the same way. Also report the log-odds of the missing atom against the compound Base most often writes in that slot (from the d1024 samples).
- P-25A-1: median percentile of the missing atom in variant (ii) across the 17 targets ≥ 0.80. If it holds, the atom is present but unsaid. If it fails, it is absent for the target. Report it either way.
- P-25A-2 (sanity): median control percentile ≥ 0.90.

**25B. Said, not answered (KNiPO4 / KPO3).** Take Base's d1024 samples for KNiPO4: the traces that mention KPO3 (141 expected; recount and report) and an equal number of traces that do not, matched by seed order. For each, keep the model's own trace, teacher-force the answer header, and score KPO3 against the precursor actually written in the slot where KPO3 belongs.
- P-25B-1: mentioning KPO3 raises its answer-slot log-prob by ≥ 1 nat (median, mention vs no mention), yet it stays below the written alternative in ≥ 80% of mention traces.

**25C. Supply rules (sampling only, 23B harness, same budget per arm: 3 seeds × 8 generations × 8 children per target, plus the shared generation 0).**
- Arm (e), own vocabulary: arm (c)'s pool ∩ compounds Base writes as a precursor for at least one other target in any d1024 sample set.
- Arm (f), periodic neighbors: for every compound Base writes for any target, form analogs by swapping one element for its same-group neighbor one period up or down. Keep analogs that exist in the Materials Project formula set and pass arm (c)'s element filter for the target.
- Compare to 23B's stored arm (c): 8/18 recovered, validity 0.33. Do not rerun (c).

**25C-0 (CPU, first).** Pool sizes for (e) and (f) per target, and coverage: whether each pool contains the missing atom.
- P-25C-1: both pools are smaller than (c)'s (median 108) and contain the missing atom for ≥ 12 of 17 targets.
- **Gate C0 (stop):** if either pool covers fewer than 6 of 17 targets, report and do not sample that arm.

**Gate S25 (stop).** One seed, 2 targets, generation 0 plus one child generation per arm. Report parse, validity and whether the swapped compound was kept, as in Gate S23.

**25C full run.**
- P-25C-2: (e) and (f) each recover ≥ 8 of the 18 Base-unseen sets.
- P-25C-3: validity of (e) and of (f) exceeds 0.33.
- Report chance rates as in P-23B-2 (1/C(N, k) per child, Poisson-binomial tail).

**Outputs.** `results/phase25/p25a.json`, `p25b.json`, `p25c.json` and `docs/phases/PHASE25_RESULTS.md`, in the same format as PHASE23_RESULTS, ending each block with "What this says about Q8."