# CLAUDE.md — MIRA orientation for a coding agent

Read this first. It is the map, not the territory: the deep doc family lives in
`misc/some_claude_files/` (read on demand, order at the bottom). This file is
accurate as of **2026-10-16**; if the calendar says otherwise, verify against
the repo before trusting specifics.

## What this project is

Fine-tune Qwen3-8B (QLoRA r16/α32) to generate **solid-state synthesis routes**
(precursors + operations with T/time/atmosphere as JSON after a `<think>` block)
for inorganic compounds. Two stages: SFT on DeepSeek teacher traces (filtered
≥0.65 by the validator), then RL (GRPO/**GDPO** = per-check z-normalized
multi-reward, TRL 1.8.0 `multi_objective_aggregation`) against **`validator.py`**
— a deterministic physics oracle (pymatgen + Materials Project phase-diagram
shard cache), NOT reference-recipe matching. The validator emits a factored
10-check reward vector + per-check gradeability tags; sentinel-tagged
("ungradeable") checks are excluded from reward by None-propagation at every
level. The scientific question: does RL expand the synthesis-capability
boundary or merely sharpen SFT's distribution — and can a factored verifier
show *which* subskills moved?

**Answer as of 2026-10-28 (Phase 16 and 17 both closed).** On-policy
practice (GDPO) reweights inside the model's existing range of recipes and adds
none. This held under two very different rewards: the checker (capacity ~14%)
and ranker v2 (capacity 46.3%). Both reached 14/35 ASTRAL rule-picked hits, and
neither cleared RS-SFT's resampling floor for new recipes at step 100, 200 or
300 (findings 30-33). Fine-tuning on the model's own valid samples (RS-SFT, E3,
E3c) does add recipes; filtering for rare ones adds nothing (finding 31). The
same behaviour is already reported on maths, so the paper's distinct
contributions are (a) the external lab referee and the verifier-validity
critique (findings 16-29), and (b) **Phase 17: measuring why**: the shape of
each step's probability change, the gradient terms that cause it, and where in
the network it is written — closed, see finding 34. Plan, predictions and the
closing results: `docs/phases/PHASE17_PREREG.md`, `docs/phases/PHASE17_RESULTS.md`.
The older interp probes (findings 12-14) are not on the paper's main line.

## Central diagnosis (read this before proposing anything)

**The validator measures validity, not quality.** RLVR works where the verifier
can *rank* candidates — math has abundant wrong answers, code has failing tests.
MIRA's checks are validity gates that a well-trained 8B on a textbook-route
corpus almost always passes:

| check | mean | model fails it |
|---|---|---|
| target_match | 1.000 | never |
| temperature_plausible | 0.999 | never |
| precursors_exist | 0.998 | ~never |
| operation_order | 0.994 | rarely |
| charge_neutrality | 0.909 | across targets, never *within* a group |

**A channel is live only when the model fails it sometimes.** This is why
reward capacity is stuck at ~14–17% regardless of what is done to the prompt
(finding 9), why channel-aligned activation directions do not exist (finding 5),
and why GDPO could only sharpen (finding 4). Capacity is a property of the
**reward–policy pair**; interventions that change only the policy cannot move it.

Corollary for design: the single measured quantity with genuine within-group
variance in the whole hardening probe was **inventory adherence at 85.4%** —
a 15% failure rate, measured post-hoc and never rewarded. Any future reward
channel must be something the model fails at a meaningful rate.

## The argument object (`argument/`) — the project's memory of what we claim and why

`argument/mira_argument.json` encodes the whole project as one typed graph: questions, experiments
(done / running / planned / cancelled), results (verdict + source), claims, datasets, methods,
assumptions, bugs, literature, and the edges between them. `argument/engine.py` computes from it:
claim credence, leverage (gradients over every judgment call), revisit classes per question
(circle / tight / shift / repair / spiral), contradictions, repeats (re-proposals, confound reuse,
restated claims, recurring bug classes), and the swing of every planned experiment.
`argument/out/atlas.html` is the visual (open in a browser). Spec: `argument/SCHEMA.md`.

**Rules for any agent working on MIRA:**
1. **Before proposing or launching a phase**, read `argument/out/diagnostics.json` (`revisits`,
   `flags`, `tensions`, `swings`). If the planned step is a **circle** (same data, same methods),
   repeats a cancelled or already-run experiment, or reuses a dataset flagged as confounded for that
   question, say so to the user before running it.
2. **Register before running.** Add the phase's nodes first: its question (or reuse one), the
   experiment with `status: "planned"`, its datasets/methods (`uses`), and a `hypothetical` block
   naming the claims it could move. Then rebuild: `uv run python argument/build.py`.
3. **After results**, add result nodes (`verdict`, `q`, `src` = the results doc + prediction id),
   `supports`/`attacks` edges with a `w` and a `note`, any bug found (`invalidates` with `sev`, or
   `taints_dataset`), `repairs` edges, and set the experiment's `status` to `done`. Rebuild.
4. **Never rename or delete node ids** (history and dates hang off them). Edit judgment numbers
   (`w`, `quality`, `sev`, `risk`) only with a `note` saying why. Never hand-edit `argument/out/`.
5. Include `argument/` changes in the list of files you hand the user (he commits).
6. **Logging is mandatory, not optional.** No phase, gate, probe, bug fix or decision is "done" until
   it is in `argument/mira_argument.json` and `argument/out/` is rebuilt in the same commit as the
   results. That includes: cancelled or abandoned experiments (`status: "cancelled"` + a `note` with
   the reason), failed predictions (result node with `verdict: "fail"`), bugs found mid-run, changes
   of plan the user makes in chat (add a `note` on the affected experiment), and any claim the user
   or a chat proposes for the paper (`type: "claim"`, `role: "candidate"`).
7. **End-of-task check.** Before reporting a task finished, run `uv run python argument/build.py`
   and confirm: (a) every new file under `results/` and `docs/phases/` is cited by some node's `src`;
   (b) every experiment dated in the past has `status` done or cancelled; (c) `diagnostics.json`
   `flags` and `tensions` were read, and anything new in them is mentioned in your report.
   If the object and the docs disagree, the docs win; fix the object and say so.

## Repo map

- `argument/` — the argument object, engine and atlas (see the section above).

- `validator.py` — the oracle. `VALIDATOR_VERSION` bumps on scoring changes. **The user owns this file; check before touching it.**
- `core/` — data/model/reward/observability. `core/reward.py::make_check_reward_fns` builds the RL reward vector (currently the 5-channel `RUN3_CHECKS`, uniform weights).
- `experiments/` — sft.py, grpo.py (base), gdpo.py (thin override), sft_grpo.py. `train.py` is the CLI dispatcher.
- `data/` — `sft_v3/` (1,217/157/157), `rl/` (6,568 prompts, SFT-disjoint), `rl_run3/` (run-3's filtered set), `cache/` (pd shards + formula set — **never delete anything here**), `raw/synthesis_clean.json` (17.6k Kononova literature routes).
- `runs/` — checkpoints. `sft-qlora-sft-v3-2nd-rank16/` (SFT, the RL-init), `gdpo-qlora-gdpo-v3/checkpoint-{100,200,300}` (run 1), `gdpo-qlora-beta-ablation-probe/` (run 2). `gdpo-qlora-gdpo-v4/` = killed run 3, dead artifact.
- `manifold_visualization/act_geo/` — activation cache (`cache/*_probe.npz`, `cache/*_completions.npz`) + `pass1_geometry.json`, `pass2_channels.json`. **Reusable: the interp probes below need no new forward passes for the probe-set work.**
- `misc/` — **gitignored scratch**: probes, results, the doc family.
- `run_logs/`, `run_*.sh` — tmux runners with ntfy pings.
- `tests/test_validator.py` — 43 assertions; run after ANY validator change: `uv run python tests/test_validator.py`.

## Verified findings (the load-bearing numbers)

1. **Reward capacity = 14%** (z-variance 1.43/10): only `amount_accuracy` (0.60) and `thermodynamic_favorable` (0.36) are alive within-group. 8/10 channels contribute no gradient (saturated, prompt-determined, or diversity-limited).
2. **Diversity collapse is structural**: ~2.0 distinct precursor sets/group of 8, flat across T=1.0–1.5 and across runs. Temperature is not a lever; it was an SFT property, not RL-caused.
3. **Closed-book ≡ open-book** (|Δp̂| ≤ 0.04): the model never used the PD context (attention "read early, discounted late"). Closed-book is default: 2× cheaper.
4. **pass@k n=200, k=16 (2026-08-23, THE decision result)**: SFT 0.870 vs GDPO-300 0.880 → paired diff **+1.0 pt** (median 0; 188/200 ties, 7 vs 5 decisive). The pre-set bar was ≥5 pts. **300 steps of GDPO did not expand the boundary.** The n=15 +6.6pt signal was small-n noise. Gap *shrinks* with k (+2.4 at k=1 → +1.0 at k=16), McNemar p=0.77 — the textbook **sharpening** signature.
5. **Activation geometry (2026-08-21)**: channel-aligned activation directions (z-weighted) do NOT separate from a within-group permutation null at any layer in base/SFT/GDPO-300 (median p 0.2–0.4, 0/37 layers p<0.05). CKA base→SFT 0.92, SFT→GDPO 0.96. No linear channel-subspace signal at pooled-completion resolution. **Caveat: mean-pooled over ~4,700 tokens; a localized-pooling redo is cheap and unrun.**
6. **Validity read (2026-08-18)**: 20 validator-≥0.9 completions vs literature (`misc/validity_read_20.md`) — mostly plausible route families, BUT confirmed the temperature hack: median **+200 °C** above literature across 18 comparable routes (15/18 hotter, extremes to +750 °C). AgCa₂Mg₂V₃O₁₂ scored 1.000 with a 1300 °C sinter (Ag volatilizes); `temperature_plausible` only checks a 100–2000 °C window.
7. β=0.001, lr=1e-5 confirmed (run-2 ablation: KL rose 3.7×, no collapse, clip_ratio=0).
8. Gradeability flap: up to 60% of fractional targets get graded by different channel sets across samples — run-3 dataset filters to stable-tag targets (strict = constant tag vector).
9. **Hardening probe — PRE-REGISTERED PREDICTION FAILED (2026-08-25)**. 5 conditions × 40 targets × 8 samples on the SFT policy. Predicted capacity 14% → 40%+; observed:

   | condition | capacity | routes/grp | % identical | p̂@0.9 |
   |---|---|---|---|---|
   | baseline | 16.4% | 2.17 | 37.5% | 0.646 |
   | temp_ceiling | **17.7%** | 2.15 | 37.5% | 0.639 |
   | inventory | 16.4% | **1.65** | **62.5%** | 0.658 |
   | atmosphere | 16.3% | 2.10 | 35.0% | 0.702 |
   | combined | 16.1% | 1.75 | 55.0% | 0.641 |

   **The constraints bound** (temp adherence 100%, inventory 85.4%) — this is a
   real null, not a prompt failure. Two sub-findings:
   - **Constraining the action space REDUCED diversity** (inventory: 2.17 → 1.65 routes/group, 37.5% → 62.5% identical). Restricting reagents removed the alternatives the model had been varying over. The prediction was backwards.
   - **The temperature hack is instrumental, not ignorance.** Under a ceiling the model complies 100% (mean max-T 993 °C) vs +200 °C median unconstrained. It *can* control T precisely; it inflates only because the validator grades ΔG at the model's own reported T. Confirmed by intervention, not correlation. Ironically `temperature_plausible` stayed 100% dead under the condition designed to revive it — perfect compliance means zero variance.
   - Four channels are 100% zero-std in *every* condition: `charge_neutrality`, `target_match`, `target_stability`, `temperature_plausible`. Nothing done to the prompt moves them.

10. **SFT REDISTRIBUTES CAPABILITY, IT DOES NOT UNIFORMLY IMPROVE IT (2026-08-23)** — the largest clean differential signal in the project, and currently the most publishable finding. pass@1 by stratum, SFT vs base, n=200:

    | stratum | Δ pass@1 | n |
    |---|---|---|
    | frac × interpolated | **+0.149** | 74 |
    | frac × ungradeable | **+0.106** | 20 |
    | int × discrete | −0.008 | 56 |
    | int × interpolated | −0.028 | 31 |
    | int × ungradeable | **−0.089** | 19 |

    A **24-point swing** between strata. The aggregate +5.1 pt gain is a weighted
    average of a real gain on doped/solid-solution targets and a real loss on
    integer-stoichiometry ones — consistent with distillation moving the model
    toward the corpus distribution (Kononova is fractional-heavy) and away from
    what the base model already knew. GDPO by contrast is ~uniform across strata
    (+0.01 to +0.05), consistent with sharpening. **Nobody reports this because
    nobody breaks pass@1 out by structural stratum.**

11. **Hard-zero pocket**: 12/104 targets (11.5%) score 0/16 at bar 0.9, and they are chemically coherent — complex site-substituted perovskites (`Ba(Zn₀.₃₃Ta₀.₆₇)O₃`, `Ca(Mg₀.₃₃Nb₀.₆₇)O₃`, `BaCe₀.₇Zr₀.₁Y₀.₁Yb₀.₁O₃`), non-oxides (`Si₀.₀₅Al₀.₉₅N`, `Li₂PO₂N`), alloys (`Mg₉₈.₅Gd₁Zn₀.₅`), unusual oxidation states (`Li₂NiO₂`, `SrBiO₂.₅`). Base pass@16 = 0.835 — there were only 16.5 pts of headroom to begin with; SFT captured 21%, GDPO 27%.

12. **Interp probe A — success IS predictable from representation (2026-08-26, hardened)**. Linear probe on prompt activations, 200 targets, 5-fold CV, 2000-sample bootstrap. Continuous pass@1 is NOT predictable (R² negative at every layer, every checkpoint). Binary hit/miss IS, at **mid-late layers**:

    | checkpoint | best layer | AUC | 95% CI |
    |---|---|---|---|
    | base | 26 | 0.745 | [0.653, 0.828] |
    | sft | 21 | 0.767 | [0.662, 0.857] |
    | gdpo300 | 20 | 0.729 | [0.598, 0.840] |

    All CIs clear 0.5. **CIs overlap heavily across checkpoints — do NOT claim SFT's 0.767 beats base's 0.745.** A usable calibrated-confidence signal: the representation knows, before generating, whether the model is likely to fail. (v1 reporting bug, now fixed: "best layer" selected on R², printing layer 0 — the worst layer by AUC — and making a real result look null.)
13. **Interp probe B — SFT rotates the frac/int direction progressively with depth (2026-08-26, hardened)**. Diff-of-means direction between fractional and integer targets (frac=94, int=106), perm_p=0.000 at 36/37 layers. `cos(d_base, d_sft)` by layer:

    | layer | 1 | 4 | 10 | 15 | 20 | 25 | 30 | 36 |
    |---|---|---|---|---|---|---|---|---|
    | cos | 0.997 | 0.971 | 0.858 | 0.647 | 0.535 | 0.465 | 0.379 | **0.244** |

    **Random-direction null (d=4096, 2000 pairs): mean 0.0002, 5–95% band [−0.025, +0.026].** So 0.244 is ~9× the null's upper band → **SFT rotates the direction ~76° by the final layer but does NOT replace it.** Progressive reorganization, not overwriting. ‖d_sft‖/‖d_base‖ = 0.85. Held-out projection-vs-Δpass@1 Spearman ρ≈0.31, p<1e-5, consistent across all three checkpoints (layer 3). Mechanistic signature of finding 10's redistribution, localized to depth; same architectural shape as the PD-attention "read early, discounted late" result. Caveat: early-layer alignment (0.997) is trivially lexical — fractional formula strings contain decimal points. **OPEN BUG: `held_out_auc_frac_vs_int` and `held_out_cohens_d` are None at all 37 layers — the held-out separation refit did not run or failed silently. The held-out Spearman did run. Chase this: held-out separation is what shows the direction generalizes rather than fitting the 200 targets it was built from.**
14. **Interp probe C — hard-zeros are separable, but shallower and weaker than v1 suggested (2026-08-26, with malformed-formula ablation)**. 17/200 targets score 0/16 on base AND sft AND gdpo300. Logistic probe on **base** activations, LOO AUC:

    | set | best layer | AUC there | AUC at layer 22 | sig layers |
    |---|---|---|---|---|
    | full 17 | 22 | 0.821 [0.706, 0.913] | 0.821 | 36/37 |
    | reduced 12 (malformed dropped) | **3** | 0.786 [0.629, 0.916] | **0.716** | 36/37 |

    **The pre-registered rule (AUC >0.75 at layer ~22 on the reduced set) was NOT met: 0.716.** Separability survives everywhere (36/37 layers p<0.001, layer-0 control at chance), but the deep-layer peak in the full set was substantially driven by the 5 malformed corpus artifacts (`BaCrO`, `MgSnZnO`, `LiFeBO3C`, `Eu4Y1`, `ReBa2Cu3O`); on chemically-real hard-zeros the signal is strongest at **layer 3**. Honest claim: *hard-zero targets are linearly separable in base activations (AUC 0.79 at layer 3), but the effect is closer to a formula-family feature than to deep synthesis reasoning.* **The script's auto-verdict "FINDING STANDS" is too strong — do not quote it.** The earlier layer-22 / CKA-dip convergence does NOT survive; drop it. **OPEN BUG: `layer0_negative_control` reports AUC = 0.000, not ~0.5. A perfectly-inverted classifier ≠ chance; likely a sign convention or a degenerate constant-prediction case. `perm_p`=1.000 gives the right conclusion (no signal) but the 0.000 must be explained before publication.**

15. **Low-temperature objective probe — PARTIAL, below the pre-registered bar (2026-08-27)**. 40 targets × 8 samples, SFT policy, closed-book. Soft prompt preference for lower processing temperature + a `temperature_economy` channel gated on thermodynamic feasibility.

    | | baseline | low_temp |
    |---|---|---|
    | capacity (10 original channels) | 16.4% | 19.0% |
    | **capacity (incl. `temperature_economy`, 11 ch)** | — | **23.8%** |
    | routes/group | 2.17 | 2.15 |
    | p̂@0.9 | 0.646 | 0.610 |
    | mean reward | 0.919 | 0.911 |

    **Pre-registered rule: >40% → run 4; <25% → fifth falsification. Result 23.8% — just under the failure line.** But it is the first intervention that did anything real:
    - `temperature_economy` z-var **0.721** — the healthiest channel ever produced here, beating `amount_accuracy` (0.62). Within-group std 0.141; only **6/37 groups** flat (84% informative). Mean 0.340, spread across the range (98 completions at 0.0, 21 at 1.0).
    - **Two untouched channels partially revived**: `operation_order` z-var 0.227→0.394 (+74%, zero-std groups 72.5%→55.0%), `precursors_exist` 0.022→0.064 (+186%, 97.5%→92.5%). This is the predicted causal chain — temperature pressure forces different precursor families (carbonates decompose below oxides) → different operation sequences → previously-blind checks can see it.
    - **Why it stalled**: mean reported max-T under the soft objective = **1056 °C**, *higher* than the 993 °C produced under a hard ceiling (finding 9). ~1/3 of completions scored 0.0 on temperature_economy, i.e. blew past `T_ref` entirely. The model treated the preference as advisory. This is the spec's first listed failure mode — a prompt-strength problem, not a null.
    - Cost: paired Δp̂@0.9 = −0.037 (95% CI [−0.077, +0.001]), Δmean-reward = −0.008 (CI [−0.016, −0.001]). Small, marginal, expected direction.
    - Note: `adherence` is empty for baseline records (no `max_T_reported`), so the baseline-vs-low_temp temperature comparison uses finding 9's ceiling condition as the reference point.

16. **THREE-MODEL ASTRAL AT n=32 — SFT DESTROYS A BASE CAPABILITY THE VERIFIER WOULD HAVE REWARDED (2026-09-03)**. 35 targets × 32 samples, base / SFT / GDPO-300, identical code path.

    | model | proposes better set | proposes conventional | validator: better | validator: conventional | **gap** | mean max-T |
    |---|---|---|---|---|---|---|
    | **base** | **10/35** | 24/35 | 0.993 (n=22) | 0.972 (n=309) | **+0.021** | 1026.5 °C |
    | **SFT** | **1/35**¹ | 32/35 | 0.852 (n=2) | 0.905 (n=525) | **−0.053** | 963.2 °C |
    | **GDPO-300** | **3/35** | 31/35 | 0.967 (n=4) | 0.918 (n=530) | **+0.049** | 1017.1 °C |

    ¹ Exact match is 0/35; 1/35 only counts if a strict superset of the predicted precursor set (LiZnBO3: model adds Li2CO3 to the predicted LiBO2+ZnO) is also treated as a hit. See `docs/phases/PHASE15_DISTRIBUTIONAL.md`. base-vs-SFT collapse is significant either way (exact McNemar p=0.0020 exact match, p=0.0039 superset-inclusive).

    - **base → SFT loss is significant**: exact McNemar **p = 0.0020** (10 lost, 0 gained; exact match), p = 0.0039 counting the superset hit, p = 0.0078 on the clean 22. The old "0.004–0.012" predates the exact recount (`results/ledger/CLAIMS_LEDGER.md`, `L5.mcnemar`).
    - **SFT → GDPO recovery is NOT**: p ≈ 0.5–0.6, recovers ~22% of what was lost. Report as "consistent with partial recovery," never as recovery.
    - base vs GDPO borderline (p = 0.016–0.092) — after RL the model is plausibly still below where it started.
    - **n=8 was severely underpowered**: base read 3/35 at n=8 vs 10/35 at n=32. The earlier three-model table (old finding 16 / H4) is superseded.
    - **THE DECISIVE COLUMN IS THE GAP.** SFT is the *only* model that scores the experimentally-superior routes **below** conventional ones. Base prefers them; GDPO prefers them most. **The verifier points the right way; the policy cannot get there.** This is a support problem, not a reward problem.
    - Temperature overshoot vs the temperature at which the lab's *conventional* recipe worked best (mean 763 °C; rule-picked recipes' mean is 746 °C): base **+264 °C**, SFT **+200**, GDPO **+254**. SFT moved toward realistic temperatures; RL pushed back up — finding 6's hack as a three-point arc on unseen data.

17. **THE GEOMETRIC CONSEQUENCE — REVISED 2026-09-06, the original attribution was wrong.**

    **Correction first, verified empirically not read from source:** the GDPO KL reference has **always been base Qwen3-8B, never SFT**. No adapter is ever named `"ref"`, so TRL's `use_adapter` resolves to `disable_adapter()`, which is bit-identical to a freshly loaded base model (`run_debug_and_analysis/verify_ref_model_identity.py`: max |logit diff| vs fresh base = **0.000000**; vs the SFT policy = 10.05). PHASE11_REVISED's "re-anchor the KL to base" Step 1 was therefore a **config no-op** — caught before launch, saving ~5 GPU-days.

    **So the support freeze was never caused by the KL anchor.** The correct mechanism: π\* ∝ π_ref·exp(r/β) is the **optimum, not the trajectory**. Policy gradient does local ascent with 𝔼_{y∼π_θ}[∇log π_θ(y)·A(y)] — the expectation is over the **current policy**, not the reference. A route π_θ never samples is never scored and never reinforced, whatever mass π_ref assigns it; at β=0.001 the pull toward base is negligible. This is the **absorbing boundary** (Vol II Part 1): the gradient for any output is gated by its own sampling probability.

    **The binding axis is the sampling distribution (axis 4), not the reference policy (axis 3).** The revision makes the claim *stronger* — it holds for on-policy RL generally, not only KL-anchored RL — and it predicts the Phase 11 results exactly: changing what gets sampled (the init) worked; changing the reference would not have.

    **Axes MIRA has moved on:** the reward (five interventions) and β (run 2) — both **within-face**, i.e. they reweight inside the current support without changing it. **Support-changing axes:** the **sampling/initialization distribution** (axis 4 — RS-SFT, format-only SFT), the **projection type** (inserting an m-projection; forward KL is *forced* to cover its data's support), and the **sample space Ω** itself (schema / tool-call changes, e.g. Chain-of-Abstraction). The simplex is stratified by support — distributions on a subset S form a face Δ(S) — and e-geodesics cannot leave a face while m-geodesics (mixtures) can. SFT is m-projection and **can** change support; RL is e-projection and, on-policy, **cannot**.

18. **PHASE 11 — RS-SFT FROM BASE RETAINS WHAT CORPUS FINE-TUNING DESTROYS (2026-09-06)**. ASTRAL, 35 targets × 32 samples:

    | model | predicted | conventional | mean reward | max-T | overshoot |
    |---|---|---|---|---|---|
    | base | 10/35 | 24/35 | 0.948 | 1026.5 | +264 |
    | format-only SFT | 11/35 | 31/35 | 0.937 | 1070.8 | +308 |
    | **RS-SFT from base** | **10/35** | **17/35** | **0.972** | **934.2** | **+171** |
    | full SFT | 1/35¹ | 32/35 | 0.888 | 963.2 | +200 |
    | GDPO-300 (from full SFT) | 3/35 | 31/35 | 0.894 | 1017.1 | +254 |

    ¹ Exact match is 0/35; 1/35 only counts if a strict superset of the predicted precursor set (LiZnBO3: model adds Li2CO3 to the predicted LiBO2+ZnO) is also treated as a hit. See `docs/phases/PHASE15_DISTRIBUTIONAL.md`. base-vs-SFT collapse is significant either way (exact McNemar p=0.0020 exact match, p=0.0039 superset-inclusive).

    - **RS-SFT vs full SFT on predicted hits: exact McNemar p = 0.002** (10 gained, 0 lost). Same significance as base-vs-SFT. 295 survivors from 400 base-generated targets, validator bar 0.9, 73.75% survival, fine-tuned from base.
    - **Conventional 17/35 is the lowest of anything including base** (p = 0.016 best case) — it moved *away* from convention rather than merely avoiding collapse.
    - **Lowest temperature overshoot (+171 °C).** The strongest number in the table, because temperature is externally checkable while the validator reward is not (H1: chance agreement with experiment). Do not lead with the 0.972.
    - **Format-only is an interesting negative**: retains base's hit rate (11/35, p = 1.0 vs base) but conventional climbed 24→31 and temperature got *worse* (+308, worst of all). A few hundred examples for one epoch still pulled it toward convention. Format installation is not free.
    - **Confirms the central claim**: it is fine-tuning *on the external corpus* that closed the loop, not fine-tuning per se.

19. **Ranker v2 FAILED the external gate — with a caveat that must be stated (2026-09-06).** Agreement 21/35 = 60.0% against a pre-registered 24/35 bar; Spearman 0.133, weaker than the plain validator's 0.228. Stopping was correct.

    **But three of eight channels were ungradeable on all 35 pairs** (`temperature_economy`, `slice_competing_phases`, `precursor_decomposition_match`) because ASTRAL supplies precursor *species* without molar ratios or per-route temperature sweeps. The gate tested a ranker running on roughly half its channels. **Honest claim: "failed the gate as evaluated, on a dataset that cannot exercise several of its channels"** — a data-compatibility failure as much as a design failure. Do **not** write "two verifier generations failed external validation" without this caveat.

    **Do not lean on the `n_precursors` result** (9/17 disagreements, reported as "worse than chance"). 9/17 is *exactly* chance at n=17 and is not evidence against ASTRAL's principle 1. A separate real confound: ASTRAL's missing molar ratios make 3-precursor stoichiometry harder for the balance solver to close, systematically favouring 2-precursor routes at the gate stage independent of chemistry.

20. **Phase 12's KL estimator exploded on the β=0.001 relaunch; fixed by dropping β, not patching the estimator (2026-09-10).** GDPO-from-RS-SFT's first launch (`gdpo-qlora-gdpo-phase12-rssft`) was killed at step 96: KL rose 1.32→97.2→**1.99e11** across steps 25/50/75, loss became ~99.99% KL penalty (β·KL≈1.99e8 vs logged loss 2.07e8), grad_norm collapsed 616→1.84→0.072 (one outlier update, then no training signal at all), reward declining monotonically 3.88→3.80→3.68. **Mechanism**: TRL 1.8.0's k3/Schulman KL estimator (`exp(ref_logp−policy_logp) − (ref_logp−policy_logp) − 1`) is unbiased but unbounded above with infinite variance under heavy-tailed log-ratios — one token the policy has driven far below the reference's probability can dominate a batch mean. `epsilon_high=5.0` clips the policy-loss importance ratio, never this KL term. Root-cause token hunt (`research/diagnose_kl_blowup.py`, 476 completions, RS-SFT-from-base as an approximate stand-in for the unrecoverable step-75 policy): max r=15.88 nats, short of the ~35–37 a single token would need at face value — inconclusive on magnitude, but 7/10 top hits are digit tokens embedded in fractional-stoichiometry arithmetic, directionally consistent with the fractional/doped stratum's known fragility. **Fix: β=0 for the relaunch**, not a per-token clamp — Arm A's own KL (0.001–0.003) already contributed a negligible ~2e-6 to its loss, DAPO drops the KL term entirely in long-horizon RLVR once the policy is meant to move from the reference, and finding 17 already established the reference doesn't bind at this β anyway. Relaunch was clean: zero `train/kl` logged at any point, grad_norm never exceeded ~0.45. Source: `docs/phases/PHASE12_RESULTS.md`.

21. **Phase 12 pre-launch diagnostics: a real, predicted-in-advance `operation_order` variance drop, and a parse-failure fix that halved fractional-stratum attrition (2026-09-08/09).** (1) Smoke gate (20 steps): `operation_order` read exactly 1.000 across all 311 scored completions — zero variance against a historical zero-std-group rate of 78.8% (P(zero variance | baseline) ≈ 0.788³⁹ ≈ 1e-4 at ~39 groups). Mechanism identified *before* the full run: RS-SFT trained on validator-filtered survivors at bar 0.9, so every training example already had good operation ordering — **on-policy RL cannot revive a channel it never fails.** Predicted "`operation_order` stays dead throughout" in advance; confirmed exactly at checkpoint 300 (0.000 on all 4 probe readings). (2) Parse-failure investigation: an 18.2% smoke-sample parse-failure rate, concentrated on fractional/doped targets (the same stratum finding 10 flagged), traced to two `parse_completion` bugs (invalid-JSON fraction literals; naive brace-span crossing multiple JSON objects) and repaired, dropping the rate to 12.4% (69→47/380). 46/47 residual failures are `max_new_tokens=8192` truncations, disproportionately on fractional/doped targets — a second, validator-independent confirmation that this stratum needs more `<think>` budget. **Decision: launch at 12.4%, do not raise the token cap** — instrumented live via a per-stratum W&B alert instead, to avoid moving two variables against Arm A at once (init and token budget). Source: `docs/phases/PHASE12_RESULTS.md`.

22. **Phase 12 settled: GDPO from RS-SFT AMPLIFIED the predicted-route rate — the project's first positive RL result (2026-09-16/19).** Checkpoint 300, the pre-registered stopping point (not resumed toward 600, to avoid turning one pre-registered read into two with the chance to pick the favorable one). ASTRAL n=32:

    | | RS-SFT (init) | GDPO-phase12-β0 (ckpt 300) |
    |---|---|---|
    | predicted hits | 10/35 | **14/35** |
    | conventional hits | 17/35 | 17/35 (flat, McNemar p=1) |
    | mean reward | 0.972 | 0.982 |
    | mean max-T | 934.2 °C | 976.1 °C (+41.9, vs full-SFT→GDPO's +53.9) |

    **VERDICT: AMPLIFIED** (14/35 clears the pre-registered >12/35 bar) — RL moved the policy further toward ASTRAL-predicted routes than RS-SFT's own init, without regressing toward convention (unlike full-SFT→GDPO's 17→31 pull back). McNemar on the 4 discordant gains (`BaLiBO3`, `KLi(PO3)2`, `Li2TiSiO5`, `NaSrBO3` — all one-directional, 0 losses) is not significant at the conventional bar (one-sided exact p=0.0625): report as "consistent with amplification, not yet statistically decisive," never as confirmed. **A specific alternative explanation was checked and cleared**: Phase 13's ammonium/balance-solver bug plausibly shaped which routes passed RS-SFT's filter (ammonium-precursor prevalence 12.14%→2.03% in RS-SFT's survivors, a proxy comparison), raising the concern that RS-SFT's gain was an "accidental ablation" of ammonium-affected targets' conventional routes. Direct check (`research/ammonium_ablation_check.py`): 3 of the 4 GDPO gains are in the ammonium-**un**affected group (base/RS-SFT/GDPO there: 47.1%→52.9%→70.6%); the ammonium-affected group is flat and low throughout (11.1%→5.6%→11.1%). **The improvement trajectory sits exactly where the bug has no purchase** — the alternative explanation is ruled out, not merely unaddressed. This is also Phase 13's gate answer: it gave Phase 13's comparator reward a genuine positive result to try to build on, so finding 18 (RS-SFT retention) does not stand alone as the project's only positive result. **Fragility caveat added 2026-10-28 (Phase 17, Block A)**: a paired bootstrap of Phase12@300's hits minus RS-SFT's hits, using the SAME resampled draw positions for both models per target (so common per-target sampling noise cancels in the diff rather than inflating the CI), gives median diff = **2** hits, 95% CI **[-1, 5]** — includes 0. The 14-vs-10 point estimate is unchanged and the paired check does not overturn the result, but "consistent with amplification, not yet statistically decisive" (already this finding's own framing) should be read with this interval attached, not as a stronger claim than that. Source: `docs/phases/PHASE12_RESULTS.md`.

23. **Phase 13 stopping decision: the comparator's discriminative power on ASTRAL's 35 pairs is structurally zero; Phase 14 does not launch (2026-09-19).** Iteration 1's headline number (N_pref=17/35) was uninformative by construction — a comparator that unconditionally prefers "predicted" scores 35/35 on this metric, so 17 is not evidence of working physics. Traced to `C7_gas_evolution`'s MAD-scale calibration failure: raw diff always ∈{0.5,1.0,1.5}, MAD scale 2.085e-5 (computed from a corpus where most completions release no gas), inflating this one channel ~50,000x and producing 99.99% of every nonzero margin — **finding 20's failure mode in a different file**: a robust-scale estimator silently becoming the entire signal. **The deeper problem survives the scale-calibration fix (iteration 2)**: every one of ASTRAL's 35 pairs has traditional=exactly-3-precursors, predicted=exactly-2 (baked into ASTRAL's own selection principle, not an artifact), so any precursor-count/class-sensitive channel is a **deterministic function of the label**, not an independent signal. Corrected iteration-2 primary endpoint: N_pref=35/35 (sign never varies), so sign agreement collapses to the dataset's own base rate (20/35=57.1%) — **the comparator's demonstrated discriminative power on these 35 pairs is zero.** Confirmed as a hard data-availability ceiling, not a shortcut: only 35 such pairs exist in this repository, and ASTRAL's own supplementary information does not contain a matched per-temperature sweep either (checked directly against the full 75-page arXiv SI — the only temperature data is an untabulated heatmap image). **Per the pre-registration's own rule, the gate was not cleared and Phase 14 does not launch** — a pre-registered stopping decision, not an abandoned effort. ARROWS³ (Nat. Commun. 2023, positive-and-negative robot-lab outcomes) was named as the concrete future-work path this data-availability ceiling requires — **picked up directly as Phase 15 Task 4 (finding 27)**. Source: `docs/phases/PHASE13_RESULTS.md`.

24. **Phase 15: the bare-oxide/carbonate shift is real, larger than the ASTRAL metric, and correctly computed but wrong-construct (2026-09-20 to 24).** GDPO's largest distributional effect on ASTRAL generations is invisible to the headline hit-rate metric. (**Wording rule:** the numbers in this paragraph are whole-sample shares, whose carbonate set includes alkaline-earth carbonates. A sentence about how lithium, sodium or potassium is sourced must use the per-alkali-choice shares: carbonate 72.9 → 98.2 → 45.9 → 18.1%, bare oxide 9.1 → 0.5 → 25.8 → 56.9%, base/SFT/RS-SFT/GDPO; ledger `L8.alkali_share`.) Bare-alkali-oxide share climbs base 8.6% → full SFT 0.5% → RS-SFT 25.1% → GDPO 56.3%, with carbonate share moving inversely (74.7% → 98.5% → 48.0% → 19.1%), while ASTRAL-predicted-set share stays flat at 2–4% throughout. The mechanism is fully traced: within 50 GDPO training groups pitting a bare-oxide completion against a carbonate one, `thermodynamic_favorable` is the only channel with a real within-group z-gap (1.29 SD), and this reflects a genuinely-computed, Gibbs-corrected ΔG(T) (Bartel descriptor + NIST-JANAF gas thermochemistry, CO₂ entropy included) that favors bare oxides by 0.19–0.32 eV/atom and **survives a finite-temperature correction** (shrinks 11–25%, never reverses, across every computable one of 5 matched pairs). This is not a validator bug. But real practice does the opposite: Lee et al. 2025 (*Sci. Data* 12:1969, 80,806 records) shows chemists choose carbonate over bare oxide 60.0% vs 2.5% of the time among alkali-containing targets (n=13,849 triples) — a ~24x preference — and among the 20/35 ASTRAL targets appearing in Lee's corpus, **zero** literature routes use a bare alkali oxide at all. Critically, this avoidance is **not** explained by worse published outcomes: no significant impurity-rate difference (pooled diff −0.3%, 95% CI [−3.0%,+2.3%], n=338 vs 7,616; target-matched +0.5%, CI [−3.9%,+5.0%], n=141 vs 1,295) — though outcome-selection in published literature means this doesn't settle unselected-attempt success rates. **GDPO is optimizing a real, correctly-computed thermodynamic quantity that turns out not to be the construct that determines real synthesis success** — kinetics, handling, and nucleation constraints the validator has no channel for. Source: `docs/phases/PHASE15_DISTRIBUTIONAL.md`, `docs/phases/PHASE15_EXTERNAL.md`.

25. **Phase 15: two distinct precursor-shift mechanisms, only one a bug.** GDPO's two largest precursor-class shifts on ASTRAL both move away from real chemist practice, for unrelated reasons. (1) **Ammonium-phosphate avoidance is a software bug**: the balance solver never tries a candidate volatile set containing NH₃ without N₂, so ammonium-salt routes fail `stoichiometry` catastrophically (gap −0.905, pass@0.9 9.5% n=137 vs H₃PO₄'s 99.1% n=215) — confirmed directly on base's own spontaneous ASTRAL generations, the broadest confirmation yet of the Phase 13 diagnosis. Real chemists prefer ammonium phosphate 10:1 over H₃PO₄+P₂O₅ (Lee et al., n=2,564 vs 263); RS-SFT/GDPO trained away from it for a software reason, not a chemistry one (share 23.8%→82.6%→4.9%→2.1%, base/SFT/RS-SFT/GDPO). (2) **Bare-oxide preference is not a bug** (finding 24) — a real, correctly-computed thermodynamic quantity that simply isn't what determines synthesis success. Source: `docs/phases/PHASE15_DISTRIBUTIONAL.md`, `docs/phases/PHASE15_EXTERNAL.md`.

26. **Phase 15: RS-SFT does not amplify its own training-set bias; GDPO does.** Correcting an earlier flawed measurement (which crossed prompt distributions): RS-SFT's ASTRAL-inference-time bare-oxide share (25.8%, n=1,134 triples) sits almost exactly at its own training set's share (28.8%, n=66 triples, only 64/295 training targets alkali-relevant) — no amplification between training composition and RS-SFT's own generation behavior. **The real amplification happens at the GDPO step**: RS-SFT-on-ASTRAL (25.8%) → GDPO-on-ASTRAL (56.9%) is a genuine ~2.2x further increase, driven by the within-group `thermodynamic_favorable` reward advantage (finding 24's z-gap of 1.29 SD), positive in every one of 5 step-buckets across training (too few groups per bucket, 4–17, to confirm a growth trend). A split-half noise-floor control confirms the real distributional shift happens at base→RS-SFT (Jaccard 0.328–0.484, clearly below both models' self-noise floors of 0.52–0.68); RS-SFT→GDPO's Jaccard (0.525) is statistically indistinguishable from GDPO's own resampling noise — **GDPO redistributes probability mass within RS-SFT's existing support, it does not add qualitatively new solutions.** Source: `docs/phases/PHASE15_DISTRIBUTIONAL.md`.

27. **Phase 15: two independently pre-registered external verifier gates, neither beats a trivial baseline.** The validator and `core/comparator.py` were both tested against real, independent data outside the training loop, pre-registered before scoring. **ARROWS³ robot-lab data** (4,870 real synthesis outcome pairs, YBCO/LTOPO/NTMO): on the primary YBCO endpoint (n=1,915, |Δ|≥5wt%), the validator's GDPO-vote rule (0.616 agreement) does not significantly beat the best trivial baseline (carbonate-free, 0.583; diff +0.033, 95% CI [−0.043,+0.112]), and the comparator (0.474) scores **below chance** and below every baseline (diff −0.109, CI [−0.226,+0.007]). Secondary replications on LTOPO/NTMO also fail to beat baseline (underpowered, n=67–77). A direct robot-lab Ba-source controlled test finds no significant yield advantage for the verifier's preferred source (mean diff +5.31 wt%, 95% CI [−3.36,+14.60], n=10 groups; sign test exactly 9/9). Diagnosis: the comparator's gates (not its scored channels) decide most pairs, and decide them badly (gate-decided agreement 0.445, below chance, n=943, vs channel-decided 0.513, n=704) — 16/47 (34%) of YBCO's `precursors_exist` gate failures trace entirely to `Y2(CO3)3`'s absence from Materials Project, a real, comparably-performing compound (finding 29). The best single channel (`thermodynamic_favorable`, 71.1% agreement alone) is 88% redundant with the carbonate-free baseline on pairs where both are decisive, and shows no signal beyond the carbonate dimension once it's held constant (agreement 0.522, CI [0.495,0.557], centered on chance). "Avoid carbonates" itself beats chance significantly (diff +0.083, CI [+0.010,+0.154]) — neither verifier improves on a two-line heuristic. Combined with ranker v2 (finding 19, ASTRAL, failed its gate): every external verifier evaluation this project has run has failed to clear a baseline-matched bar with a CI that excludes zero. Source: `docs/phases/PHASE15_ARROWS_RESULTS.md`, `docs/phases/PHASE15_ARROWS_INVENTORY.md`.

28. **Phase 15: policy-level teacher-forcing confirms the carbonate shift is class-based and yield-blind, with caveats.** Teacher-forcing exact log-probabilities (no sampling) of the precursor segment through base/RS-SFT/GDPO-300/full-SFT on 75 real ARROWS³ routes, pre-registered, found: (1) a leash test was **degenerate as specified** — ε=−20 was a specification error, miscalibrated for a ~51-token summed span, not a null result. (2) A quality-alignment test was **uninformative**, CI [−2.887,+2.585] too wide to distinguish an effect from none. (3) At the first precursor-token position, base already assigns non-trivial probability to each target's eventually-best route (3/3 ARROWS targets). (4) **The headline result**: `Δlog p(GDPO−RS-SFT)` on real measured-yield routes depends significantly on carbonate status (coefficient −1.979, 95% CI [−3.554,−0.352], n=75, robust to target fixed effects, a broader carbonate definition, and a length covariate — the raw coefficient is if anything conservative) but shows **no detectable dependence on the actual measured yield** (coefficient +0.020, CI [−0.006,+0.043]) once carbonate status is in the model — the CI does not exclude a moderate yield effect, though. This is a policy-level (not validator-score) signature consistent with GDPO inheriting `thermodynamic_favorable`'s carbonate preference; it does not itself establish the causal path. **Limitation**: every number above conditions on an empty `<think>` block, so absolute ranks/log p describe the answer distribution with reasoning skipped, not real generation behavior — an exploratory follow-up found GDPO's local, empty-think preference still favors the carbonate continuation at rank 1 on 3 held-out targets, contrasting with its 19.1% carbonate share in real *sampled* generations (finding 24) [E, untested: the shift may be expressed partly through the reasoning trace this probe cannot see]. Source: `docs/phases/PHASE15_DOSE_RESULTS.md`.

29. **Phase 15: `precursors_exist` measures database coverage, not chemical soundness.** Auditing every ARROWS³ gate failure by category found zero notation/parsing failures (category b is empty) and that 100% of YBCO's 16 `precursors_exist` failures trace to a single precursor, `Y2(CO3)3`, confirmed absent from Materials Project's formula set by direct membership check — while all 29 other distinct precursor formulas across all three targets (including parenthetical forms, peroxides, and complex ammonium-phosphate notations) parse cleanly and are present in MP. `Y2(CO3)3` appears in 16/47 (34%) of YBCO's real precursor sets and, at matched temperature, performs comparably to or slightly better than alternative Y-sources (e.g. 900°C: 66.2% n=16 vs 62.1% n=31) — a real, working, published-robotic-synthesis compound. Materials Project is a DFT-computed database, not an exhaustive chemistry registry; a third of this dataset's precursor space is invisibly excluded from `precursors_exist`-gated scoring for a database-completeness reason unrelated to real performance. Source: `docs/phases/PHASE15_ARROWS_RESULTS.md`.

30. **Phase 16 E1: a far richer reward still only reweights (2026-10-14).** GDPO from RS-SFT with ranker v2 as reward, β=0, 300 steps. ASTRAL rule-picked hits 10 → 14/35 (clean 22: 9 → 11, p = 0.5), the same 14 Phase 12 reached with the checker. Conventional hits 17 → 15; alkali carbonate share 45.9 → 18.3%. New recipes 8.3% (ASTRAL) / 10.0% (held-out), below RS-SFT's own resampling floor (10.5% / 11.7%). ARROWS³ gate for E1: not tested. Source: `docs/phases/PHASE16_RESULTS.md`, `results/phase16/e1_support_growth.json`.

31. **Phase 16 E3 vs E3c: self-distillation adds recipes; the rarity filter adds nothing (2026-10-15).** Both fine-tune Base on 527 of its own checker-valid samples (E3: also rare; E3c: rarity ignored). Pre-registered prediction 2 **failed**: on held-out targets E3 − E3c novelty = −0.8 points (95% CI [−3.2, +1.6]), support growth −0.9 (CI [−7.9, +5.5]), gate pass 56.9% vs 57.9%. Both clear Base's floor on ASTRAL (E3 +11.1 points, CI [6.3, 15.8]; E3c +8.5, CI [3.1, 13.9]). Checker pass rate on their new recipes 93.8% held-out (100% on ASTRAL is a ceiling). Rule-picked hits E3 13/35 (clean 10/22), E3c 11/35 (9/22). E4 and E3 round 2 were not run, per the pre-registered rule. Caveat: "absent from a 200-sample reference" is not "Base cannot write it". Source: `results/phase16/e3_e3c_bootstrap.json`, `e3_e3c_final_battery.json`.

32. **Ranker v2 reward capacity is 46.3%, about three times the checker's (2026-10-15).** Offline, on RS-SFT's existing 32-sample draws (held-out 45.4%, ASTRAL 46.0%). Four channels carry it near their ceilings (`driving_force_margin` 0.778, `precursor_decomposition_match` 0.750, `temperature_economy` 0.744, `volatility_risk` 0.666); `precursor_instability` is nearly dead. Not strictly like for like: the checker's 14.0%/16.4% came from Corpus SFT's samples. Offline channel ranks disagree with E1's training log for `volatility_risk` and `n_precursors` (unexplained). **Consequence: capacity was not what limited new recipes.** Source: `results/ranker_capacity.json`, `results/ranker_capacity_summary.md`.

33. **New-recipe rate does not rise with more practice (2026-10-15).** At checkpoints 100/200/300 of E1 and Phase 12, support growth stays at or below RS-SFT's floor; every interval overlaps the floor's. Phase 12 falls on held-out targets (9.6 → 8.0 → 5.6%). Most behaviour change is already present at step 100 (carbonate 48.2 → 25.3%, hits 10 → 13). Answers "300 steps isn't enough" within the measured range; runs of thousands of steps (ProRL scale) remain untested. Source: `results/support_growth_by_checkpoint.json`.

34. **Phase 17's reward-design audit closes with two real, narrow survivors
    and one withdrawn headline (2026-10-28).** Phase 17 ran the pre-registered
    reward audit (symmetry, Price equation, information bound, best-of-n,
    Hodge decomposition, reachability) and a mechanistic regression of each
    training step's log-probability shift against the model's own pre-step
    log-probability ("signature regression", the shape of fine-tuning vs
    practice). An early read of three results together — B1's confidently
    negative practice-step coefficient (c_s<0 for S5/S6/S7), R-h's reachability
    back-test (3 of Phase 12's 4 gained ASTRAL targets sat far below an
    unreachability threshold under RS-SFT's estimated probability), and B3's
    leash-ceiling overshoot (6-7x) — would have read as "on-policy practice
    reaches recipes a pure tilt cannot." **That headline is withdrawn before
    publication.** A tail-calibration check found the shared K=8-trace
    marginal probability estimator underlying all three results is biased low
    by up to ~1.7 million x in its lowest probability decade (pooled
    observed/expected ratio 7,425x for pi~<1e-4) — exactly the range the
    headline depended on. An errors-in-variables split-trace control (fitting
    the same regression from two independent trace halves, so the regressor
    and outcome no longer share a common noise source) confirmed this directly
    for B1: the corrected c_split is statistically indistinguishable from 0
    for S5 and S7 (the "confidently negative for all three practice steps"
    reading does not survive decorrelation), leaving only a small, real
    residual at S6 (c_split=-0.039, 95% CI [-0.075,-0.002]) — real, but far
    narrower than the original claim, and failing the full pre-registered
    joint criterion (b_split's CI excludes 0 only at S6, [0.72,8.02]; its own
    c_split CI is then entirely <0, failing that criterion's other half). A
    literal, non-estimator recount of R-h (counting each reward's top-decile
    recipes' raw occurrences in the init model's own on-disk samples, no
    probability estimate at all) found the same split: R1 (init corpus_sft)
    still shows a genuine majority-unreachable top decile by a raw count
    (78.7%, clearing the pre-registered >50% bar); R2 and R4 (init rs_sft) do
    **not** survive the correction (43.6% and 30.6%, both now below the bar).
    B3's overshoot was not given its own correction and is carried as "likely
    explained by the same tail bias, not independently confirmed." **The main
    surviving Phase 17 result, replacing the three-line headline: the
    corrected split-trace regression shows fine-tuning and practice have
    genuinely different signatures.** Fine-tuning's c_split is negative with
    every CI excluding 0 — corpus SFT -0.363, RS-SFT -0.224, E3 -0.229, E3c
    -0.243 (P-B1a met). Practice's c_split sits near 0 with the CI including
    0 for two of three arms — GDPO-300 +0.045 (CI [-0.001,+0.092]), E1 +0.005
    (CI [-0.036,+0.049]) — and the third, Phase 12, reads -0.039 (CI
    [-0.075,-0.002], excludes 0) alongside a positive b_split (CI
    [0.72,8.02]); because c_split's CI never clears 0 upward at any practice
    step, P-B1b's full joint criterion (b_split positive AND c_split not
    entirely below 0) is still not met anywhere. R1's genuine unreachable
    majority by a raw count and the Phase 12 c_split residual above are kept
    as narrower, standalone results, not folded into the headline. The reward
    audit's other pre-registered checks returned real, standalone results of
    their own, independent of this correction: the Price-equation sign-check
    passed (6/7 matched at the >=75% bar); Hodge decomposition found the
    learned comparator has zero empirical antisymmetry violations and only
    5.2% curl on ASTRAL (4.2% held-out, 5.0% pooled over all 74 targets),
    fully attributable to channel-set-heterogeneous
    triangles (confirming the pre-registered mechanism exactly); the
    information-bound check found real (not permutation-null) mutual
    information between every one of the three rewards and the real ARROWS3
    yield outcome even conditioned on carbonate status — a predicted null that
    failed, though a follow-up found no reward is significantly anti-signal in
    any carbonate stratum. On the 1,112 YBCO pairs with equal carbonate status
    (the tie stratum, where a carbonate-free heuristic has no signal left to
    give), raw agreement with measured yield is 0.584 (95% CI [0.517,0.648])
    for the 5-channel checker — the only one of four rewards whose CI clears
    chance — versus 0.532 for the 10-channel checker, 0.523 for ranker v2, and
    0.462 for the comparator (n=938, fewer pairs gradeable); the two
    richest-signal rewards by capacity (ranker 46.3%, comparator) sit at
    chance on this stratum. Mutual information above zero cannot distinguish a
    reward that is right from one that is confidently wrong; this
    tie-stratum agreement number can, and it says only the checker beats a
    coin flip once carbonate status stops doing the work. Gate G1 (median Spearman between the marginal
    estimator's log-probability and held-out sampled frequency) passed for
    all 12 models checked (range 0.59-0.68, bar >=0.5) — this gate certifies
    rank-correlation in the estimator's bulk, which is a different claim from
    tail calibration, so G1 passing and the tail being badly biased are not in
    tension. Source: `docs/phases/PHASE17_RESULTS.md`, `results/ledger/CLAIMS_LEDGER.md`
    Layer 11.

35. **Phases 18–19: the mechanism predictions mostly failed (2026-11-15 / 2026-11-16).** Phase 18: P-18A-1, P-18A-2 (S6), P-18B-1 (AUC 0.484), P-18C-1, P-18H-1 failed; P-18E-1 held. Phase 19: RL steps are written later in the network than SFT steps (P-19E-1 holds, all four orderings), but not in the last quarter (P-19E-2 fails: L50 26 and 16, bar 27); P-19D-1/2/3 and P-19F-1 fail. Phase 18 measured the old truncated SFT models (finding 36). Source: `docs/phases/PHASE18_RESULTS.md`, `docs/phases/PHASE19_RESULTS.md`.

36. **Phase 20: with the 1,024-token SFT bug fixed, SFT on the model's own samples adds no new recipes (2026-11-24).** P-20-1 FAILS: new-support mass minus Base's floor, E3 −0.0036 [−0.0106, +0.0040], E3c +0.0030 [−0.0052, +0.0118] (62 targets); the truncated Phase 18 runs had shown +0.0111 and +0.0204. P-20-2 holds: RL from `sft-rssft-full` stays under its floor at every checkpoint (held-out @300 14.7% [7.6, 20.5] vs floor 16.1% [9.8, 22.1]). P-20-3 fails for both SFT steps (positive points, CIs touch 0). Every finding that describes SFT before Phase 20 describes truncated models; see `docs/phases/PHASE20_FINDINGS_AUDIT.md`. Source: `docs/phases/PHASE20_RESULTS.md`.

37. **Phase 22: search adds recipes, a novelty bonus does not, and a learned verifier could not be tested (2026-11-28).** 22A (Base as the mutation step, 8 generations): +7.2 points of new recipes over an equal-budget floor, 95% CI [+4.5, +10.2], n = 40 held-out targets (P-22A-1 holds); ASTRAL hits 9/35 vs Base 7/35, p = 0.69 (P-22A-2 holds: no detectable change). 22D: 17/35 ASTRAL sets appear in 1,024 Base samples (bar 18; fails). 22C-1 (RL with a count-based novelty bonus): 10.1% new recipes @300 vs floor 16.1% (P-22C-1 holds: no escape); hits 11/35 vs 6/35, p = 0.125. 22B: UNTESTABLE (ASTRAL tie stratum has 0 pairs); 22C-2 skipped. Source: `docs/phases/PHASE22_RESULTS.md`.

38. **Phase 23A: the limit is association, not vocabulary (2026-12-05).** RL changes firing conditions only; new atoms stay at Base's rate. Search's new recipes are 63% new combinations and 37% new atoms (P-23A-1 fails; bar was ≥ 80% / ≤ 10%). P-23A-2 and P-23A-3 fail (P-23A-3 in the opposite direction); P-23A-4 holds. 17 of ASTRAL's 18 Base-unseen sets need one atom Base never proposed for that target (LiPO3 ×7, KPO3 ×7, Li2TiO3 ×2, KNbO3 ×1); for 15 of those 17, Base proposes the atom for other targets. Source: `docs/phases/PHASE23_RESULTS.md`.

39. **Phase 23B: an element-filtered database atom lets the model write lab-proven sets it never wrote (2026-12-05).** DB-swap search recovers 8/18 Base-unseen ASTRAL sets vs ordinary mutation 1/18 (P-23B-1 holds; P-23B-2 holds, p = 3.0e-8); the same swap without the element filter recovers 0 (McNemar p = 0.0078). Validity is the price: 0.957 (mutation), 0.331 (filtered swap), 0.019 (unfiltered). [E] Supply is at the pool's base rate (30 vs 29 expected); given the atom, the exact set is completed 12/30 times. Recovery means the exact precursor set; nothing was re-fired. Source: `docs/phases/PHASE23_RESULTS.md`.

40. **Phase 24: on new lab data (Precursor Genome), no judge and no physics rule beats a coin flip at matched temperature (2026-12-07).** Walters et al. 2026, CC BY 4.0, 1,035 pairwise reactions, each at one Tammann-rule temperature. Gate G24 failed (86 decisive matched-temperature comparisons, bar 150); verdicts on the 86, rules fixed in the prereg before scoring. P-24-1 and P-24-3 hold but are uninformative (CI upper bounds up to +0.14 and +0.16). P-24-2 FAILS: DFT reaction-energy rule 0.529 [0.430, 0.627]. P-24-4 FAILS: checker in the carbonate-tied stratum 0.513 [0.413, 0.611], n = 77, so finding 34's tie-stratum positive does not replicate. [E] Across temperatures the judges reach 0.62–0.64 but "pick the hotter recipe" scores 0.771, and the judges pick the hotter recipe 75–79% of the time: their apparent skill is a temperature preference. Stage 2 exported `results/phase24/transitions.jsonl` (1,035 records, 655 clean) for the next project. Source: `docs/phases/PHASE24_RESULTS.md`.

41. **MIRA is frozen (2026-12-07).** No further phases. X_redo, X_tie10 and X_B were cancelled in the argument object (all re-test confounded ASTRAL data). The paper is written from the frozen object (`argument/`) and `claude/PAPER_PLAN.md`.

## Journey (why things are the way they are)

1. Six checkpoints once "scored identically" — root cause: silent parse-failure fallback; then the sentinel-payout bug. Validator now has None-propagation end to end + 43 tests.
2. SFT v3 (real corpus) → p̂ probes: saturated at bar 0.65, headroom at 0.9 → RL's job is top-decimal precision.
3. Run 1 (GDPO β=0.04) + run 2 (β-ablation): produced the capacity/diversity diagnostics above, and taught us every per-check trend curve was target-sampling noise (0/612 targets repeated).
4. Run-3 prep (5-channel uniform reward, closed-book data filtered to mid-band p̂ + gradeability-stable, fixed 30-target probe eval, `epsilon_high=5.0`, EvalModeGuard for a TRL eval bug) — all implemented and smoke-verified.
5. **Run 3 was launched, then killed** after a strategy review: pass@k n=200 came first and returned null (finding 4), so run 3's capacity verdict answers a question nobody needs answered *yet*. `run_gdpo_run3.sh` remains ready.
6. **Hardening probe run, prediction failed** (finding 9). The hypothesis was that dead channels were caused by score-irrelevant policy variation; making variation score-relevant should raise capacity. It didn't, and constraining *reduced* diversity. This falsified the diversity-first diagnosis and produced the Central Diagnosis above: the bottleneck is that the verifier cannot distinguish good from great, not that the policy fails to vary.
7. **Now**: two live directions — (a) mechanistic interpretability on the *stratum redistribution* signal (finding 10), which unlike the reward channels has large measured variance to explain; (b) a reward redesign that converts validity-checking into quality-optimization (below). Direction (a) is ~30× cheaper than a training run and is the current priority.
8. **Phase 12 (GDPO from RS-SFT) launched, hit a KL-estimator blowup, fixed by dropping β, and settled AMPLIFIED** (findings 20–22) — the project's first positive RL result: 14/35 ASTRAL predicted-set hits vs RS-SFT's own 10/35, checked against and cleared of an "accidental ablation" alternative explanation via the ammonium-precursor bug.
9. **Phase 13 (learned pairwise comparator) ran two iterations and stopped on its own pre-registered gate** (finding 23): ASTRAL's 35 pairs are structurally incapable of evaluating a precursor-count-sensitive comparator (traditional is always 3 precursors, predicted always 2, baked into ASTRAL's own selection principle) — a hard data-availability ceiling, not underpowered noise. Phase 14 does not launch. ARROWS³ named as the concrete path forward.
10. **Phase 15 picked up exactly that path, and is now closed** (findings 24–29): validated the bare-oxide/carbonate and ammonium-phosphate shifts against real literature (Lee et al. 2025) and real robot-lab data (ARROWS³), pre-registered and ran the ARROWS³ verifier gate Phase 13 called for, and ran a policy-level teacher-forcing dose-response study. Six of seven planned tasks completed — Task 6 (Precursor Genome check) was cancelled before any data was downloaded, noted as future work only. **No further Phase 15 experiments are planned.** Full result-by-result breakdown, every result tagged [C]/[E] with n/effect size/CI and a "does not support" line: `docs/phases/PHASE15_SUMMARY.md`.
11. **Phase 16 is closed** (findings 30-33): E1 (ranker reward) sharpened like the checker; E3/E3c self-distillation added recipes, with no benefit from the rarity filter; E2 dropped, E4 not run, both by pre-registered rule. Every number the paper quotes is reproduced by `scripts/build_claims_ledger.py` → `results/ledger/CLAIMS_LEDGER.md`.
12. **Phase 17 is closed** (finding 34; `docs/phases/PHASE17_PREREG.md`, `docs/phases/PHASE17_RESULTS.md`). No training ran. It measured the shape (information geometry, unbalanced OT — OT infeasible as specified), the cause (empirical-kernel learning dynamics, PSR/NSR split) and the location (activation patching, steering dimension, weight dose) of support change, plus a Hodge decomposition of the pairwise comparator and Block R: a back-tested reward audit (symmetry axioms, Fisher's fundamental theorem, Price equation, zero curl, aggregation, information bound, best-of-n Goodhart curves, reachability) whose report card is the paper's reward-design figure. **Rule going forward: any new reward runs through `research/phase17_reward_audit.py` before it trains anything.**
13. **Phases 18–24 are closed and MIRA is frozen** (findings 35–41). The arc: fixing the SFT truncation bug removed SFT's apparent new recipes; search adds recipes but not lab hits; the missing lab-proven sets are blocked by one atom the model knows but never brings (association, not vocabulary); an element-filtered database atom recovers 8/18; on new lab data no judge beats chance at matched temperature. **No further phases.** Paper plan: `claude/PAPER_PLAN.md` (Project doc); the argument object in `argument/` is the record.

## PHASE 17 (CLOSED, 2026-10-28)

**STATUS: CLOSED.** Blocks 0, A, B, C, G (G1) and R ran. **Blocks D, E and F
were not run** — nothing in Phase 17's later work depended on them, and no
later result needed them to interpret what did run. **Block C (unbalanced OT)
is infeasible as specified**: only 1.6% of target-steps (6/385) converge at
the pre-registered regularization, because before/after raw mass differs by
10+ orders of magnitude within a single target — a genuine data property, not
a solver bug; the pre-registration's own fallback condition (rerun with a
tail-calibrated renormalization, only if the tail-calibration check shows the
tails ARE calibrated) was correctly never triggered, since they are not
(7,425x pooled bias, see finding 34). Headline result and full narrative:
finding 34 and `docs/phases/PHASE17_RESULTS.md`.

The section below (block order, gate rule, reuse-before-writing list) is kept
as the original planning record — the work it describes already happened
(see above); do not treat its forward-looking language as an open task.

- Block order: 0 → A (gate G1) → B, C → D → E → F; G and R (the reward audit, CPU only, existing samples) can run any time. Report after each block as a dated entry in `docs/phases/PHASE17_RESULTS.md`.
- **Gate G1 is real**: if teacher-forced log-probabilities do not track sampled frequencies (median Spearman ≥ 0.5 per model), stop before B–F.
- Reuse before writing: `research/distributional/dose_response_teacher_forcing.py` (teacher forcing), `research/support_growth_by_checkpoint.py::precset_of` (recipe canonicaliser), `research/distributional/alkali_source_share.py::classify_alkali_source`, `research/distributional/arrows_gate_scoring.py` (ARROWS³ loading), `research/lora_spectral_analysis.py` (H1), `research/interp_probes.py` and `research/activation_geometry.py` (activation hooks).
- New code goes in `research/phase17_*.py`; outputs in `results/phase17/` (new files only); every JSON carries `prereg_commit`.
- No training runs. H3 (a small SFT ablation) only with Gowtham's explicit OK.

## Active work / next steps (HISTORICAL — superseded by Phase 16/17; kept as the planning record)

**Why interp before more RL — now confirmed empirically.** Every reward-side
axis is blocked by the same bottleneck (you cannot find representation structure
aligned to a channel with no variance — that is finding 5's null). Finding 10
was the one axis with a large differential effect to explain, and probing it
worked: findings 12–14 are all positive, cost ~2 h of GPU, versus ~5 days for a
GDPO run. **The pattern to keep: probe contrasts that are behaviourally
measured and large, not reward channels that are constant.** Items 1–3 below
harden the three results; items 4+ are the capability-side track, unblocked but
lower priority now.

## PHASE 12 — GDPO FROM RS-SFT

**STATUS: COMPLETE — settled AMPLIFIED at checkpoint 300, see finding 22.**
This section is kept as the original planning record (the run described
below already happened); do not treat its forward-looking language as an
open task.

Full plan: `misc/some_claude_files/PHASE12_INSTRUCTIONS.md`.

Findings 17–18 set this up. Every prior GDPO run started from a policy that had already
lost the good routes; RS-SFT-from-base has them in support (10/35), and the validator
already scores them **+0.049 above conventional**. The reward points the right way — the
open question is whether on-policy sampling can now reach them.

1. **THE RUN: GDPO initialised from `runs/rs-sft-from-base/final`**, existing
   **validator** (not the ranker — it has not passed a gate), everything else identical
   to Arm A: β=0.001, lr=1e-5, G=8, batch 1 × accum 16, `epsilon_high=5.0`, closed-book,
   `data/rl_run3`, `EvalModeGuard`, checkpoints every 100, fixed 30-target probe every
   50 steps, per-check std logged individually. **One variable: the initialisation.**
   Evaluate at checkpoint 300 for the matched Arm A comparison.

   **Pre-registered (ASTRAL predicted hits, N/35 at n=32, ckpt-300):**
   **>12/35** → RL amplified what was in support; the project's first positive result.
   **10–12/35** → preserved but not amplified. **<10/35** → RL degrades even a good
   starting point; the on-policy collapse is intrinsic, not inherited. All three are
   findings.

   Secondary: conventional hits (RS-SFT baseline 17/35 — does RL pull back toward
   convention?), max-T overshoot (baseline +171 — **does the temperature hack
   reassert?** full-SFT→GDPO went +200→+254), validator gap, reward capacity, routes per
   group, pass@k n=200.

2. **Smoke gate, 20 steps, hard asserts** — including **assert the init is RS-SFT, not
   full SFT**, with the resolved checkpoint path logged.

3. **CPU work while the GPU is busy:** the two open probe bugs; re-report the ranker gate
   restricted to gradeable channels (finding 19); record RS-SFT provenance (bar 0.9,
   73.75% survival, 295/400) — it is now a headline method and must be reproducible from
   the paper alone.

**HEADLINE METRIC CHANGED.** pass@1 against our own validator is inside the closed loop
(H1: chance agreement with experiment). Primary is now **"proposes the
experimentally-superior route, N/35" at n=32**. Bar to beat: **base 10/35**. SFT 1, GDPO 3.

4. **Article drafting (IN PROGRESS)** — draft at
   `misc/some_claude_files/PAPER_DRAFT.md`. Needs no new results; the low-T
   probe outcome slots into the "what would have to change" section either way.
5. **Reward redesign detail — the low-temperature objective (the one capability-side
   idea that plausibly moves capacity).** Convert the confirmed hack into the
   objective: reward = ΔG favorable *at the reported T* **minus** a term in T.
   Reporting a high T no longer helps because T is penalized directly. This
   works where inventory constraints failed because different precursor families
   have genuinely different minimum feasible temperatures (carbonates decompose
   lower than oxides, nitrates lower than carbonates) — so the Li₂CO₃↔LiOH swap
   the model already makes, which currently leaves `charge_neutrality` invariant,
   becomes **score-relevant**. The objective is continuous and unsaturable.
   Probe it with `probe_hardening.py` as a new condition; primary metric capacity.
5. **Multi-objective Pareto (extension of 4).** Minimize T *and* step count *and*
   precursor cost. No single right answer → genuine within-group variance by
   construction → the GDPO-vs-GRPO comparison finally means something, since
   scalar aggregation genuinely destroys Pareto structure.
6. **RS-SFT control arm** (scripted, unlaunched): `data_curation/build_rs_sft_dataset.py`
   — isolates "RL objective" from "verifier-filtered data". The standard RLVR
   control; reviewers will ask for it. Note: plain 24k-step SFT continuation
   (~200 epochs) is an overfit strawman — use RS-SFT instead.
7. **Validator temperature fix** (run-4 prep; the hardening probe is done so
   comparability no longer blocks it): decouple ΔG evaluation T from the model's
   reported T; replace `temperature_plausible` with a target-conditioned check.
   Subsumed by item 4 if that is adopted. User owns validator edits.
8. **Run 4** = winning condition + run-3 reward/config stack (`run_gdpo_run3.sh`
   pattern, new data). Only after 4/5 shows capacity >40%.
9. **Article drafting (user + Claude chat)**: the instrument-paper arc needs no
   new results — capacity 14%, the diversity mechanism, the temperature hack
   confirmed by intervention, the pass@k sharpening null, and the failed
   pre-registered hardening prediction. Finding 10 is the second paper.

**Structural limitation to state in the writeup:** Kononova contains ~32k routes
that *worked* and no information about what doesn't. A verifier built only from
successes can check validity but cannot rank quality. The precedent for fixing
this is Raccuglia et al. (Nature 2016), who mined *failed* hydrothermal
syntheses and found the failures carried more information than the successes.
That is a data-acquisition project, not a modeling one.

**Do NOT do:** SAE / dictionary-learning feature extraction on 8B residuals.
It is a project in itself, feature interpretation needs chemistry expertise the
user does not claim, and an SAE assumes the ontology it is testing (it can only
report directions; if the structure is curved it returns a fan of directions and
calls it feature splitting). Linear probes on a *measured behavioral contrast*
test a specific hypothesis instead of fishing. The same applies to crosscoders
and transcoder circuit tracing (no Qwen3-8B transcoders exist on Neuronpedia as of
2026-10). **Allowed and preferred:** dictionary-free causal methods on a stated
hypothesis: activation patching, steering-dimension tests, weight dose-response,
empirical-kernel (eNTK) learning dynamics. That is Phase 17.

**Also do NOT do:** new RL or SFT training runs (Phase 16 closed the training
track), unless Gowtham explicitly asks.

## Operational playbook (each rule was learned the hard way)

- Run everything: `uv run python ...`; scripts outside repo root need `PYTHONPATH=.`; GPU work: `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Secrets: `.env` (`set -a; source .env; set +a`) — never print it.
- **Long jobs ALWAYS in tmux** with tee + auto-restart (`run_gdpo.sh`, `run_gdpo_run3.sh`, `run_passk.sh` patterns; ntfy topic `mira-g5x7k2-status`). Agent-launched raw background processes die when the user logs off — the user has called this out repeatedly.
- **GPU memory rule** (32 GB card): full-vocab logits = batch × seq × 152k × bytes dominate. Per-device batch 1 at ~8–10k tokens; tune accum, never effective batch (16) or G (8). Generation ≈65% of RL step time.
- **git**: never commit/push/reset/rebase without the user explicitly asking. **Gowtham commits his own work.** Deliver files and tell him the paths; if he does ask you to commit, use his git identity and add **no** `Co-Authored-By` or `Claude-Session` trailer. Stale 0-byte `.git/index.lock` reappears (editor plugin) — `rm` it if no git process runs. Committer identity is auto-guessed (fine).
- **Validator**: user is rewriting it on the side — check before big changes; small fixes + tests OK; bump `VALIDATOR_VERSION` on scoring-behavior changes.
- **Pin `PYTHONHASHSEED=0` for any checker-scored rerun.** `validator.validate()`'s scoring pipeline is hash-seed-dependent somewhere in its thermodynamic/competing-phase scoring (exact line not pinned down; not `mp_formula_set`'s membership test, which doesn't depend on iteration order). Confirmed this directly: the 5-channel checker's capacity on the same RS-SFT samples read 26.75% (`r2_checker_capacity_rssft.json`, default/seed-0 hash) vs 26.69% (`r1_r3_checker_capacity_2x2.json`, a different unpinned seed) off byte-identical input and literally shared code. Neither value is "more correct" — pin the seed before comparing two runs at reportable precision. Source: `results/ledger/CLAIMS_LEDGER.md` Layer 11 (`L11.capacity_2x2`).
- **Known traps**: `load_validator(formula_set, pd_index_path, project_root)` signature (old `pd_cache_path` kwarg dead); pd_index paths are repo-root-relative (pass `project_root=Path(".")`); `data/sft/` doesn't exist (`data/sft_old/`); `--model` is the BASE model — always pass `Qwen/Qwen3-8B`, never a checkpoint path (`--checkpoint` carries adapters); data/generation files are GBs — sample with `head -c`, never read fully.
- **TRL 1.8.0 + continuous batching + eval bug**: generation calls `unwrapped_model.train()` unconditionally (grpo_trainer.py:1685), misrouting later eval batches into the train branch. `EvalModeGuard` (core/observability.py) works around it — do not remove on TRL 1.8.0; re-test on any TRL upgrade.
- **Statistics rules** (learned from two misread runs):
  - Per-step W&B curves are **target-sampling noise**. With 2 groups/step and 0/612 targets repeated, no per-check trend is identifiable. Trends require a **fixed probe set re-evaluated every N steps**.
  - Model-vs-model claims must be **paired** with McNemar on discordant targets + bootstrap CI. Marginal means hide everything: SFT 0.870 vs GDPO 0.880 is 188 ties and 12 discordant targets.
  - pass@k at k = n_samples is **not an estimate** — it degenerates to "did any sample succeed." Usable k ≤ n/2.
  - `frac_reward_zero_std` is an aggregate and read 0 through both runs while 8 channels were dead. Log **per-check** within-group std.
  - Before claiming a capability change, check whether the **gap shrinks with k** (sharpening) or holds (expansion).
- User preferences: explicit permission before edits in new areas; verify by execution, no fabrication; be candid about null/bad results; minimal diffs; dense replies.
- **New results files only.** Never write over an existing tracked results file. On 2026-10-15 a script overwrote `results/astral_gen_n32_rs_sft.json` (finding 18's evidence) in the working tree; it was restored from git. Check `git ls-files` before choosing an output name.
- **Teacher forcing with an empty `<think>`** measures the answer distribution with reasoning skipped, not real generation (finding 28's caveat). When a claim is about what the model actually samples, use the marginal estimator over the model's own reasoning traces (Phase 17, Definitions).
- **Never delete files.** The user has previously lost analysis outputs and scripts. Every cleanup move is `git mv`; suspected dead code moves to `research/`, it does not get removed.
- **Repo layout (post-cleanup, 2026-09-08)**: root holds only the shared library surface — `train.py`, `validator.py`, `evaluate_batched.py`, `stratified_difficulty_eval.py`, `gibbs_corrector.py`, `probe_hardening.py`, `reward_geometry.py` (each imported by 5-25 files; moving them breaks call sites). `research/` (was `run_debug_and_analysis/`) holds all diagnostics and probes. `scripts/` holds tmux launchers. `results/` tracks the analysis JSONs that are evidence for every headline number — **untracked artifacts are `generations.jsonl`, `runs/`, triage blobs, chat dumps.** `docs/` holds the tracked narrative (timeline, phase results, decision record); `misc/` stays gitignored wholesale as the working scratch directory.
- SonarCloud was considered and **skipped** — it measures production-software metrics that do not apply to a research repo. The 43-assertion `tests/test_validator.py` is the quality signal to surface instead.

## Getting up to speed (token-efficient read order)

0. `argument/out/atlas.html` and `argument/out/diagnostics.json` — the current state of every claim, loop and planned step (newer than the findings list below; Phases 18–22 are there, not here).
1. This file — especially the **Central Diagnosis**, findings 16-18 and 30-34.
   Then `docs/phases/PHASE16_PREREG.md` + `PHASE16_RESULTS.md`, `docs/phases/PHASE17_PREREG.md` + `PHASE17_RESULTS.md` (latest closed phase), and `results/ledger/CLAIMS_LEDGER.md` (every quoted number with its source and status).
2. `misc/some_claude_files/KIMI_NEW_CHAT_PRIMER.md` — the deep primer (58 lines): validator contract, probe inventory, run-3 spec detail, doc map.
3. On demand only: `gdpo_v4_next_steps_claude_recommendation.md` (capacity diagnostics D1–D5), `CLAUDE_CLOSED_BOOK_ANALYSIS.md` (closed-book + gradeability flap), `CLAUDE_RESPONSE_TO_RUN3_JUSTIFICATION.md` + `KIMI_ITEMS_2_3_5_PLAN.md` (the resequencing logic), `ANALYSIS_CHAIN_RESULTS.md` (temp sweep/attention/pass@k-15).
4. Data/results files (`runs/*/generations.jsonl`, `misc/*.json`) are large — inspect with `head -c`, `jq`-style one-liners, or the existing analyzers (`reward_geometry.py`, `analyze_passk.py`, `run_debug_and_analysis/`).
5. Before proposing anything, grep the repo for prior art — most good ideas have a script already (`probe_*.py`, `reward_geometry.py`, `run_debug_and_analysis/*`).