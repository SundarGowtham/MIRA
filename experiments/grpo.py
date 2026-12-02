from __future__ import annotations
import os
from pathlib import Path
from trl import GRPOConfig, GRPOTrainer

from experiments.base import Experiment
from core.data import build_grpo_dataset, get_target, load_jsonl
from core.model import load_with_adapter
from core.reward import load_validator, make_check_reward_fns
from core.observability import EvalModeGuard, GradientStatsCallback
from validator import VALIDATOR_VERSION


def resolve_generation_backend(use_vllm: str) -> str:
    """Phase 16 §2.2. use_vllm is one of {"off","auto","on"} (train.py's
    --use-vllm, default "off" = Phase 12 behaviour exactly). Returns
    "hf" or "vllm". "auto" falls back to "hf" with one loud log line if
    vllm isn't importable or the GPU is pre-Ampere (bf16 needs compute
    capability >= 8.0). "on" raises instead of falling back -- callers
    asking explicitly for vLLM do not want a silent downgrade."""
    if use_vllm == "off":
        return "hf"
    try:
        import vllm  # noqa: F401
        vllm_available = True
    except ImportError:
        vllm_available = False
    import torch
    gpu_ok = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
    if vllm_available and gpu_ok:
        return "vllm"
    if use_vllm == "on":
        raise RuntimeError(
            f"--use-vllm on requested but vLLM is unavailable "
            f"(vllm_available={vllm_available}) or the GPU is pre-Ampere "
            f"(gpu_ok={gpu_ok}). Refusing to fall back silently.")
    print(f"[generation_backend] --use-vllm auto: vllm_available={vllm_available} "
          f"gpu_ok={gpu_ok} -- FALLING BACK TO HF GENERATE.", flush=True)
    return "hf"


class GRPOExperiment(Experiment):
    name = "grpo"

    @property
    def data_prefix(self) -> str:
        prefix = getattr(self.args, "data_prefix", None)
        return prefix if prefix else "sft"

    def hyperparams(self) -> dict:
        if self.cfg.smoke:
            # accum=2 (steps_per_generation>1) + num_generations_eval=1
            # reproduces the real run's eval/train shape mismatch that the
            # EvalModeGuard guards against (TRL's post-generation .train()
            # bug) — without the guard this config crashes at eval batch 2.
            return dict(epochs=1, batch_size=2, lr=1e-5, accum=2,
                        num_generations=2, max_prompt_len=512,
                        max_completion_len=256, limit=8, kl_beta=0.04,
                        probe_eval_steps=1)
        # G=8: GDPO's per-check z-normalization divides by group stds
        # estimated from G samples; at G=4 each std has ~40% relative
        # error. accum=16 -> effective batch 16 = two G=8 groups per step,
        # and generation_batch_size stays 16 (generation speed unaffected).
        # batch_size=1: the training forward materializes the full
        # 152k-vocab logits per sequence (~5GB fp32) and the backward
        # needs its gradient too — at batch 2 that chain is ~20GB and
        # OOM'd inside loss.backward() on the 32GB card (2026-07-31).
        # max_completion_len=8192: the trained format is multi-KB
        # think+JSON (the old 512 truncated everything). 6144 still
        # clipped ~20% of generations live on gdpo-v3 (clipped_ratio=0.2)
        # -> ParseFailure -> format-only signal; completions p99 ~6.4k, so
        # 8192 covers the tail. Memory at batch_size=1: ~10.2k-token seq ->
        # fp32 logits ~6.2GB + grad ~6.2GB + 5GB model ~ 24GB peak, fits.
        h = dict(epochs=1, batch_size=1, lr=1e-5, accum=16,
                    num_generations=8, max_prompt_len=1024,
                    max_completion_len=8192, limit=2000, kl_beta=0.001,
                    probe_eval_steps=50)
        if getattr(self.args, "lr", None) is not None:
            h["lr"] = self.args.lr
        if getattr(self.args, "kl_beta", None) is not None:
            h["kl_beta"] = self.args.kl_beta
        if getattr(self.args, "probe_eval_steps", None) is not None:
            h["probe_eval_steps"] = self.args.probe_eval_steps
        return h

    def run(self) -> Path:
        h = self.hyperparams()
        reward_aggregation = getattr(
            self.args, "reward_aggregation", "normalize_then_sum")
        scorer = getattr(self.args, "scorer", "validator")
        save_steps = getattr(self.args, "save_steps", None) or 100
        use_vllm_mode = getattr(self.args, "use_vllm", None) or "off"
        generation_backend = resolve_generation_backend(use_vllm_mode)
        wandb_extra = {
            **h, "data_prefix": self.data_prefix,
            "reward_aggregation": reward_aggregation,
            "scorer": scorer,
            "validator_version": VALIDATOR_VERSION,
            "validator_scoring_version": getattr(self.args, "validator_version", None) or 1,
            "save_steps": save_steps,
            "use_vllm_requested": use_vllm_mode,
            "generation_backend": generation_backend,
        }
        if generation_backend == "vllm":
            wandb_extra["vllm_mode"] = getattr(self.args, "vllm_mode", None) or "colocate"
            wandb_extra["vllm_importance_sampling_correction"] = True
            wandb_extra["adapter"] = self.cfg.adapter
        if scorer == "ranker":
            from core.ranker import RANKER_VERSION
            wandb_extra["ranker_version"] = RANKER_VERSION
        self.init_wandb(extra_config=wandb_extra)

        model, tok = load_with_adapter(
            self.cfg.model, self.cfg.adapter, self.cfg.smoke,
            init_from=self.args.init_from,
            lora_r=self.cfg.lora_r,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
        )

        train_path = self.cfg.data_dir / f"{self.data_prefix}_train.jsonl"
        val_path   = self.cfg.data_dir / f"{self.data_prefix}_val.jsonl"
        if not train_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {train_path}. "
                f"Pass --data-prefix sft_v2 to use SFT-v2 data."
            )

        train_ds = build_grpo_dataset(train_path, tok, h["limit"])
        val_ds   = build_grpo_dataset(val_path, tok)

        # Fixed held-out probe set (run-3 spec, fixes the rank-deficient
        # trend design of runs 1-2 where no target ever repeated across
        # steps): <data-dir>/<prefix>_probe.jsonl, ~30 targets, evaluated
        # every probe_eval_steps steps. Eval generations land in the same
        # generations.jsonl dump, so per-check probe curves are also
        # recoverable offline.
        probe_path = self.cfg.data_dir / f"{self.data_prefix}_probe.jsonl"
        eval_ds = (build_grpo_dataset(probe_path, tok)
                   if probe_path.exists() else None)
        print(f"[{self.run_name}] data_prefix={self.data_prefix} "
              f"train={len(train_ds)} val={len(val_ds)} "
              f"probe={len(eval_ds) if eval_ds is not None else 0}")

        # target -> stratum (e.g. "fracxinterpolated"), for parse_fail_rate/<stratum>
        # logging in make_check_reward_fns -- makes non-random parse-failure
        # attrition by stratum visible during training instead of only
        # reconstructable from generations.jsonl afterward (Phase 12 smoke
        # gate, 2026-09-09: 18.2% overall, concentrated on the fractional
        # stratum specifically). Missing/absent `stratum` field -> that
        # target is simply omitted, bank() logs it under "unknown".
        target_strata: dict[str, str] = {}
        for p in (train_path, val_path, probe_path):
            if not p.exists():
                continue
            for rec in load_jsonl(p):
                t = get_target(rec)
                s = rec.get("stratum")
                if t and s:
                    target_strata[t] = s

        scorer = getattr(self.args, "scorer", "validator")
        dump_path = str(self.output_dir / "generations.jsonl")
        if scorer == "ranker":
            # Arm B (RANKER_SPEC.md). Lazy imports: core.ranker's Ranker
            # only needs validator.py's data classes + ThermoChecker, but
            # load_literature lives in probe_hardening.py (a debug/analysis
            # script) -- keep that dependency and its generation-utility
            # imports out of the validator (Arm A) path entirely.
            from core.ranker import Ranker, make_ranker_reward_fns, build_precursor_frequency
            from probe_hardening import load_literature
            from validator import ThermoChecker
            with open("data/cache/mp_formula_set.pkl", "rb") as f:
                import pickle
                formula_set = pickle.load(f)
            thermo = ThermoChecker.from_sharded_cache(
                Path("data/cache/pd_index.json"), Path("."))
            freq = build_precursor_frequency(Path("data/raw/synthesis_clean.json"))
            ranker = Ranker(formula_set, thermo, freq,  # class defaults --
                            # ranker_fixes_instructions.md's calibrated values live there
                            validator_version=getattr(self.args, "validator_version", None) or 1)
            lit = load_literature(Path("misc/kononova_triage_results3.json"),
                                  Path("data/raw/synthesis_clean.json"))
            print(f"[{self.run_name}] ranker scales: {ranker.scales}")
            reward_funcs, reward_names, reward_weights = make_ranker_reward_fns(
                ranker, lit, dump_path=dump_path)
            # Phase 22 22C-1: one added channel, a count-based novelty bonus
            # (core/novelty.py). Off unless --novelty-bonus; nothing else changes.
            self._novelty = None
            if getattr(self.args, "novelty_bonus", False):
                from core.novelty import NoveltyBonus
                init = self.args.init_from or ""
                resume_step = (int(init.rstrip("/").split("checkpoint-")[-1])
                               if "checkpoint-" in init and not getattr(self.args, "fresh_restart", False) else None)
                self._novelty = NoveltyBonus(ranker, lit, Path(self.args.novelty_counts_path), resume_step)
                reward_funcs = list(reward_funcs) + [self._novelty.reward_fn()]
                reward_names = list(reward_names) + ["novelty"]
                reward_weights = list(reward_weights) + [1.0]
        else:
            validator = load_validator(
                formula_set_path=Path("data/cache/mp_formula_set.pkl"),
                pd_index_path=Path("data/cache/pd_index.json"),
                project_root=Path("."),
                validator_version=getattr(self.args, "validator_version", None) or 1,
            )
            reward_funcs, reward_names, reward_weights = make_check_reward_fns(
                validator, dump_path=dump_path, target_strata=target_strata)
        print(f"[{self.run_name}] scorer={scorer} reward funcs: {reward_names} "
              f"(aggregation={reward_aggregation})")

        # Phase 16 §2.2: vLLM-specific GRPOConfig fields, built separately
        # so the "off" path (default, generation_backend=="hf") passes
        # NOTHING extra and is byte-for-byte Phase 12 behaviour (rule 4).
        # TRL's own HF-path continuous batching (use_transformers_continuous_
        # batching) is an HF-generate-specific optimization; disabled when
        # vLLM is doing generation instead, since vLLM has its own
        # continuous batching and this combination is untested.
        vllm_kwargs: dict = {}
        if generation_backend == "vllm":
            vllm_kwargs = dict(
                use_vllm=True,
                vllm_mode=getattr(self.args, "vllm_mode", None) or "colocate",
                vllm_importance_sampling_correction=True,
            )
            vmu = getattr(self.args, "vllm_gpu_memory_utilization", None)
            if vmu is not None:
                vllm_kwargs["vllm_gpu_memory_utilization"] = vmu
            # >= effective prompt length + 8192 (rule, §2.2). The actual
            # effective prompt length is the §2.3 parity check's job to
            # measure precisely; h["max_prompt_len"] is the configured
            # upper bound already in these hyperparams, so this is a safe
            # value, not a guess below the true effective length.
            vllm_kwargs["vllm_max_model_length"] = h["max_prompt_len"] + h["max_completion_len"]
            if vllm_kwargs["vllm_mode"] == "server":
                vllm_kwargs["vllm_server_host"] = getattr(self.args, "vllm_server_host", None) or "0.0.0.0"
                vllm_kwargs["vllm_server_port"] = getattr(self.args, "vllm_server_port", None) or 8000

        grpo_config = GRPOConfig(
            output_dir=str(self.output_dir),
            num_train_epochs=h["epochs"],
            max_steps=getattr(self.args, "max_steps", None) or -1,
            per_device_train_batch_size=h["batch_size"],
            gradient_accumulation_steps=h["accum"],
            learning_rate=h["lr"],
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            max_grad_norm=1.0,
            logging_steps=5 if self.cfg.smoke else 25,
            # save_strategy="epoch",
            save_strategy="steps",
            save_steps=save_steps,
            save_total_limit=getattr(self.args, "save_total_limit", None) or 3,
            # save_total_limit=2,
            bf16=not self.cfg.smoke,
            gradient_checkpointing=not self.cfg.smoke,
            # max_prompt_length=h["max_prompt_len"],
            max_completion_length=h["max_completion_len"],
            num_generations=h["num_generations"],
            generation_batch_size=h["batch_size"] * h["accum"],
            multi_objective_aggregation=reward_aggregation,
            reward_weights=reward_weights,
            log_completions=True,
            # Lockstep generate() lets the slowest (clipped, 6.1k-token)
            # completion gate every batch — dominant cost at ~900s/step.
            # Continuous batching retires finished sequences early.
            # (HF-path only -- see vllm_kwargs above when backend=="vllm".)
            use_transformers_continuous_batching=(generation_backend != "vllm"),
            transformers_continuous_batching_config={
                "use_cuda_graph": False,
                "max_memory_percent": 0.4,
            },
            temperature=0.9,
            top_p=0.95,
            beta=h["kl_beta"],
            # DAPO clip-higher: temperature is not a diversity lever on this
            # policy (distinct sets/group 1.9-2.3 across T=1.0-1.5), so the
            # upside clip is opened wide instead. 5.0 = effectively no upper
            # clip; the DAPO-canonical conservative value is 0.28.
            epsilon_high=5.0,
            eval_strategy="steps" if eval_ds is not None else "no",
            eval_steps=h["probe_eval_steps"],
            # TRL requires global eval batch divisible by the eval generation
            # count, and chunks the eval logps forward at
            # per_device_eval_batch_size sequences — full-vocab logits at
            # 8 seqs x ~6k tokens would be ~29GB fp32 (OOM). G_eval=2 keeps
            # the chunk at ~11GB, probe means averaged over 30 targets are
            # still well-estimated, and eval cost drops to ~5% overhead.
            per_device_eval_batch_size=2,
            num_generations_eval=1 if self.cfg.smoke else 2,
            report_to=["wandb"] if os.environ.get("WANDB_API_KEY") else "none",
            run_name=self.run_name,
            seed=self.cfg.seed,
            optim="adamw_8bit",
            remove_unused_columns=False,
            **vllm_kwargs,
        )

        trainer = GRPOTrainer(
            model=model, args=grpo_config,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            reward_funcs=reward_funcs,
            processing_class=tok,
            callbacks=[GradientStatsCallback(log_every=25 if not self.cfg.smoke else 5)],
        )
        # Must be added post-construction: the guard needs the trainer whose
        # .model may be an accelerate wrapper around the module we built.
        trainer.add_callback(EvalModeGuard(trainer))
        if getattr(self, "_novelty", None) is not None:
            from core.novelty import NoveltySaveCallback
            trainer.add_callback(NoveltySaveCallback(self._novelty))

        # If init_from points to a checkpoint directory, tell the trainer to
        # resume states — UNLESS --fresh-restart: then take only the adapter
        # weights and start a fresh optimizer/scheduler at step 0. Required
        # when ablating lr/beta, because a resumed scheduler restores the
        # OLD run's base_lrs and silently re-imposes the old LR schedule.
        if getattr(self.args, "fresh_restart", False):
            resume_path = None
        else:
            resume_path = self.args.init_from if (self.args.init_from and "checkpoint" in self.args.init_from) else None

        trainer.train(resume_from_checkpoint=resume_path)

        trainer.save_model(str(self.final_dir))
        tok.save_pretrained(str(self.final_dir))
        print(f"[{self.run_name}] saved → {self.final_dir}")
        return self.final_dir