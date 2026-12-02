"""
core/novelty.py -- Phase 22 22C-1's count-based novelty bonus
(docs/phases/PHASE22_PREREG.md, 22C-1). One added GDPO reward channel; the
ranker reward and everything else are unchanged.

  b = 1 / sqrt(1 + N), N = times this recipe (precset_of canonical precursor
      set) appeared for this training target in ALL PREVIOUS steps' rollouts;
  b = 0 if the recipe fails the validity gate (every ranker v2 gate passes
      with validator_version=2, the gate E1 trained under), or does not parse.
  Counts are updated after each step: rollouts scored during step s enter the
  counts only once a rollout from a later step arrives, so within a step every
  group sees the same counts. GDPO z-normalizes the channel within each group
  like the others, so its scale needs no tuning.

Counts are saved to <counts_path> (runs/phase22/novelty_counts.json) and a
per-step copy novelty_counts_step<N>.json at every checkpoint; on resume from
checkpoint-N the step-N copy is loaded.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from transformers import TrainerCallback

GATES = ("balances", "precursors_exist", "charge_neutral", "format_ok", "temperature_physical")


class NoveltyBonus:
    def __init__(self, ranker, lit: dict, counts_path: Path, resume_step: int | None = None):
        self.ranker, self.lit = ranker, lit
        self.counts_path = Path(counts_path)
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.pending: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.pending_step: int | None = None
        self.step_stats: dict[int, dict] = {}
        if resume_step:
            p = self.counts_path.with_name(f"novelty_counts_step{resume_step}.json")
            if p.exists():
                d = json.loads(p.read_text())
                for t, c in d["counts"].items():
                    for k, v in c.items():
                        self.counts[t][k] = v
            else:
                raise FileNotFoundError(f"resuming from step {resume_step} but {p} is missing")
        self._cache: dict[tuple[str, str], str | None] = {}

    def _recipe_if_valid(self, completion: str, target: str) -> str | None:
        key = (completion, target)
        if key in self._cache:
            return self._cache[key]
        from core.reward import parse_completion
        from validator import SynthesisValidator
        out = None
        try:
            route = parse_completion(completion, target)
        except Exception:
            route = None
        if route is not None and route.precursors:
            lit = self.lit.get(target, {})
            try:
                _, bd = self.ranker.score(route, target, lit_T=lit.get("max_T"), lit_n_ops=lit.get("n_ops"))
            except Exception:
                bd = {}
            if all(bd.get(f"gate_{g}") is True for g in GATES):
                ps = sorted({SynthesisValidator._normalize_formula(p.formula) for p in route.precursors})
                out = "|".join(ps) if ps else None
        self._cache[key] = out
        return out

    def _roll(self, step: int | None):
        if step is None:
            return
        if self.pending_step is not None and step > self.pending_step:
            for t, c in self.pending.items():
                for k, v in c.items():
                    self.counts[t][k] += v
            self.pending = defaultdict(lambda: defaultdict(int))
        if self.pending_step is None or step > self.pending_step:
            self.pending_step = step

    def reward_fn(self):
        def novelty(completions, target_formula, trainer_state=None, **kwargs):
            step = getattr(trainer_state, "global_step", None)
            self._roll(step)
            vals, by_target = [], defaultdict(list)
            for c, t in zip(completions, target_formula):
                r = self._recipe_if_valid(c, t)
                if r is None:
                    b = 0.0
                else:
                    b = 1.0 / math.sqrt(1.0 + self.counts[t].get(r, 0))
                    self.pending[t][r] += 1
                vals.append(b)
                by_target[t].append(b)
            if step is not None:
                s = self.step_stats.setdefault(step, {"groups": 0, "groups_nonzero_var": 0})
                for bs in by_target.values():
                    s["groups"] += 1
                    s["groups_nonzero_var"] += int(len(bs) > 1 and max(bs) - min(bs) > 1e-12)
            return vals
        novelty.__name__ = "check_novelty"
        return novelty

    def save(self, step: int):
        doc = {"step": step, "counts": {t: dict(c) for t, c in self.counts.items()},
               "pending_step": self.pending_step,
               "pending": {t: dict(c) for t, c in self.pending.items()},
               "step_stats": self.step_stats,
               "definition": "counts = completed steps only; pending = the step in progress"}
        self.counts_path.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(doc)
        self.counts_path.write_text(txt)
        self.counts_path.with_name(f"novelty_counts_step{step}.json").write_text(txt)


class NoveltySaveCallback(TrainerCallback):
    def __init__(self, bonus: NoveltyBonus):
        self.bonus = bonus

    def on_save(self, args, state, control, **kwargs):
        # at a checkpoint the step's rollouts are complete: fold them in before saving
        self.bonus._roll(state.global_step + 1)
        self.bonus.save(state.global_step)
        return control
