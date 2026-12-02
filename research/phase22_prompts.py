#!/usr/bin/env python
"""
research/phase22_prompts.py -- the fixed prompts of Phase 22
(docs/phases/PHASE22_PREREG.md, 22A "Mutation prompt (fixed)").

Saved before any 22A generation. Do not edit after generation starts.

TASK_PROMPT(target): the normal closed-book task prompt, identical to every
Phase 16-20 sampling job (stratified_difficulty_eval.SYSTEM_MSG + target line).

MUTATION_PROMPT(target, parent_a, parent_b): the task prompt, then the two
parent recipes as JSON, each with its validity result and ranker score, then
the fixed instruction quoted verbatim from the spec.
"""
from __future__ import annotations

import json

MUTATION_INSTRUCTION = ("Propose one new synthesis recipe for this target. You may swap a precursor, "
                        "combine precursors from the two recipes, or change conditions. "
                        "Return the JSON format as usual.")

PARENT_BLOCK = """Recipe {label}:
{recipe_json}
Validity check: {validity}
Ranker score: {score}"""


def TASK_PROMPT(target: str) -> str:
    from stratified_difficulty_eval import SYSTEM_MSG
    return SYSTEM_MSG + "\n\nTarget: " + target + "\n\nProvide your synthesis route as a JSON object."


def _parent(label: str, p: dict) -> str:
    rj = p.get("answer_json")
    if not rj:  # parsed but the JSON block was not recoverable verbatim: show the precursor set
        rj = json.dumps({"precursors": [{"formula": f} for f in p["recipe"]]}, indent=1)
    return PARENT_BLOCK.format(label=label, recipe_json=rj,
                               validity="pass" if p["valid"] else "fail",
                               score="n/a (failed validity)" if p.get("fitness") is None
                               else f"{p['fitness']:.4f}")


def MUTATION_PROMPT(target: str, parent_a: dict, parent_b: dict) -> str:
    return (TASK_PROMPT(target) + "\n\n" + _parent("A", parent_a) + "\n\n" + _parent("B", parent_b)
            + "\n\n" + MUTATION_INSTRUCTION)
