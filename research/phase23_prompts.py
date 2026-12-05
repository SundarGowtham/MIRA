#!/usr/bin/env python
"""
research/phase23_prompts.py -- the fixed prompt of Phase 23B arms (c) and (d)
(docs/phases/PHASE23_PREREG.md). Saved before any 23B generation. Do not edit
after generation starts.

Arm (a) uses 22A's MUTATION_PROMPT unchanged (research/phase22_prompts.py).
Arms (c) and (d) use SWAP_PROMPT: the task prompt and the two parents exactly
as 22A shows them, then the precursor swap (X in Recipe A replaced by Y,
chosen before the call from the arm's pool) and the fixed instruction below.
"""
from __future__ import annotations

from research.phase22_prompts import TASK_PROMPT, _parent

SWAP_INSTRUCTION = ("Precursor swap: in Recipe A, replace {x} with {y}. "
                    "Propose one new synthesis recipe for this target that uses {y} as a precursor in place of {x}. "
                    "Write its conditions (temperatures, times, atmospheres). You may adjust the other precursors "
                    "and the amounts. Return the JSON format as usual.")


def SWAP_PROMPT(target: str, parent_a: dict, parent_b: dict, x: str, y: str) -> str:
    return (TASK_PROMPT(target) + "\n\n" + _parent("A", parent_a) + "\n\n" + _parent("B", parent_b)
            + "\n\n" + SWAP_INSTRUCTION.format(x=x, y=y))
