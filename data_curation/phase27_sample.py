#!/usr/bin/env python
"""
data_curation/phase27_sample.py -- Phase 27 generation on Base Qwen3-8B (no adapter), vLLM,
bf16, T 0.9, top-p 0.95, 8,192 new tokens, TASK_PROMPT (docs/phases/PHASE27_PREREG.md).
The only difference between arms is enable_thinking in the chat template.

Jobs:
  gate   Gate S27: 4 compounds (LiZnPO4, KNiPO4, BaLiBO3, Li3Fe2(PO4)3), 16 per arm,
         gate-only seed bases 2711 (ON) / 2712 (OFF) -> data/novelty/phase27/gate_{on,off}.jsonl
  on     27A ON:  128 fresh per ASTRAL compound, seed base 2701 -> data/novelty/phase27/on_astral.jsonl
  off    27A OFF: 1,024 per ASTRAL compound, seed base 2702  -> data/novelty/phase27/off_astral.jsonl

Imports 22D's Gen / seed_for / read_rows / append_rows (data_curation/phase22_search.py,
unedited). Seeds: seed_for(base, t_idx, 0, 0) + k, the 22D rule; all seeds of all jobs are
asserted pairwise distinct before any generation. OFF rendering is asserted to equal the ON
rendering + EMPTY_THINK (research/phase25_tf.py). Resume-safe per compound (plain samples are
appended per compound; a restart continues from the first missing sample index).

Usage (tmux, mira-vllm env, PYTHONPATH=.):  python data_curation/phase27_sample.py --job gate
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

from data_curation.phase22_search import Gen, append_rows, read_rows, seed_for  # noqa: E402
from research.phase22_common import SAMPLING, astral_targets, notify  # noqa: E402
from research.phase22_prompts import TASK_PROMPT  # noqa: E402
from research.phase25_tf import EMPTY_THINK  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "novelty" / "phase27"
GATE_TARGETS = ["LiZnPO4", "KNiPO4", "BaLiBO3", "Li3Fe2(PO4)3"]
JOBS = {  # job -> (thinking, n per compound, seed base, targets-key, output file)
    "gate_on": (True, 16, 2711, "gate", "gate_on.jsonl"),
    "gate_off": (False, 16, 2712, "gate", "gate_off.jsonl"),
    "on": (True, 128, 2701, "astral", "on_astral.jsonl"),
    "off": (False, 1024, 2702, "astral", "off_astral.jsonl"),
}


def targets_for(key: str) -> list[tuple[int, str]]:
    ast = astral_targets()
    assert len(ast) == 35, len(ast)
    if key == "astral":
        return list(enumerate(ast))
    return [(ast.index(t), t) for t in GATE_TARGETS]  # t_idx = ASTRAL index, same packing as 22D


def all_seeds() -> dict[int, tuple]:
    seen = {}
    for job, (_, n, base, key, _) in JOBS.items():
        for i, t in targets_for(key):
            for k in range(n):
                s = seed_for(base, i, 0, 0) + k
                assert s not in seen, f"seed collision {s}: {seen[s]} vs {(job, t, k)}"
                seen[s] = (job, t, k)
    return seen


class Gen27(Gen):
    """22D's Gen with enable_thinking switchable; rendering checked against EMPTY_THINK."""

    def render(self, prompt: str, thinking: bool) -> str:
        msgs = [{"role": "user", "content": prompt}]
        on = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if thinking:
            return on
        off = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert off == on + EMPTY_THINK, "OFF rendering is not ON + EMPTY_THINK"
        return off

    def run27(self, prompts: list[str], seeds: list[int], thinking: bool) -> list[dict]:
        rendered = [self.render(p, thinking) for p in prompts]
        params = [self.SamplingParams(temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                                      max_tokens=SAMPLING["max_tokens"], seed=s) for s in seeds]
        outs = self.llm.generate(rendered, params)
        res = []
        for o, s in zip(outs, seeds):
            k = len(o.outputs[0].token_ids)
            res.append({"completion": o.outputs[0].text, "n_tokens": k, "clipped": k >= SAMPLING["max_tokens"],
                        "seed": s, "prompt_tokens": len(o.prompt_token_ids)})
        return res


def run_job(gen: Gen27, job: str):
    thinking, n, base, key, fname = JOBS[job]
    path = DATA_DIR / fname
    have = {}
    for r in read_rows(path):
        have[r["target"]] = have.get(r["target"], 0) + 1
    meta = {**gen.meta, "thinking": thinking, "job": job, "seed_base": base}
    tl = targets_for(key)
    if key == "gate":  # gate: one batch over all 4 compounds so the timing reflects a mixed batch
        todo = [(i, t, k) for i, t in tl for k in range(have.get(t, 0), n)]
        if todo:
            t0 = time.time()
            outs = gen.run27([TASK_PROMPT(t) for _, t, _ in todo], [seed_for(base, i, 0, 0) + k for i, _, k in todo],
                             thinking)
            wall = time.time() - t0
            rows = [{"target": t, "set": "astral", "arm": job, "gen": None, "child": k, "prompt_kind": "task",
                     **o, "meta": {**meta, "batch_wall_s": wall, "batch_size": len(todo)}}
                    for (i, t, k), o in zip(todo, outs)]
            append_rows(path, rows)
            print(f"{job}: {len(rows)} in {wall / 60:.1f} min", flush=True)
        return
    for j, (i, t) in enumerate(tl):
        if have.get(t, 0) >= n:
            continue
        idx = list(range(have.get(t, 0), n))
        t0 = time.time()
        outs = gen.run27([TASK_PROMPT(t)] * len(idx), [seed_for(base, i, 0, 0) + k for k in idx], thinking)
        wall = time.time() - t0
        rows = [{"target": t, "set": "astral", "arm": job, "gen": None, "child": k, "prompt_kind": "task", **o,
                 "meta": {**meta, "batch_wall_s": wall, "batch_size": len(idx)}} for k, o in zip(idx, outs)]
        append_rows(path, rows)
        print(f"{job} {t}: {len(rows)} in {wall / 60:.1f} min ({j + 1}/{len(tl)})", flush=True)
        if (j + 1) % 5 == 0:
            notify(f"MIRA phase27 {job}: {j + 1}/{len(tl)} compounds done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["gate", "on", "off"])
    a = ap.parse_args()
    seeds = all_seeds()
    print(f"seed check: {len(seeds)} requests across all jobs, all distinct", flush=True)
    gen = Gen27()
    for job in (["gate_on", "gate_off"] if a.job == "gate" else [a.job]):
        run_job(gen, job)
    notify(f"MIRA phase27 generation job {a.job}: COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        notify(f"MIRA phase27 generation CRASHED:\n{traceback.format_exc()[-1500:]}")
        raise
