#!/usr/bin/env python
"""
research/phase27_gate.py -- Gate S27 report (docs/phases/PHASE27_PREREG.md, 27A gate).

Reads data/novelty/phase27/gate_{on,off}.jsonl (written by data_curation/phase27_sample.py --job gate).
Reports: rendering checks (OFF == ON + EMPTY_THINK; ON == 22D rendering, via prompt-token counts against
the stored 22D rows), parse rate per arm (bar 0.70), share of OFF answers with prose before the JSON,
clipped share, median output tokens, three full OFF answers, projected wall time.
Does NOT compute textbook or robot shares (prereg).

Writes results/phase27/gate_s27.json and results/phase27/gate_s27_off_answers.md (refuses to overwrite).
Usage (mira-vllm env, PYTHONPATH=.):  python research/phase27_gate.py
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

from research.phase22_prompts import TASK_PROMPT  # noqa: E402
from research.phase23_common import parse_one  # noqa: E402
from research.phase25_tf import EMPTY_THINK  # noqa: E402

DATA = REPO_ROOT / "data" / "novelty" / "phase27"
OUT = REPO_ROOT / "results" / "phase27"
D1024 = REPO_ROOT / "data" / "novelty" / "phase22" / "d1024_astral.jsonl"
PARSE_BAR = 0.70
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
FENCE_RE = re.compile(r"```[a-zA-Z]*")
N_ON, N_OFF, N_T = 128, 1024, 35
H25C = (22.0, 13_440)  # spec: 25C ran 13,440 thinking-on answers in about 22 hours


def prose_before_json(c: str) -> bool:
    s = FENCE_RE.sub("", THINK_RE.sub("", c, count=1))
    i = s.find("{")
    head = s if i < 0 else s[:i]
    return bool(head.strip())


def rows(p: Path):
    return [json.loads(l) for l in p.open() if l.strip()]


def main():
    for name in ("gate_s27.json", "gate_s27_off_answers.md"):
        if (OUT / name).exists():
            raise SystemExit(f"refusing to overwrite {OUT / name}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    on, off = rows(DATA / "gate_on.jsonl"), rows(DATA / "gate_off.jsonl")
    targets = sorted({r["target"] for r in on})

    # rendering checks
    render = {}
    d22_ptok = {}
    with D1024.open() as f:
        for line in f:
            r = json.loads(line)
            if r["target"] in targets and r["target"] not in d22_ptok:
                d22_ptok[r["target"]] = r["prompt_tokens"]
            if len(d22_ptok) == len(targets):
                break
    for t in targets:
        msgs = [{"role": "user", "content": TASK_PROMPT(t)}]
        ron = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        roff = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_on = {r["prompt_tokens"] for r in on if r["target"] == t}
        p_off = {r["prompt_tokens"] for r in off if r["target"] == t}
        render[t] = {"off_equals_on_plus_EMPTY_THINK": roff == ron + EMPTY_THINK,
                     "off_tail_repr": repr(roff[-40:]),
                     "prompt_tokens_on_gate": sorted(p_on), "prompt_tokens_22D_stored": d22_ptok.get(t),
                     "on_matches_22D": p_on == {d22_ptok.get(t)},
                     "prompt_tokens_off_gate": sorted(p_off),
                     "off_minus_on_tokens": (min(p_off) - min(p_on)) if p_on and p_off else None,
                     "EMPTY_THINK_tokens": len(tok(EMPTY_THINK, add_special_tokens=False)["input_ids"])}

    def arm_stats(rs):
        parsed = [parse_one(r["completion"], r["target"])[0] for r in rs]
        per_t = {}
        for r, p in zip(rs, parsed):
            d = per_t.setdefault(r["target"], [0, 0])
            d[0] += p is not None
            d[1] += 1
        toks = [r["n_tokens"] for r in rs]
        return {"n": len(rs), "parse_rate": sum(p is not None for p in parsed) / len(rs),
                "parse_by_target": {t: f"{a}/{b}" for t, (a, b) in per_t.items()},
                "clipped_share": sum(r["clipped"] for r in rs) / len(rs),
                "median_output_tokens": statistics.median(toks), "mean_output_tokens": statistics.mean(toks),
                "prose_before_json_share": sum(prose_before_json(r["completion"]) for r in rs) / len(rs),
                "batch_wall_s": rs[0]["meta"]["batch_wall_s"], "batch_size": rs[0]["meta"]["batch_size"],
                "gen_tokens_per_s_in_gate_batch": sum(toks) / rs[0]["meta"]["batch_wall_s"]}, parsed

    s_on, _ = arm_stats(on)
    s_off, parsed_off = arm_stats(off)

    # projected wall time. ON: the spec's 25C rate (thinking-on answers, larger batches than the gate).
    # OFF: total expected output tokens / gate throughput (an upper bound: the main run batches 1,024 per
    # compound, the gate 64 in total); also scaled by the ON gate/25C ratio as a second estimate.
    on_h_25c = H25C[0] * (N_ON * N_T) / H25C[1]
    off_tokens = s_off["mean_output_tokens"] * N_OFF * N_T
    off_h_gate = off_tokens / s_off["gen_tokens_per_s_in_gate_batch"] / 3600
    on_h_gate = s_on["mean_output_tokens"] * N_ON * N_T / s_on["gen_tokens_per_s_in_gate_batch"] / 3600
    off_h_scaled = off_h_gate * (on_h_25c / on_h_gate) if on_h_gate > 0 else None
    proj = {"on_hours_from_25C_rate": on_h_25c, "on_hours_from_gate_throughput": on_h_gate,
            "off_hours_from_gate_throughput_upper_bound": off_h_gate,
            "off_hours_scaled_by_on_gate_to_25C_ratio": off_h_scaled,
            "note": "gate batches are 64 requests; the main OFF run batches 1,024 per compound, so the gate "
                    "throughput understates it. The scaled estimate assumes OFF speeds up from gate to main run "
                    "by the same factor ON does from gate to 25C."}

    # three full OFF answers, one per compound for the first three gate compounds, the first parsed sample of each
    picks = []
    for t in ["LiZnPO4", "KNiPO4", "BaLiBO3"]:
        cand = [r for r, p in zip(off, parsed_off) if r["target"] == t]
        cand.sort(key=lambda r: r["child"])
        picks.append(cand[0])
    md = ["# Gate S27: three full OFF answers (thinking off)", "",
          "First sample (child 0) for each of three gate compounds, verbatim. For reading by eye.", ""]
    for r in picks:
        md += [f"## {r['target']} (child {r['child']}, seed {r['seed']}, {r['n_tokens']} tokens, "
               f"clipped {r['clipped']})", "", "```", r["completion"], "```", ""]

    checks = {"off_renders_as_EMPTY_THINK": all(v["off_equals_on_plus_EMPTY_THINK"] for v in render.values()),
              "on_renders_as_22D": all(v["on_matches_22D"] for v in render.values()),
              "parse_on_ge_0.70": s_on["parse_rate"] >= PARSE_BAR,
              "parse_off_ge_0.70": s_off["parse_rate"] >= PARSE_BAR}
    doc = {"block": "Gate S27", "prereg": "docs/phases/PHASE27_PREREG.md", "prereg_commit": None,
           "repo_head_at_run": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                                       text=True).strip(),
           "gate_targets": targets, "n_per_arm_per_target": 16, "seed_bases": {"on": 2711, "off": 2712},
           "checks": checks, "pass": all(checks.values()), "rendering": render, "on": s_on, "off": s_off,
           "projected_wall_time": proj, "off_answers_file": "results/phase27/gate_s27_off_answers.md",
           "not_computed": "textbook and robot shares (prereg: not reported at the gate)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_s27.json").write_text(json.dumps(doc, indent=1, default=str))
    (OUT / "gate_s27_off_answers.md").write_text("\n".join(md))
    print(json.dumps({k: doc[k] for k in ("checks", "pass", "projected_wall_time")}, indent=1, default=str))
    for arm in ("on", "off"):
        print(arm, {k: doc[arm][k] for k in ("n", "parse_rate", "parse_by_target", "clipped_share",
                                            "median_output_tokens", "prose_before_json_share", "batch_wall_s")})


if __name__ == "__main__":
    main()
