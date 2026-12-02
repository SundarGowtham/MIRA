#!/usr/bin/env python
"""
data_curation/phase22_eureka.py -- 22B V3 (Eureka-style verifier programs).

Base Qwen3-8B (vLLM, bf16, T 0.9, top-p 0.95, 8,192 new tokens, thinking on)
writes Python `def score(f): ...` functions over the fixed 22B feature API
(research/phase22_verifier.py). 16 programs per round, 10 rounds. Round 1
shows the API only; each later round also shows the top 4 programs so far
with their training agreement. The final program is the one with the highest
training agreement (ties: earliest). No test split is touched here.

One search per training set:
  arrows3 : all ARROWS3 pairs (primary split's training set)
  astral  : the 35 ASTRAL pairs (secondary split's training set)

Programs run with no imports and a restricted builtin set
(phase22_verifier.compile_program).

Outputs: data/novelty/phase22/v3_programs_<train>.jsonl (every program,
resume-safe by round), runs/phase22/v3_selected_<train>.json.
Usage (mira-vllm env, PYTHONPATH=.): python data_curation/phase22_eureka.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))
from research.phase22_common import BASE_MODEL, DATA_DIR, SAMPLING, STAGE_DIR, notify  # noqa: E402
from research.phase22_verifier import (FEAT_CACHE, compile_program, feature_names, make_pairs,  # noqa: E402
                                       program_agreement)

N_PER_ROUND, N_ROUNDS, TOP_K, SEED_BASE = 16, 10, 4, 2205

FEATURE_DOC = {
    "rk_driving_force_margin": "ranker: thermodynamic driving force of the reaction, 0-1 (higher = more favorable)",
    "rk_temperature_economy": "ranker: how far below the literature temperature the route runs, 0-1",
    "rk_volatility_risk": "ranker: 1 = little risk of losing volatile elements, 0 = high risk",
    "rk_precursor_instability": "ranker: precursor instability score, 0-1",
    "rk_n_precursors": "ranker: fewer-precursors score, 0-1",
    "rk_slice_competing_phases": "ranker: few competing phases in the chemical slice, 0-1",
    "rk_precursor_decomposition_match": "ranker: precursors decompose near the reaction temperature, 0-1",
    "rk_reward": "ranker: overall weighted score (0 if a validity gate fails)",
    "val_*": "validator channels (stoichiometry, amount_accuracy, charge_neutrality, target_match, "
             "target_stability, temperature_plausible, thermodynamic_favorable, operation_order, "
             "precursors_exist, chempot_atmosphere), each 0-1",
    "cls_carbonate / cls_hydroxide / cls_nitrate / cls_oxide / cls_other": "1.0 if any precursor is in that class",
    "n_precursors": "number of distinct precursors",
    "max_T": "maximum temperature in degrees C",
}

PROMPT = """You are designing a scoring function that predicts which of two solid-state synthesis recipes for the same target gives the higher measured yield of the target phase in the lab.

Write a Python function `score(f)` that takes one recipe's features as a dict `f` and returns a float; a higher score means a better recipe. Any value in `f` may be None (not computable) - handle that. Do not import anything; `math` is available as a global. Use only plain Python.

Available keys in f:
{keys}

Meaning:
{doc}

{history}Return only the function, in one ```python code block."""


def extract(text: str) -> str | None:
    tail = text.rsplit("</think>", 1)[-1]
    m = re.findall(r"```(?:python)?\n(.*?)```", tail, re.S)
    src = m[-1] if m else (tail[tail.find("def score"):] if "def score" in tail else None)
    return src.strip() if src and "def score" in src else None


def main():
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    recs = json.loads(FEAT_CACHE.read_text())
    keys = feature_names(recs)
    doc = "\n".join(f"- {k}: {v}" for k, v in FEATURE_DOC.items())
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    llm = LLM(model=BASE_MODEL, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=4096 + SAMPLING["max_tokens"], seed=SEED_BASE)
    for ti, train in enumerate(("arrows3", "astral")):
        pairs = make_pairs(recs, train)
        out = DATA_DIR / f"v3_programs_{train}.jsonl"
        progs = [json.loads(l) for l in out.open()] if out.exists() else []
        for rnd in range(1, N_ROUNDS + 1):
            if any(p["round"] == rnd for p in progs):
                continue
            good = sorted([p for p in progs if p["train_agreement"] is not None],
                          key=lambda p: (-p["train_agreement"], p["round"], p["idx"]))[:TOP_K]
            hist = ""
            if good:
                hist = "Best functions so far, with their agreement with the lab on the training pairs:\n\n" + \
                       "\n\n".join(f"# training agreement {p['train_agreement']:.3f}\n{p['source']}" for p in good) + \
                       "\n\nWrite a new function that should agree with the lab more often.\n\n"
            prompt = PROMPT.format(keys=", ".join(keys), doc=doc, history=hist)
            rendered = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True)
            params = [SamplingParams(temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                                     max_tokens=SAMPLING["max_tokens"],
                                     seed=SEED_BASE * 1_000_000 + ti * 100_000 + rnd * 100 + i)
                      for i in range(N_PER_ROUND)]
            t0 = time.time()
            outs = llm.generate([rendered] * N_PER_ROUND, params)
            new = []
            for i, o in enumerate(outs):
                src = extract(o.outputs[0].text)
                agr, err = None, None
                if src:
                    try:
                        agr = program_agreement(compile_program(src), pairs)
                    except Exception as e:
                        err = repr(e)[:300]
                else:
                    err = "no score() function found"
                new.append({"train": train, "round": rnd, "idx": i, "source": src, "train_agreement": agr,
                            "error": err, "n_tokens": len(o.outputs[0].token_ids), "n_train_pairs": len(pairs)})
            with out.open("a") as f:
                for p in new:
                    f.write(json.dumps(p) + "\n")
            progs += new
            best = max((p["train_agreement"] for p in progs if p["train_agreement"] is not None), default=None)
            print(f"V3 {train} round {rnd}: {sum(p['source'] is not None for p in new)}/16 programs, "
                  f"{sum(p['train_agreement'] is not None for p in new)} ran, best so far {best} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        ok = [p for p in progs if p["train_agreement"] is not None]
        sel = sorted(ok, key=lambda p: (-p["train_agreement"], p["round"], p["idx"]))[0] if ok else None
        STAGE_DIR.mkdir(parents=True, exist_ok=True)
        (STAGE_DIR / f"v3_selected_{train}.json").write_text(json.dumps(
            {"train": train, "selected": sel, "n_programs": len(progs), "n_ran": len(ok),
             "rule": "highest training agreement; ties -> earliest round, lowest index"}, indent=1))
        notify(f"MIRA phase22 V3 ({train}): selected program train agreement "
               f"{sel['train_agreement'] if sel else None}")


if __name__ == "__main__":
    main()
