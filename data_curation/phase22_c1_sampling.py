#!/usr/bin/env python
"""
data_curation/phase22_c1_sampling.py -- 22C-1 n32 sampling at steps 100, 200
and 300 of gdpo-e1-novelty-rssft-full, ASTRAL + held-out, with Phase 20's
sampler unchanged (data_curation/phase20_sampling.py: vLLM bf16 base + LoRA,
LLM(seed=42), T 0.9, top-p 0.95, 8,192 tokens, same closed-book prompt),
redirected to new tags and data/novelty/phase22/. Resume-safe per target.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import data_curation.phase20_sampling as s  # noqa: E402

RUN = "runs/gdpo-qlora-gdpo-e1-novelty-rssft-full"
s.ADAPTERS = {f"novelty_ckpt{c}": f"{RUN}/checkpoint-{c}" for c in (100, 200, 300)}
s.JOBS = {"c1": s.n32_jobs(list(s.ADAPTERS))}
s.OUT = REPO_ROOT / "data" / "novelty" / "phase22"

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--job", "c1"]
    s.main()
