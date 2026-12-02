#!/usr/bin/env python
"""
research/phase22_common.py -- shared constants, provenance and scoring for
Phase 22 (docs/phases/PHASE22_PREREG.md).

provenance(require_commit=True) asserts the live blob of PHASE22_PREREG.md
equals the blob saved at the start of the phase AND that the blob is in a
commit. Every ANALYSIS step (anything that computes a P-22 number) calls it
with require_commit=True and, if the commit is missing, waits and pings every
2 h (wait_for_prereg). Stage 0, code, gates, generation and training are not
analyses and call it with require_commit=False.

Fixed definitions (spec table):
  recipe        precset_of (research/support_growth_by_checkpoint.py)
  validity      every ranker v2 gate passes with validator_version=2, the
                gate E1 trained under (core/ranker.py, --validator-version 2)
  fitness       ranker v2 reward, only for valid recipes
  sampling      vLLM bf16 base (+ LoRA), T 0.9, top-p 0.95, 8,192 new tokens,
                Qwen3 thinking on, stratified_difficulty_eval.SYSTEM_MSG prompt
  targets       ASTRAL 35 + the 40 held-out targets (data/novelty/heldout_targets.json)
  CIs           95%, cluster bootstrap over targets, 10,000 draws, seed 20261125
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

PREREG_PATH = REPO_ROOT / "docs" / "phases" / "PHASE22_PREREG.md"
PREREG_BLOB_SHA_FROZEN = "96b1c0416efa5bf0fc722a6c69e2653efcff4e28"
SEED = 20261125
N_BOOT = 10000
OUT_DIR = REPO_ROOT / "results" / "phase22"
STAGE_DIR = REPO_ROOT / "runs" / "phase22"
DATA_DIR = REPO_ROOT / "data" / "novelty" / "phase22"
NTFY_TOPIC = "mira-g5x7k2-status"
BASE_MODEL = "Qwen/Qwen3-8B"
SAMPLING = {"temperature": 0.9, "top_p": 0.95, "max_tokens": 8192}
GATE_NAMES = ["balances", "precursors_exist", "charge_neutral", "format_ok", "temperature_physical"]
ASTRAL_PATH = REPO_ROOT / "results" / "astral_validation_set.json"
HELDOUT_PATH = REPO_ROOT / "data" / "novelty" / "heldout_targets.json"
# before-model 232-sample references (200 "reference" + 32 "resampling_rate")
REFERENCES = {
    "base": {"astral": REPO_ROOT / "data/novelty/base_reference_astral.jsonl",
             "heldout": REPO_ROOT / "data/novelty/base_reference_heldout.jsonl"},
    "sft_rssft_full": {"astral": REPO_ROOT / "data/novelty/phase20/sft_rssft_full_reference_astral.jsonl",
                       "heldout": REPO_ROOT / "data/novelty/phase20/sft_rssft_full_reference_heldout.jsonl"},
}


def notify(msg: str) -> None:
    try:
        urllib.request.urlopen(urllib.request.Request(
            f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode(), method="POST"), timeout=10).read()
    except Exception:
        pass
    print(f"[ntfy] {msg}", flush=True)


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def prereg_commit() -> str | None:
    blob = _git("hash-object", str(PREREG_PATH))
    if blob != PREREG_BLOB_SHA_FROZEN:
        raise SystemExit(f"PHASE22_PREREG.md differs from the saved blob: {blob} != {PREREG_BLOB_SHA_FROZEN}")
    commits = _git("log", "--format=%H", "--find-object=" + blob, "--", str(PREREG_PATH)).splitlines()
    return commits[-1] if commits else None


def wait_for_prereg() -> str:
    """Analyses only: block until the saved blob is committed, pinging every 2 h."""
    waited = 0
    while True:
        c = prereg_commit()
        if c:
            return c
        if waited % 7200 == 0:
            notify("MIRA phase22: an analysis is waiting for docs/phases/PHASE22_PREREG.md to be committed "
                   f"(blob {PREREG_BLOB_SHA_FROZEN[:8]})")
        time.sleep(600)
        waited += 600


def provenance(require_commit: bool = True) -> dict:
    commit = wait_for_prereg() if require_commit else prereg_commit()
    return {"prereg_commit": commit, "prereg_blob_sha": PREREG_BLOB_SHA_FROZEN,
            "repo_head_at_run": _git("rev-parse", "HEAD"), "seed": SEED}


def write_json(name: str, obj: dict) -> Path:
    """New files only: refuse to overwrite any existing file."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing results file {path}")
    path.write_text(json.dumps(obj, indent=1, default=str))
    return path


def astral_targets() -> list[str]:
    return [t["target"] for t in json.loads(ASTRAL_PATH.read_text())["targets"]]


def heldout_targets() -> list[str]:
    return list(json.loads(HELDOUT_PATH.read_text()))


def all_targets() -> list[tuple[str, str]]:
    return [(t, "astral") for t in astral_targets()] + [(t, "heldout") for t in heldout_targets()]


# ---------------------------------------------------------------------------
# Scoring: validity gate + ranker fitness, exactly as E1's reward computed them
# ---------------------------------------------------------------------------
class Scorer:
    def __init__(self):
        from core.ranker import Ranker, build_precursor_frequency
        from probe_hardening import load_literature
        from validator import ThermoChecker
        with open(REPO_ROOT / "data/cache/mp_formula_set.pkl", "rb") as f:
            fs = pickle.load(f)
        thermo = ThermoChecker.from_sharded_cache(REPO_ROOT / "data/cache/pd_index.json", REPO_ROOT)
        freq = build_precursor_frequency(REPO_ROOT / "data/raw/synthesis_clean.json")
        self.ranker = Ranker(fs, thermo, freq, validator_version=2)
        self.lit = load_literature(REPO_ROOT / "misc/kononova_triage_results3.json",
                                   REPO_ROOT / "data/raw/synthesis_clean.json")

    def score(self, completion: str, target: str) -> dict:
        """-> {parsed, recipe (list|None), valid, fitness (float|None), answer_json, breakdown}"""
        from core.reward import parse_completion
        from support_growth_by_checkpoint import precset_of
        try:
            route = parse_completion(completion, target)
        except Exception:
            route = None
        recipe = None
        if route is not None:
            try:
                recipe = list(precset_of(route)) or None
            except Exception:
                recipe = None
        lit = self.lit.get(target, {})
        try:
            _, bd = self.ranker.score(route, target, lit_T=lit.get("max_T"), lit_n_ops=lit.get("n_ops"))
        except Exception as e:
            bd = {"error": repr(e)}
        valid = bool(recipe) and all(bd.get(f"gate_{g}") is True for g in GATE_NAMES)
        return {"parsed": recipe is not None, "recipe": recipe, "valid": valid,
                "fitness": float(bd["reward"]) if valid and isinstance(bd.get("reward"), (int, float)) else None,
                "answer_json": answer_json(completion), "breakdown": bd}


def answer_json(completion: str) -> str | None:
    """The final JSON object the model wrote (text after the last </think>)."""
    tail = completion.rsplit("</think>", 1)[-1]
    i, j = tail.find("{"), tail.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.dumps(json.loads(tail[i:j + 1]), indent=1)
    except Exception:
        return None


def reference_recipes(model: str, target_set: str) -> dict[str, set]:
    """target -> set of recipes in the model's full 232-sample reference."""
    from core.reward import parse_completion
    from support_growth_by_checkpoint import precset_of
    cache = OUT_DIR / f"_ref_recipes_{model}_{target_set}.json"
    if cache.exists():
        return {t: {tuple(r) for r in rs} for t, rs in json.loads(cache.read_text()).items()}
    out: dict[str, set] = {}
    for line in REFERENCES[model][target_set].open():
        if not line.strip():
            continue
        rec = json.loads(line)
        out.setdefault(rec["target"], set())
        try:
            route = parse_completion(rec["completion"], rec["target"])
            ps = precset_of(route) if route is not None else None
        except Exception:
            ps = None
        if ps:
            out[rec["target"]].add(tuple(ps))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({t: sorted(list(r) for r in rs) for t, rs in out.items()}))
    return out
