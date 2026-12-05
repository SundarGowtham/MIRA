#!/usr/bin/env python
"""
research/phase23_common.py -- shared constants, provenance, parsing and pools
for Phase 23 (docs/phases/PHASE23_PREREG.md).

provenance(require_commit=True) asserts the live blob of PHASE23_PREREG.md
equals the blob saved at the start of the phase AND that the blob is in a
commit; analyses (anything computing a P-23 number) wait for the commit and
ping every 2 h. Generation, gates and parse caches call it with
require_commit=False.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

from research.phase22_common import notify  # noqa: E402,F401  (same ntfy topic)

PREREG_PATH = REPO_ROOT / "docs" / "phases" / "PHASE23_PREREG.md"
PREREG_BLOB_SHA_FROZEN = "7efb72f30b4f09c770def1e9080ba1778d318f60"
SEED = 20261204
HEAPS_SEED = 2301
N_BOOT = 10000
OUT_DIR = REPO_ROOT / "results" / "phase23"
STAGE_DIR = REPO_ROOT / "runs" / "phase23"
CACHE_DIR = STAGE_DIR / "cache"
DATA_DIR = REPO_ROOT / "data" / "novelty" / "phase23"
P20 = REPO_ROOT / "data" / "novelty" / "phase20"
P22 = REPO_ROOT / "data" / "novelty" / "phase22"
CHON = frozenset({"C", "O", "H", "N"})
SEEDS_23B = (2311, 2312, 2313)


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def prereg_commit() -> str | None:
    blob = _git("hash-object", str(PREREG_PATH))
    if blob != PREREG_BLOB_SHA_FROZEN:
        raise SystemExit(f"PHASE23_PREREG.md differs from the saved blob: {blob} != {PREREG_BLOB_SHA_FROZEN}")
    commits = _git("log", "--format=%H", "--find-object=" + blob, "--", str(PREREG_PATH)).splitlines()
    return commits[-1] if commits else None


def wait_for_prereg() -> str:
    waited = 0
    while True:
        c = prereg_commit()
        if c:
            return c
        if waited % 7200 == 0:
            notify("MIRA phase23: an analysis is waiting for docs/phases/PHASE23_PREREG.md to be committed "
                   f"(blob {PREREG_BLOB_SHA_FROZEN[:8]}). Run: git add docs/phases/PHASE23_PREREG.md && "
                   "git commit -m 'phase 23 prereg'")
        time.sleep(600)
        waited += 600


def provenance(require_commit: bool = True) -> dict:
    commit = wait_for_prereg() if require_commit else prereg_commit()
    return {"prereg_commit": commit, "prereg_blob_sha": PREREG_BLOB_SHA_FROZEN,
            "repo_head_at_run": _git("rev-parse", "HEAD"), "seed": SEED}


def write_json(name: str, obj: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing results file {path}")
    path.write_text(json.dumps(obj, indent=1, default=str))
    return path


# ------------------------------------------------------------------ parsing
def time_bin(h) -> str:
    if h is None:
        return "na"
    return "le4h" if h <= 4 else ("4to12h" if h <= 12 else "gt12h")


def condition_bin(route) -> str:
    """Hottest heating step: floor(T/100) and that step's longest heating time, binned."""
    best = None  # (T, time)
    for op in route.operations or []:
        c = op.conditions
        temps = list(c.heating_temperature or [])
        times = list(c.heating_time or [])
        for j, T in enumerate(temps):
            if T is None:
                continue
            tm = times[j] if j < len(times) else (times[-1] if times else None)
            if best is None or T > best[0] or (T == best[0] and (tm or -1) > (best[1] or -1)):
                best = (float(T), None if tm is None else float(tm))
    if best is None:
        return "na|na"
    return f"{int(best[0] // 100)}|{time_bin(best[1])}"


def parse_one(completion: str, target: str) -> tuple[list | None, str | None]:
    """-> (recipe as sorted list of atoms or None, condition bin or None)"""
    from core.reward import parse_completion
    from support_growth_by_checkpoint import precset_of
    try:
        route = parse_completion(completion, target)
    except Exception:
        return None, None
    if route is None:
        return None, None
    try:
        ps = list(precset_of(route))
    except Exception:
        return None, None
    if not ps:
        return None, None
    try:
        cb = condition_bin(route)
    except Exception:
        cb = "na|na"
    return ps, cb


# ------------------------------------------------------------------ pools (23B)
@lru_cache(maxsize=1)
def _formula_elements() -> dict[str, frozenset]:
    """normalized formula -> element set, for MP formulas pymatgen parses (deduplicated after normalization)."""
    import warnings
    from pymatgen.core import Composition
    from validator import SynthesisValidator
    norm = SynthesisValidator._normalize_formula
    with open(REPO_ROOT / "data/cache/mp_formula_set.pkl", "rb") as f:
        fs = pickle.load(f)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in sorted(fs):
            try:
                els = frozenset(e.symbol for e in Composition(f).elements)
                n = norm(f)
            except Exception:
                continue
            if els and n not in out:
                out[n] = els
                _DISPLAY[n] = f
    return out


_DISPLAY: dict[str, str] = {}


def display_formula(norm_formula: str) -> str:
    """The MP formula string a normalized pool entry came from (what the model is shown)."""
    _formula_elements()
    return _DISPLAY.get(norm_formula, norm_formula)


def target_elements(target: str) -> frozenset:
    from pymatgen.core import Composition
    return frozenset(e.symbol for e in Composition(target).elements)


def pool_for(target: str, arm: str) -> list[str]:
    """Arm c: elements subset of target elements + CHON and >= 1 target cation.
    Arm d: >= 1 target cation, no other filter. Target formula itself removed. Sorted (deterministic)."""
    from validator import SynthesisValidator
    te = target_elements(target)
    cat = te - CHON
    tnorm = SynthesisValidator._normalize_formula(target)
    out = []
    for f, els in _formula_elements().items():
        if f == tnorm or not (els & cat):
            continue
        if arm == "c" and not els <= (te | CHON):
            continue
        out.append(f)
    return sorted(out)
