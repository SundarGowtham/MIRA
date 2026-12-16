#!/usr/bin/env python
"""
research/phase25_common.py -- shared constants, provenance and pools for
Phase 25 (docs/phases/PHASE25_PREREG.md, committed 1fd47fc).

provenance() asserts the live blob of PHASE25_PREREG.md equals the blob
committed before any Phase 25 number was computed, and returns the commit.
Analysis-only phase: no training anywhere in this module's callers.
"""
from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

from research.phase22_common import notify  # noqa: E402,F401
from research.phase23_common import (CHON, _formula_elements, display_formula, parse_one,  # noqa: E402,F401
                                     pool_for, target_elements)

PREREG_PATH = REPO_ROOT / "docs" / "phases" / "PHASE25_PREREG.md"
PREREG_BLOB_SHA_FROZEN = "072f9dd27f2d0b11c24bc5db27eeb6110fce5ed9"
SEED = 20261216
N_BOOT = 10000
SEEDS_25C = (2311, 2312, 2313)
OUT_DIR = REPO_ROOT / "results" / "phase25"
STAGE_DIR = REPO_ROOT / "runs" / "phase25"
DATA_DIR = REPO_ROOT / "data" / "novelty" / "phase25"
P23_DATA = REPO_ROOT / "data" / "novelty" / "phase23"          # read only
D1024 = REPO_ROOT / "data" / "novelty" / "phase22" / "d1024_astral.jsonl"  # read only
P23A = REPO_ROOT / "results" / "phase23" / "p23a.json"
P22D = REPO_ROOT / "results" / "phase22" / "p22d.json"
ASTRAL_PATH = REPO_ROOT / "results" / "astral_validation_set.json"


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    blob = _git("hash-object", str(PREREG_PATH))
    if blob != PREREG_BLOB_SHA_FROZEN:
        raise SystemExit(f"PHASE25_PREREG.md differs from the committed blob: {blob} != {PREREG_BLOB_SHA_FROZEN}")
    commits = _git("log", "--format=%H", "--find-object=" + blob, "--", str(PREREG_PATH)).splitlines()
    if not commits:
        raise SystemExit("PHASE25_PREREG.md blob is not in any commit")
    return {"prereg_commit": commits[-1], "prereg_blob_sha": blob,
            "repo_head_at_run": _git("rev-parse", "HEAD"), "seed": SEED}


def write_json(name: str, obj: dict, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing results file {path}")
    path.write_text(json.dumps(obj, indent=1, default=str))
    return path


def norm(f: str) -> str:
    from validator import SynthesisValidator
    return SynthesisValidator._normalize_formula(f)


# ------------------------------------------------------------------ targets
def astral() -> dict:
    return {t["target"]: t for t in json.loads(ASTRAL_PATH.read_text())["targets"]}


def astral_order() -> list[str]:
    return [t["target"] for t in json.loads(ASTRAL_PATH.read_text())["targets"]]


def unseen_18() -> dict:
    return json.loads(P23A.read_text())["astral_unseen_sets"]["per_target"]


def blocked_17() -> dict[str, str]:
    """target -> the one missing atom (normalized), prereg 'Blocked targets'."""
    out = {}
    for t, v in unseen_18().items():
        miss = v["atoms_base_never_proposed_for_target"]
        if len(miss) == 1:
            out[t] = norm(miss[0])
    assert len(out) == 17, len(out)
    return out


def control_17() -> list[str]:
    pt = json.loads(P22D.read_text())["P_22D_1"]["per_target"]
    out = [t for t, v in pt.items() if v["count"] > 0]
    assert len(out) == 17, len(out)
    return out


# ------------------------------------------------------------------ d1024 vocabulary
@lru_cache(maxsize=1)
def d1024_recipes() -> dict[str, list[tuple]]:
    """target -> list of parsed recipes (one per parsed sample), from the 22D parse cache."""
    cache = REPO_ROOT / "results" / "phase22" / "_recipes_d1024_astral.json"
    raw = json.loads(cache.read_text())["recipes"]
    out = {}
    for t, v in raw.items():
        out[t] = [tuple(r) for r in v if r]
    assert len(out) == 35, len(out)
    return out


def atoms_by_target() -> dict[str, set]:
    return {t: {a for r in rs for a in r} for t, rs in d1024_recipes().items()}


def pool_e(target: str) -> list[str]:
    abt = atoms_by_target()
    other = set().union(*(s for t, s in abt.items() if t != target))
    return sorted(set(pool_for(target, "c")) & other)


@lru_cache(maxsize=1)
def periodic_analogs() -> dict[str, set]:
    """normalized MP analog -> set of source atoms it came from (one-element same-group swap, one period up/down)."""
    import warnings
    from pymatgen.core import Composition, Element
    sources = sorted(set().union(*atoms_by_target().values()))
    mp = _formula_elements()
    # (group, row) -> symbol, natural elements only
    gr = {}
    for z in range(1, 104):
        e = Element.from_Z(z)
        try:
            gr.setdefault((e.group, e.row), e.symbol)
        except Exception:
            pass
    out: dict[str, set] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in sources:
            try:
                comp = Composition(s)
            except Exception:
                continue
            for el in comp.elements:
                for dr in (-1, 1):
                    nb = gr.get((el.group, el.row + dr))
                    if nb is None or nb == el.symbol:
                        continue
                    amts = {}
                    for e2, a in comp.items():
                        k = nb if e2.symbol == el.symbol else e2.symbol
                        amts[k] = amts.get(k, 0) + a
                    try:
                        f = Composition(amts).formula.replace(" ", "")
                        n = norm(f)
                    except Exception:
                        continue
                    if n in mp:
                        out.setdefault(n, set()).add(s)
    return out


def pool_f(target: str) -> list[str]:
    c = set(pool_for(target, "c"))
    return sorted(c & set(periodic_analogs()))
