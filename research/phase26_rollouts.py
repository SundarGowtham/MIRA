#!/usr/bin/env python
"""
research/phase26_rollouts.py -- Phase 26: what RL did on the compounds it trained on
(docs/phases/PHASE26_PREREG.md). CPU only: no training, no sampling, no GPU.

  stage0   counts per run (rollouts, compounds, visits per compound, parse rate, compounds with
           >= 4 visits) and the gate (>= 4,000 training rollouts and >= 60 compounds with >= 4 visits).
           Writes results/phase26/stage0.json. Computes no prediction.

The predictions (P-26-1, P-26-2) are not implemented here until the prereg is committed.

Training rollout = a generations.jsonl row whose target is in data/rl_run3/rl3_train.jsonl. The
probe-evaluation rows (30 fixed probe targets x 2, logged at steps 50, 100, ..., 300) are not
training targets and are excluded by that rule; the script asserts every step has exactly 16
training rows (2 visits of 8, contiguous, one target each).

Usage (tmux, project venv): PYTHONPATH=. PYTHONHASHSEED=0 python research/phase26_rollouts.py stage0
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "research"))

OUT_DIR = REPO_ROOT / "results" / "phase26"
PREREG_PATH = REPO_ROOT / "docs" / "phases" / "PHASE26_PREREG.md"
TRAIN_PATH = REPO_ROOT / "data" / "rl_run3" / "rl3_train.jsonl"
RUNS = {  # label -> (run dir, reward, init, primary)
    "phase12_beta0": ("runs/gdpo-qlora-gdpo-phase12-rssft-beta0", "checker", "old RS-SFT", False),
    "E1": ("runs/gdpo-qlora-gdpo-e1-ranker-rssft", "ranker", "old RS-SFT", False),
    "E1_full": ("runs/gdpo-qlora-gdpo-e1-ranker-rssft-full", "ranker", "clean RS-SFT", True),
    "22C1": ("runs/gdpo-qlora-gdpo-e1-novelty-rssft-full", "ranker + novelty bonus", "clean RS-SFT", True),
}
GEN = 8
N_STEPS = 300  # training steps 0..299 (the step-300 checkpoint); later steps reported separately
GATE_ROLLOUTS = 4000
GATE_COMPOUNDS = 60
MIN_VISITS = 4
NTFY_TOPIC = "mira-g5x7k2-status"


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def provenance() -> dict:
    log = _git("log", "-1", "--format=%H", "--", str(PREREG_PATH.relative_to(REPO_ROOT)))
    return {"prereg_commit": log or None,
            "prereg_committed": bool(log),
            "prereg_blob_sha_worktree": _git("hash-object", str(PREREG_PATH)),
            "repo_head_at_run": _git("rev-parse", "HEAD"),
            "worktree_dirty": bool(_git("status", "--porcelain"))}


def write_json(name: str, obj: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing results file {path}")
    path.write_text(json.dumps(obj, indent=1, default=str))
    return path


def notify(msg: str) -> None:
    try:
        subprocess.run(["curl", "-s", "-m", "10", "-d", msg, f"https://ntfy.sh/{NTFY_TOPIC}"],
                       capture_output=True, timeout=15)
    except Exception:
        pass
    print(f"[ntfy] {msg}", flush=True)


def train_targets() -> set:
    out = set()
    for line in TRAIN_PATH.open():
        r = json.loads(line)
        out.add(r.get("target") or r.get("formula"))
    return out


def _parse(args):
    completion, target = args
    from core.reward import parse_completion
    from support_growth_by_checkpoint import precset_of
    try:
        rs = precset_of(parse_completion(completion, target))
        return list(rs) if rs else None
    except Exception:
        return None


def load_run(run_dir: str, train: set) -> dict:
    rows = [json.loads(line) for line in (REPO_ROOT / run_dir / "generations.jsonl").open()]
    by_step = defaultdict(list)
    n_probe = 0
    for r in rows:
        if r["target"] in train:
            by_step[r["step"]].append(r)
        else:
            n_probe += 1
    steps = sorted(by_step)
    visits = []  # (step, visit index in step, target, [rows])
    bad_steps = {}
    for s in steps:
        b = by_step[s]
        if len(b) != 2 * GEN:
            bad_steps[s] = len(b)
            continue
        for k in range(2):
            g = b[k * GEN:(k + 1) * GEN]
            assert len({x["target"] for x in g}) == 1, f"{run_dir} step {s}: mixed targets in a visit"
            visits.append({"step": s, "k": k, "target": g[0]["target"], "rows": g})
    return {"n_rows_total": len(rows), "n_probe_rows": n_probe, "steps": steps, "bad_steps": bad_steps,
            "visits": visits}


def stage0():
    prov = provenance()
    train = train_targets()
    out = {**prov, "block": "26 Stage 0", "n_train_compounds_in_file": len(train), "runs": {}}
    for label, (run_dir, reward, init, primary) in RUNS.items():
        path = REPO_ROOT / run_dir / "generations.jsonl"
        if not path.exists():
            raise SystemExit(f"{label}: {path} missing; stop (do not regenerate)")
        d = load_run(run_dir, train)
        vis = [v for v in d["visits"] if v["step"] < N_STEPS]
        late = [v for v in d["visits"] if v["step"] >= N_STEPS]
        jobs = [(r["completion"], r["target"]) for v in vis for r in v["rows"]]
        with ProcessPoolExecutor(16) as ex:
            parsed = list(ex.map(_parse, jobs, chunksize=64))
        n_roll = len(jobs)
        vpc = Counter(v["target"] for v in vis)
        recipes = Counter(tuple(p) for p in parsed if p)
        entry = {"run_dir": run_dir, "reward": reward, "init": init, "primary": primary,
                 "rows_in_file": d["n_rows_total"], "probe_rows_excluded": d["n_probe_rows"],
                 "training_steps_found": [min(d["steps"]), max(d["steps"])] if d["steps"] else None,
                 "steps_without_16_training_rows": d["bad_steps"],
                 "rollouts_steps_0_299": n_roll, "visits_steps_0_299": len(vis),
                 "rollouts_after_step_300": sum(len(v["rows"]) for v in late),
                 "steps_after_300": [min(v["step"] for v in late), max(v["step"] for v in late)] if late else None,
                 "compounds": len(vpc), "visits_per_compound_mean": len(vis) / max(1, len(vpc)),
                 "visits_per_compound_hist": dict(sorted(Counter(vpc.values()).items())),
                 "compounds_ge4_visits": sum(1 for n in vpc.values() if n >= MIN_VISITS),
                 "parse_rate": sum(1 for p in parsed if p) / max(1, n_roll),
                 "distinct_recipes": len(recipes)}
        entry["gate_pass"] = bool(n_roll >= GATE_ROLLOUTS and entry["compounds_ge4_visits"] >= GATE_COMPOUNDS)
        out["runs"][label] = entry
        print(label, json.dumps({k: v for k, v in entry.items() if k != "visits_per_compound_hist"}), flush=True)
    out["gate"] = {k: v["gate_pass"] for k, v in out["runs"].items()}
    out["definitions"] = ("training rollout = row whose target is in rl3_train.jsonl; visit = 8 contiguous rows of one "
                          "target within a step; steps 0..299 counted (the step-300 checkpoint), later steps reported "
                          "separately; parse = precset_of(parse_completion) non-empty; gate >= 4,000 rollouts and "
                          ">= 60 compounds with >= 4 visits")
    p = write_json("stage0.json", out)
    print("wrote", p)
    notify("MIRA phase26 Stage 0: " + ", ".join(f"{k} {v['rollouts_steps_0_299']} roll/{v['compounds_ge4_visits']} cpd>=4 "
                                                 f"gate={'PASS' if v['gate_pass'] else 'FAIL'}"
                                                 for k, v in out["runs"].items()))


# ====================================================================== predictions
# Choices the prereg leaves open, fixed after the prereg commit (tagged [E] in the output):
#   E-a  steps 0..299 only (Phase 12's steps 300-333 are after the step-300 checkpoint)
#   E-b  P-26-1 / P-26-2 / measurement 1 use the compounds with >= 4 visits (the gate's set)
#   E-c  first half = first floor(n/2) visits, second half = the rest (odd n: the extra visit is second)
#   E-d  unparsed answers are dropped from every recipe count and share denominator
#   E-e  22C-1's novelty channel is replayed from core/novelty.py's rule (1/sqrt(1+N), N = earlier
#        steps' count of the recipe for the compound; 0 unless all five ranker gates pass and it parses)
#   E-f  every rebuilt advantage is checked against TRL's logged advantages in runs/<run>/completions/*.parquet
#   E-g  recipes counted as distinct recipes per compound (P-26-1); y's share denominator is the half's
#        parsed answers + 0.5 x the compound's distinct recipes (constant within compound, absorbed by the
#        compound fixed effect, so the slope does not depend on it)
N_SHUF = 10000
N_BOOT_26 = 10000
SEED_26 = 20261223
NOVELTY_GATES = ("balances", "precursors_exist", "charge_neutral", "format_ok", "temperature_physical")


def _nanstd(x, axis):
    import numpy as np
    n = np.sum(~np.isnan(x), axis=axis, keepdims=True)
    m = np.nanmean(x, axis=axis, keepdims=True)
    v = np.nansum((x - m) ** 2, axis=axis, keepdims=True) / np.maximum(n - 1, 1)
    return np.sqrt(v)  # Bessel-corrected, as trl.trainer.utils.nanstd


def reward_matrix(batch, scorer, novelty_vals=None):
    import numpy as np
    from validator import SynthesisValidator
    if scorer == "checker":
        from core.reward import RUN3_CHECKS as CHECKS
    else:
        from core.ranker import OBJECTIVE_NAMES as CHECKS
    vals = []
    for i, r in enumerate(batch):
        bd = r["breakdown"]
        if scorer == "checker":
            fmt = 0.0 if bd is None else 1.0
            ch = []
            for c in CHECKS:
                if bd is None or bd.get(f"{c}_gradeability") in SynthesisValidator.SENTINEL_TAGS:
                    ch.append(np.nan)
                else:
                    v = bd.get(c)
                    ch.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan)
        else:
            fmt = 0.0 if (bd is None or not bd.get("gate_format_ok")) else 1.0
            ch = []
            for c in CHECKS:
                v = None if bd is None else bd.get(c)
                ch.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan)
        row = [fmt] + ch
        if novelty_vals is not None:
            row.append(novelty_vals[i])
        vals.append(row)
    w = [0.2] + [1.0] * len(CHECKS) + ([1.0] if novelty_vals is not None else [])
    return np.array(vals, float), np.array(w, float)


def advantages(R, w):
    """TRL 1.8.0 GDPO normalize_then_sum, as research/phase19_block0_inventory.py::rl_groups."""
    import numpy as np
    unscorable = np.isnan(R).all(1)
    g = R.reshape(-1, GEN, R.shape[1])
    with np.errstate(all="ignore"):
        rk = ((g - np.nanmean(g, 1, keepdims=True)) / (_nanstd(g, 1) + 1e-4)).reshape(-1, R.shape[1])
    rew = np.nansum(rk * w[None, :], 1)
    rew[unscorable] = np.nan
    with np.errstate(all="ignore"):
        adv = (rew - np.nanmean(rew)) / (_nanstd(rew[:, None], 0)[0, 0] + 1e-4)
    return np.nan_to_num(adv, nan=0.0)


def build_run(label, train):
    """-> visits (chronological) with per-answer recipe and rebuilt advantage; parquet check."""
    import glob

    import numpy as np
    import pandas as pd
    run_dir, reward, _, _ = RUNS[label]
    scorer = "checker" if reward == "checker" else "ranker"
    d = load_run(run_dir, train)
    vis = [v for v in d["visits"] if v["step"] < N_STEPS]
    jobs = [(r["completion"], r["target"]) for v in vis for r in v["rows"]]
    with ProcessPoolExecutor(16) as ex:
        parsed = list(ex.map(_parse, jobs, chunksize=64))
    i = 0
    for v in vis:
        v["recipes"] = [tuple(p) if p else None for p in parsed[i:i + GEN]]
        i += GEN
    by_step = defaultdict(list)
    for v in vis:
        by_step[v["step"]].append(v)
    counts = defaultdict(lambda: defaultdict(int))
    nov_log = {}
    for s in sorted(by_step):
        vs = sorted(by_step[s], key=lambda v: v["k"])
        batch = [r for v in vs for r in v["rows"]]
        recs = [rc for v in vs for rc in v["recipes"]]
        nov = None
        if label == "22C1":
            nov, pend = [], []
            for r, rc in zip(batch, recs):
                bd = r["breakdown"] or {}
                ok = rc is not None and all(bd.get(f"gate_{g}") is True for g in NOVELTY_GATES)
                if ok:
                    nov.append(1.0 / np.sqrt(1.0 + counts[r["target"]].get(rc, 0)))
                    pend.append((r["target"], rc))
                else:
                    nov.append(0.0)
            for t, rc in pend:
                counts[t][rc] += 1
            nov_log[s] = nov
        R, w = reward_matrix(batch, scorer, nov)
        adv = advantages(R, w)
        for j, v in enumerate(vs):
            v["adv"] = adv[j * GEN:(j + 1) * GEN].tolist()
            if nov is not None:
                v["novelty"] = nov[j * GEN:(j + 1) * GEN]
    # check against TRL's logged advantages
    key = {}
    for v in vis:
        for j, r in enumerate(v["rows"]):
            key[(v["step"], r["completion"])] = (v["adv"][j], v.get("novelty", [None] * GEN)[j])
    diffs, ndiffs, n_match, n_log = [], [], 0, 0
    for f in sorted(glob.glob(str(REPO_ROOT / run_dir / "completions" / "*.parquet"))):
        df = pd.read_parquet(f)
        for _, row in df.iterrows():
            st = int(row["step"])
            # TRL logs at global_step after the update; the generations dump labels the batch by the step it trained
            for cand in (st, st - 1):
                if (cand, row["completion"]) in key:
                    a, nv = key[(cand, row["completion"])]
                    diffs.append(abs(a - float(row["advantage"])))
                    if nv is not None and "check_novelty" in row:
                        ndiffs.append(abs(nv - float(row["check_novelty"])))
                    n_match += 1
                    break
            n_log += 1
    check = {"n_logged_rows": n_log, "n_matched": n_match,
             "max_abs_adv_diff": float(max(diffs)) if diffs else None,
             "median_abs_adv_diff": float(np.median(diffs)) if diffs else None,
             "n_adv_diff_gt_1e-3": int(sum(x > 1e-3 for x in diffs)),
             "max_abs_novelty_diff": float(max(ndiffs)) if ndiffs else None}
    return vis, check


def compounds_of(vis, min_visits):
    by_c = defaultdict(list)
    for v in vis:
        by_c[v["target"]].append(v)
    return {t: vs for t, vs in by_c.items() if len(vs) >= min_visits}


def stat_new(vs):
    h = len(vs) // 2
    first = {r for v in vs[:h] for r in v["recipes"] if r}
    second = {r for v in vs[h:] for r in v["recipes"] if r}
    return len(second - first)


def slope_parts(vs):
    import numpy as np
    h = len(vs) // 2
    F = [(r, a) for v in vs[:h] for r, a in zip(v["recipes"], v["adv"]) if r]
    S = [r for v in vs[h:] for r in v["recipes"] if r]
    if not F:
        return 0.0, 0.0, 0
    K = len({r for v in vs for r in v["recipes"] if r})
    nF, nS, advs = Counter(r for r, _ in F), Counter(S), defaultdict(list)
    for r, a in F:
        advs[r].append(a)
    rs = sorted(nF)
    x = np.array([np.mean(advs[r]) for r in rs])
    y = np.array([np.log((nS[r] + 0.5) / (len(S) + 0.5 * K)) - np.log((nF[r] + 0.5) / (len(F) + 0.5 * K)) for r in rs])
    xc, yc = x - x.mean(), y - y.mean()
    return float(xc @ yc), float(xc @ xc), len(rs)


def newcomer_parts(vs):
    seen, num, den, n_new = set(), 0, 0, 0
    for j, v in enumerate(vs):
        here = [r for r in v["recipes"] if r]
        if j >= 1 and j < len(vs) - 1:
            for r in sorted(set(here) - seen):
                later = [x for w in vs[j + 1:] for x in w["recipes"] if x]
                num += sum(1 for x in later if x == r)
                den += len(later)
                n_new += 1
        seen |= set(here)
    return num, den, n_new


def analyse(label, vis, check):
    import numpy as np
    comp = compounds_of(vis, MIN_VISITS)
    names = sorted(comp)
    rng = np.random.default_rng(SEED_26)
    # observed
    obs_new = {t: stat_new(comp[t]) for t in names}
    A_obs = np.array([slope_parts(comp[t])[0] for t in names])
    B_obs = np.array([slope_parts(comp[t])[1] for t in names])
    n_pts = sum(slope_parts(comp[t])[2] for t in names)
    nc = [newcomer_parts(comp[t]) for t in names]
    obs_nc = sum(a for a, _, _ in nc) / max(1, sum(b for _, b, _ in nc))
    # shuffles (same permutations for every statistic)
    sh_new = np.zeros(N_SHUF)
    A_sh = np.zeros((N_SHUF, len(names)))
    B_sh = np.zeros((N_SHUF, len(names)))
    sh_nc = np.zeros(N_SHUF)
    for s in range(N_SHUF):
        tot, num, den = 0, 0, 0
        for c, t in enumerate(names):
            vs = comp[t]
            p = rng.permutation(len(vs))
            ws = [vs[i] for i in p]
            tot += stat_new(ws)
            a, b, _ = slope_parts(ws)
            A_sh[s, c], B_sh[s, c] = a, b
            x, y, _ = newcomer_parts(ws)
            num += x
            den += y
        sh_new[s] = tot
        sh_nc[s] = num / max(1, den)
    obs_sum = int(sum(obs_new.values()))
    q975 = float(np.quantile(sh_new, 0.975))
    slope_obs = float(A_obs.sum() / B_obs.sum())
    slope_sh = A_sh.sum(1) / B_sh.sum(1)
    # cluster bootstrap over compounds: observed slope, and observed minus shuffled mean
    idx = np.random.default_rng(SEED_26 + 1).integers(0, len(names), size=(N_BOOT_26, len(names)))
    W = np.zeros((N_BOOT_26, len(names)))
    for b in range(N_BOOT_26):
        np.add.at(W[b], idx[b], 1)
    sl_b = (W @ A_obs) / (W @ B_obs)
    diff_b = np.zeros(N_BOOT_26)
    for lo in range(0, N_BOOT_26, 500):
        Wc = W[lo:lo + 500]
        diff_b[lo:lo + 500] = sl_b[lo:lo + 500] - np.mean((Wc @ A_sh.T) / (Wc @ B_sh.T), 1)
    diff = slope_obs - float(slope_sh.mean())
    ci = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]  # noqa: E731
    # measurement 2: new recipes by third of training (all compounds)
    seen, thirds = defaultdict(set), {}
    for lo, hi, name in ((0, 100, "steps 0-99"), (100, 200, "steps 100-199"), (200, 300, "steps 200-299")):
        new_pairs, n_ans, n_vis = 0, 0, 0
        for v in vis:
            if not lo <= v["step"] < hi:
                continue
            n_vis += 1
            for r in v["recipes"]:
                if r is None:
                    continue
                n_ans += 1
                if r not in seen[v["target"]]:
                    seen[v["target"]].add(r)
                    new_pairs += 1
        thirds[name] = {"new_distinct_recipes": new_pairs, "parsed_answers": n_ans, "visits": n_vis,
                        "new_per_visit": new_pairs / max(1, n_vis), "new_per_parsed_answer": new_pairs / max(1, n_ans)}
    return {
        "advantage_check_vs_trl_parquet": check,
        "n_compounds": len(names), "n_visits": sum(len(comp[t]) for t in names),
        "P_26_1": {"observed_sum_new_in_second_half": obs_sum, "null_mean": float(sh_new.mean()),
                   "null_q025": float(np.quantile(sh_new, 0.025)), "null_q975": q975,
                   "p_upper": float((sh_new >= obs_sum).mean()), "p_lower": float((sh_new <= obs_sum).mean()),
                   "holds": bool(obs_sum <= q975), "per_compound": obs_new},
        "P_26_2": {"n_points": n_pts, "slope_observed": slope_obs, "slope_observed_ci95": ci(sl_b),
                   "slope_shuffled_mean": float(slope_sh.mean()), "slope_shuffled_q025_q975": ci(slope_sh),
                   "observed_minus_shuffled": diff, "observed_minus_shuffled_ci95": ci(diff_b),
                   "p_shuffle_ge_observed": float((slope_sh >= slope_obs).mean()),
                   "holds": bool(diff > 0 and float(np.quantile(diff_b, 0.025)) > 0)},
        "M1_newcomers": {"n_newcomers": int(sum(n for _, _, n in nc)), "share_in_later_visits": obs_nc,
                         "shuffle_mean": float(sh_nc.mean()), "shuffle_q025_q975": ci(sh_nc),
                         "p_shuffle_ge_observed": float((sh_nc >= obs_nc).mean())},
        "M2_new_by_third": thirds,
    }


def predict():
    prov = provenance()
    if not prov["prereg_committed"]:
        raise SystemExit("prereg not committed; stop")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PREREG_PATH)], cwd=REPO_ROOT).returncode:
        raise SystemExit("prereg differs from the committed version; stop")
    train = train_targets()
    out = {**prov, "block": "26 predictions",
           "post_prereg_choices_E": {
               "E-a": "steps 0-299 only (Phase 12's steps 300-333 not used)",
               "E-b": "P-26-1, P-26-2 and measurement 1 use the compounds with >= 4 visits",
               "E-c": "first half = first floor(n/2) visits; odd n puts the extra visit in the second half",
               "E-d": "unparsed answers dropped from every count and share denominator",
               "E-e": "22C-1 novelty channel replayed from core/novelty.py's rule",
               "E-f": "rebuilt advantages checked against TRL's logged advantages (completions/*.parquet)",
               "E-g": "P-26-1 counts distinct recipes; y's share denominator constant within compound"},
           "seed": SEED_26, "n_shuffles": N_SHUF, "n_boot": N_BOOT_26, "runs": {}}
    for label in ("E1_full", "22C1", "phase12_beta0", "E1"):
        vis, check = build_run(label, train)
        print(label, "advantage check", json.dumps(check), flush=True)
        res = analyse(label, vis, check)
        res["primary"] = RUNS[label][3]
        out["runs"][label] = res
        print(label, json.dumps({k: (v if k not in ("P_26_1",) else {kk: vv for kk, vv in v.items() if kk != "per_compound"})
                                 for k, v in res.items()}), flush=True)
    prim = [out["runs"][k] for k in ("E1_full", "22C1")]
    out["verdicts"] = {"P_26_1_holds": all(r["P_26_1"]["holds"] for r in prim),
                       "P_26_2_holds": all(r["P_26_2"]["holds"] for r in prim)}
    p = write_json("p26.json", out)
    print("wrote", p, json.dumps(out["verdicts"]))
    notify(f"MIRA phase26: P-26-1 {'HOLDS' if out['verdicts']['P_26_1_holds'] else 'FAILS'}, "
           f"P-26-2 {'HOLDS' if out['verdicts']['P_26_2_holds'] else 'FAILS'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stage0":
        stage0()
    elif cmd == "predict":
        predict()
    else:
        raise SystemExit("usage: phase26_rollouts.py stage0|predict")
