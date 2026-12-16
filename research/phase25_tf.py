#!/usr/bin/env python
"""
research/phase25_tf.py -- Phase 25A (hidden ranking) and 25B (said, not
answered), teacher-forced log-probabilities on Base Qwen3-8B, bf16, forward
passes only (docs/phases/PHASE25_PREREG.md, commit 1fd47fc).

  --block a   -> results/phase25/p25a.json
  --block b   -> results/phase25/p25b.json

Scored span = formula + '",' ; the full string is tokenized once and the
script asserts the span starts and ends on token boundaries (prereg 25A).
Primary = summed log-prob of the span tokens; secondary = per-token mean.

Usage (tmux, mira-vllm env): PYTHONPATH=. python research/phase25_tf.py --block a
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research.phase22_prompts import TASK_PROMPT  # noqa: E402
from research.phase25_common import (D1024, N_BOOT, SEED, astral, blocked_17, control_17, d1024_recipes,  # noqa: E402
                                     display_formula, norm, notify, pool_for, provenance, write_json)

BASE_MODEL = "Qwen/Qwen3-8B"
EMPTY_THINK = "<think>\n\n</think>\n\n"
HEADER = '{\n  "precursors": [\n    '
ITEM = '{"formula": "%s", "amount": 1.0},\n    '
OPEN = '{"formula": "'
END = '",'
CHON = {"C", "H", "O", "N"}


class TF:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        self.n_boundary_fail = 0

    def rendered(self, target: str) -> str:
        r = self.tok.apply_chat_template([{"role": "user", "content": TASK_PROMPT(target)}], tokenize=False,
                                         add_generation_prompt=True)
        r2 = self.tok.apply_chat_template([{"role": "user", "content": TASK_PROMPT(target)}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
        assert r2 == r + EMPTY_THINK
        return r

    def encode(self, prefix: str, cont: str):
        full = prefix + cont
        enc = self.tok(full, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        a, b = len(prefix), len(full)
        span = [i for i, (s, e) in enumerate(offs) if s >= a and e > s]
        ok = (span and offs[span[0]][0] == a and offs[span[-1]][1] == b
              and all(e <= a for s, e in offs[:span[0]]))
        if not ok:
            self.n_boundary_fail += 1
            raise AssertionError(f"span not on token boundaries: {cont!r}")
        return ids, span

    @torch.no_grad()
    def score_many(self, prefix: str, conts: list[str], bs: int = 16) -> list[dict]:
        """Score each continuation after the same prefix (padded batches)."""
        encs = [self.encode(prefix, c) for c in conts]
        out = [None] * len(conts)
        order = sorted(range(len(conts)), key=lambda i: len(encs[i][0]))
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            L = max(len(encs[i][0]) for i in idx)
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x = encs[i][0]
                ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
            ids, att = ids.cuda(), att.cuda()
            h = self.model.model(input_ids=ids, attention_mask=att).last_hidden_state
            for r, i in enumerate(idx):
                x, span = encs[i]
                pos = torch.tensor([p - 1 for p in span], device=h.device)
                lp = torch.log_softmax(self.model.lm_head(h[r, pos]).float(), dim=-1)
                tgt = torch.tensor([x[p] for p in span], device=h.device)
                v = lp.gather(1, tgt[:, None])[:, 0].tolist()
                out[i] = {"sum": float(sum(v)), "mean": float(sum(v) / len(v)), "n_tok": len(v)}
        return out


def pct(scores: dict, x: str, key: str) -> float:
    sx = scores[x][key]
    others = [v[key] for y, v in scores.items() if y != x]
    return (sum(s < sx for s in others) + 0.5 * sum(s == sx for s in others)) / len(others)


def boot_median(vals, seed=SEED, n=N_BOOT):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    meds = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    return {"median": float(np.median(v)), "ci95": [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
            "n": len(v)}


# ------------------------------------------------------------------ 25A
def score_pool(tf: TF, target: str, written: list[str], extra: list[str]) -> tuple[dict, dict]:
    """Return ({norm: score}, {norm: shown string}) for target's arm (c) pool minus written atoms, plus extras."""
    wn = {norm(w) for w in written}
    cand = {n: display_formula(n) for n in pool_for(target, "c") if n not in wn}
    flagged = {}
    for e in extra:
        ne = norm(e)
        if ne not in cand and ne not in wn:
            cand[ne] = e
            flagged[ne] = "not in arm (c) pool; scored anyway"
    prefix = tf.rendered(target) + EMPTY_THINK + HEADER + "".join(ITEM % w for w in written) + OPEN
    keys = sorted(cand)
    res = tf.score_many(prefix, [cand[k] + END for k in keys])
    return {k: r for k, r in zip(keys, res)}, {"shown": cand, "flagged": flagged}


def slot_alternative(target: str, missing: str, others: list[str]) -> tuple[str | None, int]:
    from pymatgen.core import Composition
    need = {e.symbol for e in Composition(missing).elements} - CHON
    on = {norm(o) for o in others}
    cnt = collections.Counter(a for r in d1024_recipes()[target] for a in set(r))
    best = None
    for a, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        if a in on or a == missing:
            continue
        try:
            els = {e.symbol for e in Composition(a).elements}
        except Exception:
            continue
        if els & need:
            best = (a, c)
            break
    return best if best else (None, 0)


def block_a(tf: TF, prov: dict):
    A = astral()
    blocked = blocked_17()
    out_b, out_c = {}, {}
    for t, miss in blocked.items():
        pred = A[t]["predicted"]
        others = [p for p in pred if norm(p) != miss]
        assert len(others) == len(pred) - 1, (t, pred, miss)
        alt, alt_n = slot_alternative(t, miss, others)
        s1, m1 = score_pool(tf, t, [], [miss])
        s2, m2 = score_pool(tf, t, others, [miss] + ([display_formula(alt)] if alt else []))
        row = {"missing_atom": miss, "others_written": others, "pool_size_i": len(s1), "pool_size_ii": len(s2),
               "flagged": {**m1["flagged"], **m2["flagged"]}}
        for v, s in (("i", s1), ("ii", s2)):
            row[f"pct_{v}_sum"] = pct(s, miss, "sum")
            row[f"pct_{v}_mean"] = pct(s, miss, "mean")
            row[f"logp_{v}_sum"] = s[miss]["sum"]
            row[f"top5_{v}"] = [(k, round(s[k]["sum"], 3)) for k in sorted(s, key=lambda k: -s[k]["sum"])[:5]]
        if alt:
            row["slot_alternative"] = {"atom": alt, "d1024_count": alt_n, "logp_ii_sum": s2[alt]["sum"],
                                       "log_odds_ii_sum": s2[miss]["sum"] - s2[alt]["sum"]}
        out_b[t] = row
        print(f"{t:16s} {miss:8s} pct(ii)={row['pct_ii_sum']:.3f} pct(i)={row['pct_i_sum']:.3f} "
              f"alt={alt} lo={row.get('slot_alternative', {}).get('log_odds_ii_sum')}", flush=True)
    for t in control_17():
        pred = A[t]["predicted"]
        s1, m1 = score_pool(tf, t, [], pred)
        row = {"astral_set": pred, "per_precursor": {}, "flagged": dict(m1["flagged"])}
        for p in pred:
            np_ = norm(p)
            others = [q for q in pred if q != p]
            s2, m2 = score_pool(tf, t, others, [p])
            row["flagged"].update(m2["flagged"])
            row["per_precursor"][p] = {"pct_i_sum": pct(s1, np_, "sum"), "pct_ii_sum": pct(s2, np_, "sum"),
                                       "pct_i_mean": pct(s1, np_, "mean"), "pct_ii_mean": pct(s2, np_, "mean")}
        for k in ("pct_i_sum", "pct_ii_sum", "pct_i_mean", "pct_ii_mean"):
            row[k] = statistics.median(v[k] for v in row["per_precursor"].values())
        out_c[t] = row
        print(f"control {t:16s} pct(ii)={row['pct_ii_sum']:.3f} pct(i)={row['pct_i_sum']:.3f}", flush=True)
    p1 = boot_median([r["pct_ii_sum"] for r in out_b.values()])
    p2 = boot_median([r["pct_ii_sum"] for r in out_c.values()])
    fam = collections.defaultdict(list)
    for r in out_b.values():
        fam[r["missing_atom"]].append(r["pct_ii_sum"])
    meas = {"blocked_variant_i_sum": boot_median([r["pct_i_sum"] for r in out_b.values()]),
            "blocked_variant_ii_mean": boot_median([r["pct_ii_mean"] for r in out_b.values()]),
            "blocked_variant_i_mean": boot_median([r["pct_i_mean"] for r in out_b.values()]),
            "control_variant_i_sum": boot_median([r["pct_i_sum"] for r in out_c.values()]),
            "per_atom_family_median_ii_sum": {k: statistics.median(v) for k, v in fam.items()},
            "per_atom_family_n": {k: len(v) for k, v in fam.items()},
            "log_odds_vs_slot_alternative_median": statistics.median(
                r["slot_alternative"]["log_odds_ii_sum"] for r in out_b.values() if "slot_alternative" in r)}
    res = {**prov, "block": "25A",
           "P_25A_1": {"statement": "Median percentile of the missing atom in variant (ii), summed log-prob, across "
                                    "the 17 blocked targets >= 0.80.", **p1, "holds": p1["median"] >= 0.80},
           "P_25A_2": {"statement": "Median control percentile, variant (ii), summed log-prob, across the 17 "
                                    "control targets >= 0.90.", **p2, "holds": p2["median"] >= 0.90},
           "measurements": meas, "blocked": out_b, "controls": out_c,
           "boundary_assert_failures": tf.n_boundary_fail,
           "definitions": "prereg 25A; percentile = (#lower + 0.5 #ties)/(|P|-1), 1.0 = top"}
    path = write_json("p25a.json", res)
    print("wrote", path)
    notify(f"MIRA phase25 25A: P-25A-1 median {p1['median']:.3f} ({'HOLDS' if p1['median'] >= 0.8 else 'FAILS'}); "
           f"P-25A-2 control {p2['median']:.3f} ({'HOLDS' if p2['median'] >= 0.9 else 'FAILS'})")


# ------------------------------------------------------------------ 25B
def k_slot(completion: str):
    """-> (char index just after the K slot formula's opening quote, written formula) or (None, reason)."""
    import re
    from pymatgen.core import Composition
    if "</think>" not in completion:
        return None, "no </think>"
    cut = completion.index("</think>") + len("</think>")
    ans = completion[cut:]
    i, j = ans.find("{"), ans.rfind("}")
    if i < 0 or j <= i:
        return None, "no JSON"
    try:
        obj = json.loads(ans[i:j + 1])
        precs = obj["precursors"]
        forms = [p["formula"] for p in precs]
    except Exception:
        return None, "JSON/precursors unparsable"
    k = None
    for n, f in enumerate(forms):
        try:
            if "K" in {e.symbol for e in Composition(f).elements}:
                k = n
                break
        except Exception:
            continue
    if k is None:
        return None, "no K precursor"
    ms = list(re.finditer(r'"formula"\s*:\s*"', ans))
    if len(ms) <= k:
        return None, "formula key not found"
    pos = ms[k].end()
    if not ans[pos:].startswith(forms[k] + '"'):
        return None, "formula text mismatch"
    return cut + pos, forms[k]


def block_b(tf: TF, prov: dict):
    rows = [json.loads(l) for l in open(D1024) if '"KNiPO4"' in l]
    rows = [r for r in rows if r["target"] == "KNiPO4"]
    assert len(rows) == 1024
    seeds = [r["seed"] for r in rows]
    assert seeds == sorted(seeds)
    mention = ["KPO3" in r["completion"].split("</think>", 1)[0] for r in rows]
    n_mention = sum(mention)
    excl = {"mention": collections.Counter(), "control": collections.Counter()}
    slots = []
    for r in rows:
        s = k_slot(r["completion"])
        slots.append(s)
    usable_m = [i for i in range(1024) if mention[i] and slots[i][0] is not None]
    for i in range(1024):
        if mention[i] and slots[i][0] is None:
            excl["mention"][slots[i][1]] += 1
    used = set()
    ctrl = []
    for i in usable_m:
        j = i
        for _ in range(1024):
            j = (j + 1) % 1024
            if not mention[j] and j not in used:
                if slots[j][0] is None:
                    continue
                used.add(j); ctrl.append(j)
                break
    for j in range(1024):
        if not mention[j] and slots[j][0] is None:
            excl["control"][slots[j][1]] += 1
    tpl = tf.rendered("KNiPO4")

    def score(i):
        pos, written = slots[i]
        prefix = tpl + rows[i]["completion"][:pos]
        conts = ["KPO3" + END] if written == "KPO3" else ["KPO3" + END, written + END]
        sc = tf.score_many(prefix, conts, bs=1)
        kp = sc[0]
        wr = sc[0] if written == "KPO3" else sc[1]
        return {"row": i, "seed": rows[i]["seed"], "written": written, "kpo3_sum": kp["sum"], "kpo3_mean": kp["mean"],
                "written_sum": wr["sum"], "written_mean": wr["mean"],
                "below": (kp["sum"] < wr["sum"]) if written != "KPO3" else False,
                "prefix_chars": len(prefix)}
    t0 = time.time()
    M = []
    for n, i in enumerate(usable_m):
        M.append(score(i))
        if n % 20 == 0:
            print(f"mention {n}/{len(usable_m)} {(time.time() - t0) / 60:.1f} min", flush=True)
    C = []
    for n, j in enumerate(ctrl):
        C.append(score(j))
        if n % 20 == 0:
            print(f"control {n}/{len(ctrl)} {(time.time() - t0) / 60:.1f} min", flush=True)
    rng = np.random.default_rng(SEED)
    m = np.array([x["kpo3_sum"] for x in M]); c = np.array([x["kpo3_sum"] for x in C])
    diff = float(np.median(m) - np.median(c))
    bd = [np.median(m[rng.integers(0, len(m), len(m))]) - np.median(c[rng.integers(0, len(c), len(c))])
          for _ in range(N_BOOT)]
    below = np.array([x["below"] for x in M], float)
    bb = [below[rng.integers(0, len(below), len(below))].mean() for _ in range(N_BOOT)]
    mm = np.array([x["kpo3_mean"] for x in M]); cm = np.array([x["kpo3_mean"] for x in C])
    h1 = diff >= 1.0
    h2 = float(below.mean()) >= 0.80
    res = {**prov, "block": "25B",
           "counts": {"knipo4_rows": 1024, "mention_rows": n_mention, "usable_mention": len(M),
                      "usable_controls": len(C), "excluded": {k: dict(v) for k, v in excl.items()},
                      "mention_k_slot_is_kpo3": sum(x["written"] == "KPO3" for x in M),
                      "control_k_slot_is_kpo3": sum(x["written"] == "KPO3" for x in C)},
           "P_25B_1": {"statement": "median log p(KPO3 at K slot | mention) - median (| no mention) >= 1 nat, AND "
                                    "KPO3 below the written K-slot formula in >= 80% of usable mention traces.",
                       "median_diff_nats": diff,
                       "median_diff_ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                       "median_mention": float(np.median(m)), "median_control": float(np.median(c)),
                       "share_below": float(below.mean()),
                       "share_below_ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))],
                       "half1_holds": h1, "half2_holds": h2, "holds": h1 and h2},
           "secondary_per_token_mean": {"median_mention": float(np.median(mm)), "median_control": float(np.median(cm)),
                                        "median_diff": float(np.median(mm) - np.median(cm))},
           "written_k_slot_counts": {"mention": dict(collections.Counter(x["written"] for x in M)),
                                     "control": dict(collections.Counter(x["written"] for x in C))},
           "mention_traces": M, "control_traces": C,
           "boundary_assert_failures": tf.n_boundary_fail, "definitions": "prereg 25B"}
    path = write_json("p25b.json", res)
    print(json.dumps({k: v for k, v in res["P_25B_1"].items()}, indent=1))
    print("wrote", path)
    notify(f"MIRA phase25 25B: median diff {diff:+.2f} nats, below {below.mean():.2f}; "
           f"P-25B-1 {'HOLDS' if h1 and h2 else 'FAILS'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True, choices=["a", "b"])
    a = ap.parse_args()
    prov = provenance()
    random.seed(SEED)
    tf = TF()
    (block_a if a.block == "a" else block_b)(tf, prov)


if __name__ == "__main__":
    main()
