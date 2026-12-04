"""MIRA argument engine.

Loads the argument object (mira_argument.json), and computes:
  1. credence field: how strongly the evidence supports each claim (differentiable)
  2. leverage: gradients of the paper's headline credence with respect to every
     judgment call (edge strength, dataset quality, bug severity, assumption risk)
  3. topology: revisit classes per question (circle / tight / shift / spiral),
     directed loops, Betti numbers, recurring bug classes, re-proposed experiments,
     reuse of known-confounded data, restated claims
  4. planner: swing of each planned experiment (how far its two possible
     outcomes would move the claims apart)
  5. trajectory: headline credence over time, recomputed with only the results
     and bugs known at each date
  6. a 3D embedding with meaningful axes, for the viewer
  7. the paper spine: a traversal of the claim tree into an outline

Usage: python engine.py path/to/mira_argument.json out_dir
Every number it prints is a function of the JSON; change a judgment call in the
JSON and rerun to see what moves.
"""
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date

import autograd.numpy as anp
from autograd import grad
import networkx as nx
import numpy as np

KAPPA = 2.0          # logit per unit of effective evidence
REF_UNITS = 200.0    # independent units at which a dataset counts as full size
NEG_VERDICTS = {"fail", "untestable", "withdrawn"}


# ---------------------------------------------------------------- loading
def load(path):
    with open(path) as f:
        obj = json.load(f)
    nodes = {n["id"]: n for n in obj["nodes"]}
    edges = obj["edges"]
    bad = [e for e in edges if e["s"] not in nodes or e["t"] not in nodes]
    if bad:
        raise ValueError(f"edges point to unknown nodes: {bad[:5]}")
    return obj, nodes, edges


def d(s):
    return date.fromisoformat(s) if s else None


class Arg:
    def __init__(self, path):
        self.obj, self.N, self.E = load(path)
        self.by_type = defaultdict(list)
        for n in self.N.values():
            self.by_type[n["type"]].append(n["id"])
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for i, e in enumerate(self.E):
            self.out[e["s"]].append(i)
            self.inn[e["t"]].append(i)
        # experiment -> results, questions, datasets, methods
        self.exp_of = {}
        self.x_q, self.x_d, self.x_m, self.x_r = (defaultdict(list) for _ in range(4))
        for e in self.E:
            if e["type"] == "yields":
                self.exp_of[e["t"]] = e["s"]; self.x_r[e["s"]].append(e["t"])
            elif e["type"] == "asks":
                self.x_q[e["s"]].append(e["t"])
            elif e["type"] == "uses":
                (self.x_d if self.N[e["t"]]["type"] == "dataset" else self.x_m)[e["s"]].append(e["t"])
        self.claims = self.by_type["claim"]
        self.headline = [c for c in self.claims if self.N[c].get("role") in ("thesis", "headline")]
        self.children = defaultdict(list)
        for e in self.E:
            if e["type"] == "requires":
                self.children[e["t"]].append(e["s"])
        self.assumes = defaultdict(list)
        for e in self.E:
            if e["type"] == "assumes":
                self.assumes[e["s"]].append(e["t"])
        # parameter vectors (the judgment calls)
        self.ev_edges = [i for i, e in enumerate(self.E) if e["type"] in ("supports", "attacks")]
        self.inv_edges = [i for i, e in enumerate(self.E) if e["type"] == "invalidates"]
        self.datasets = self.by_type["dataset"]
        self.assumptions = self.by_type["assumption"]
        self.taint_bugs = [b for b in self.by_type["bug"] if self.N[b].get("taints_dataset")]

    # ------------------------------------------------------------ parameters
    def theta0(self):
        return {
            "w": np.array([self.E[i].get("w", 0.5) for i in self.ev_edges], float),
            "q": np.array([self.N[D]["quality"] for D in self.datasets], float),
            "sev": np.array([self.E[i].get("sev", 0.5) for i in self.inv_edges], float),
            "risk": np.array([self.N[A].get("risk", 0.1) for A in self.assumptions], float),
            "taint": np.array([self.N[B].get("taint_severity", 0.5) for B in self.taint_bugs], float),
        }

    def node_date(self, nid):
        n = self.N[nid]
        if n.get("date"):
            return d(n["date"])
        if nid in self.exp_of:
            return d(self.N[self.exp_of[nid]].get("date"))
        return None

    # ------------------------------------------------------------ evidence
    def ds_scale(self, D):
        n = self.N[D]["n_units"]
        return min(1.3, max(0.2, math.log10(1 + n) / math.log10(1 + REF_UNITS)))

    def taint_factor(self, D, questions, th, upto=None):
        f = 1.0
        for k, B in enumerate(self.taint_bugs):
            if upto and d(self.N[B]["date"]) > upto:
                continue
            qs = self.N[B]["taints_dataset"].get(D, [])
            if any(q in qs for q in questions):
                f = f * (1.0 - th["taint"][k])
        return f

    def result_quality(self, src, th, upto=None):
        """Quality of the source node of an evidence edge (result or literature)."""
        if self.N[src]["type"] == "literature":
            return 1.0
        x = self.exp_of.get(src)
        ds = self.x_d.get(x, []) if x else []
        qs = self.x_q.get(x, []) if x else []
        if not ds:
            return 0.5
        vals = []
        for D in ds:
            k = self.datasets.index(D)
            vals.append(th["q"][k] * self.ds_scale(D) * self.taint_factor(D, qs, th, upto))
        return sum(vals) / len(vals)

    def validity(self, src, th, upto=None):
        v = 1.0
        for j, i in enumerate(self.inv_edges):
            e = self.E[i]
            if e["t"] == src:
                if upto and d(self.N[e["s"]]["date"]) > upto:
                    continue
                v = v * (1.0 - th["sev"][j])
        return v

    def credences(self, th, upto=None, extra=None):
        """Return dict claim -> probability. extra: list of (claim, signed effective weight)."""
        E_c = defaultdict(float)
        has_ev = defaultdict(bool)
        for j, i in enumerate(self.ev_edges):
            e = self.E[i]
            src = e["s"]
            if upto:
                nd = self.node_date(src)
                if self.N[src]["type"] != "literature" and (nd is None or nd > upto):
                    continue
            sign = 1.0 if e["type"] == "supports" else -1.0
            E_c[e["t"]] = E_c[e["t"]] + sign * th["w"][j] * self.result_quality(src, th, upto) * self.validity(src, th, upto)
            has_ev[e["t"]] = True
        for c, val in (extra or []):
            E_c[c] = E_c[c] + val
            has_ev[c] = True
        memo = {}

        def p(c):
            if c in memo:
                return memo[c]
            own = 1.0 / (1.0 + anp.exp(-KAPPA * E_c[c])) if (has_ev[c] or not self.children[c]) else 1.0
            out = own
            for ch in self.children[c]:
                out = out * p(ch)
            for A in self.assumes[c]:
                out = out * (1.0 - th["risk"][self.assumptions.index(A)])
            memo[c] = out
            return out

        return {c: p(c) for c in self.claims}


# ---------------------------------------------------------------- analyses
def leverage(arg, th):
    keys = ["w", "q", "sev", "risk", "taint"]
    shapes = [th[k].shape[0] for k in keys]

    def J(vec):
        parts, o = {}, 0
        for k, s in zip(keys, shapes):
            parts[k] = vec[o:o + s]; o += s
        cr = arg.credences(parts)
        return anp.sum(anp.array([cr[c] for c in arg.headline]))

    def Jroot(vec):
        parts, o = {}, 0
        for k, s in zip(keys, shapes):
            parts[k] = vec[o:o + s]; o += s
        return arg.credences(parts)["C_root"]

    vec = np.concatenate([th[k] for k in keys])
    g = grad(J)(vec)
    groot = grad(Jroot)(vec)
    out, o = [], 0
    for k, s in zip(keys, shapes):
        for j in range(s):
            if k == "w":
                e = arg.E[arg.ev_edges[j]]; name = f"{e['s']} -{e['type'][:3]}-> {e['t']}"; ref = [e["s"], e["t"]]
            elif k == "q":
                name = f"quality of {arg.datasets[j]}"; ref = [arg.datasets[j]]
            elif k == "sev":
                e = arg.E[arg.inv_edges[j]]; name = f"{e['s']} cracks {e['t']}"; ref = [e["s"], e["t"]]
            elif k == "risk":
                name = f"risk of {arg.assumptions[j]}"; ref = [arg.assumptions[j]]
            else:
                name = f"taint by {arg.taint_bugs[j]}"; ref = [arg.taint_bugs[j]]
            out.append({"param": k, "name": name, "ref": ref, "value": float(vec[o + j]),
                        "d_headline": float(g[o + j]), "d_root": float(groot[o + j])})
        o += s
    out.sort(key=lambda r: -abs(r["d_headline"]))
    return out


def exp_scale(arg, x, th):
    """Evidence scale of an experiment: log quality-weighted lab units + half log breadth."""
    qs = arg.x_q.get(x, [])
    lab = [D for D in arg.x_d.get(x, []) if arg.N[D]["lab_truth"]]
    if not lab:
        units = sum(arg.N[D]["n_units"] * arg.N[D]["quality"] for D in arg.x_d.get(x, []))
        return 0.3 * math.log10(1 + units)
    units = sum(arg.N[D]["n_units"] * th["q"][arg.datasets.index(D)] * arg.taint_factor(D, qs, th) for D in lab)
    chem = sum(arg.N[D]["n_chem"] for D in lab)
    return math.log10(1 + units) + 0.5 * math.log10(1 + chem)


def verdicts(arg, x, q=None):
    rs = arg.x_r.get(x, [])
    if q is not None:
        tagged = [r for r in rs if arg.N[r].get("q") == q]
        rs = tagged if tagged else [r for r in rs if not arg.N[r].get("q")]
    return [arg.N[r]["verdict"] for r in rs]


def repairs_of(arg, x):
    return [e["t"] for e in arg.E if e["type"] == "repairs" and e["s"] == x]


def unrepaired_cracks(arg):
    rep = {e["t"] for e in arg.E if e["type"] == "repairs" and arg.N[e["s"]].get("status") == "done"}
    out = []
    for B in arg.by_type["bug"]:
        if arg.N[B].get("resolution"):
            continue
        hits = [arg.E[i]["t"] for i in arg.inv_edges if arg.E[i]["s"] == B]
        taints = arg.N[B].get("taints_dataset")
        if (hits or taints) and B not in rep:
            out.append({"bug": B, "label": arg.N[B]["label"], "date": arg.N[B]["date"],
                        "cracks": hits, "taints": taints})
    return out


def verdict_class(vs):
    if not vs:
        return None
    if any(v == "pass" for v in vs) or any(v == "mixed" for v in vs):
        return "positive-or-mixed"
    if all(v in NEG_VERDICTS for v in vs):
        return "negative"
    return "finding"


def revisits(arg, th):
    """Classify every return to a question.

    first   : first time the question is asked
    spiral  : comes back with a new unit of analysis, or new data that is deeper (scale up)
    shift   : comes back with new data at about the same depth (sideways)
    repair  : comes back because a bug found since then cracked earlier results on this question
    tight   : same data, new method, and either a new kind of answer or a repeated non-negative one
    circle  : same data and either the same methods, or a new method that fails the same way again
    Planned steps are judged only against completed history (each on its own).
    For questions about lab truth (lab > 0.3) only lab-truth data counts as new data.
    """
    out = {}
    for q in arg.by_type["question"]:
        labq = arg.N[q].get("lab", 0) > 0.3
        xs = [x for x in arg.by_type["experiment"] if q in arg.x_q.get(x, [])
              and arg.N[x]["status"] in ("done", "running", "planned")]
        xs.sort(key=lambda x: (arg.N[x]["date"], x))
        if not xs:
            continue
        hist = []  # completed experiments so far: (x, ds, units, methods, scale, vclass, results)
        rows = []
        for x in xs:
            planned = arg.N[x]["status"] != "done"
            ds = {D for D in arg.x_d.get(x, []) if (arg.N[D]["lab_truth"] or not labq)}
            units = {arg.N[D]["unit"] for D in ds}
            ms = set(arg.x_m.get(x, []))
            sc = exp_scale(arg, x, th)
            vc = verdict_class(verdicts(arg, x, q))
            if not hist:
                cls = "first"
            else:
                seen_ds = set().union(*[h[1] for h in hist])
                seen_units = set().union(*[h[2] for h in hist])
                seen_m = set().union(*[h[3] for h in hist])
                seen_scale = max(h[4] for h in hist)
                seen_vc = {h[5] for h in hist if h[5]}
                repaired = [B for B in repairs_of(arg, x)
                            if planned or d(arg.N[B]["date"]) < d(arg.N[x]["date"])]
                new_ds, new_unit, new_m = ds - seen_ds, units - seen_units, ms - seen_m
                if new_unit or (new_ds and sc > seen_scale + 0.05):
                    cls = "spiral"
                elif new_ds:
                    cls = "shift"
                elif repaired:
                    cls = "repair"
                elif planned:
                    cls = "tight?" if new_m else "circle"
                elif not new_m:
                    cls = "tight" if (vc and vc not in seen_vc) else "circle"
                elif vc == "negative" and "negative" in seen_vc:
                    cls = "circle"
                else:
                    cls = "tight"
            rows.append({"x": x, "label": arg.N[x]["label"], "date": arg.N[x]["date"], "status": arg.N[x]["status"],
                         "scale": round(sc, 2), "verdicts": verdicts(arg, x, q),
                         "class": cls + (" (predicted)" if planned and cls != "first" else "")})
            if not planned:
                hist.append((x, ds, units, ms, sc, vc, arg.x_r.get(x, [])))
        out[q] = rows
    return out


def flags(arg, th):
    f = {"reproposed_after_cancel": [], "known_confound_reuse": [], "restated_claims": [], "recurring_bug_classes": []}
    cancelled = [x for x in arg.by_type["experiment"] if arg.N[x]["status"] == "cancelled"]
    for x in arg.by_type["experiment"]:
        if arg.N[x]["status"] in ("planned", "running"):
            for c in cancelled:
                if set(arg.x_q[x]) & set(arg.x_q[c]) and set(arg.x_d[c]) <= set(arg.x_d[x]):
                    f["reproposed_after_cancel"].append({"planned": x, "cancelled": c, "cancelled_on": arg.N[c]["date"],
                                                          "note": arg.N[c].get("note", "")})
    for x in arg.by_type["experiment"]:
        xd = d(arg.N[x]["date"])
        for B in arg.taint_bugs:
            if d(arg.N[B]["date"]) < xd:
                for D, qs in arg.N[B]["taints_dataset"].items():
                    if D in arg.x_d[x] and set(qs) & set(arg.x_q[x]):
                        f["known_confound_reuse"].append({"experiment": x, "status": arg.N[x]["status"], "dataset": D,
                                                          "known_since": arg.N[B]["date"], "bug": B})
    for c in arg.claims:
        if arg.N[c].get("restated"):
            f["restated_claims"].append({"claim": c, "label": arg.N[c]["label"], "first_stated": arg.N[c]["first_stated"],
                                         "first_src": arg.N[c].get("first_src"), "restated": arg.N[c]["restated"]})
    by_cls = defaultdict(list)
    for B in arg.by_type["bug"]:
        by_cls[arg.N[B]["class"]].append((arg.N[B]["date"], B, arg.N[B]["label"]))
    for k, v in by_cls.items():
        if len(v) > 1:
            f["recurring_bug_classes"].append({"class": k, "count": len(v), "bugs": sorted(v)})
    return f


def topology(arg):
    G = nx.DiGraph()
    for e in arg.E:
        if e["type"] == "asks":
            G.add_edge(e["t"], e["s"])           # question -> experiment
        elif e["type"] == "yields":
            G.add_edge(e["s"], e["t"])           # experiment -> result
        elif e["type"] == "motivates":
            G.add_edge(e["s"], e["t"])           # result -> question
    cyc = defaultdict(list)
    for c in nx.simple_cycles(G):
        qs = [n for n in c if arg.N[n]["type"] == "question"]
        for q in qs:
            cyc[q].append(c)
    U = nx.Graph()
    U.add_nodes_from(arg.N)
    for e in arg.E:
        U.add_edge(e["s"], e["t"])
    b0 = nx.number_connected_components(U)
    b1 = U.number_of_edges() - U.number_of_nodes() + b0
    return {"question_loops": {q: len(v) for q, v in cyc.items()},
            "loop_examples": {q: v[:6] for q, v in cyc.items()},
            "betti0": b0, "betti1_cycle_rank": b1,
            "n_nodes": U.number_of_nodes(), "n_edges": U.number_of_edges()}


def swings(arg, th):
    base = arg.credences(th)
    rows = []
    for x in arg.by_type["experiment"]:
        hyp = arg.N[x].get("hypothetical")
        if not hyp or arg.N[x]["status"] not in ("planned", "running"):
            continue
        qs = arg.x_q.get(x, [])
        ds = arg.x_d.get(x, [])
        qual = np.mean([th["q"][arg.datasets.index(D)] * arg.ds_scale(D) * arg.taint_factor(D, qs, th) for D in ds]) if ds else 0.5
        s = hyp["strength"] * qual
        pass_ = arg.credences(th, extra=[(c, sg * s) for c, sg in hyp["claims"].items()])
        fail_ = arg.credences(th, extra=[(c, -sg * s) for c, sg in hyp["claims"].items()])
        sw_all = sum(abs(pass_[c] - fail_[c]) for c in arg.claims)
        sw_head = sum(abs(pass_[c] - fail_[c]) for c in arg.headline)
        rows.append({"x": x, "label": arg.N[x]["label"], "effective_strength": round(float(s), 3),
                     "swing_all_claims": round(float(sw_all), 3), "swing_headline": round(float(sw_head), 3),
                     "root_if_pass": round(float(pass_["C_root"]), 3), "root_if_fail": round(float(fail_["C_root"]), 3)})
    rows.sort(key=lambda r: -r["swing_all_claims"])
    return base, rows


def trajectory(arg, th):
    dates = sorted({arg.N[x]["date"] for x in arg.by_type["experiment"] if arg.N[x]["status"] == "done"})
    rows, prev = [], None
    for ds in dates:
        cr = arg.credences(th, upto=d(ds))
        head = {c: round(float(cr[c]), 3) for c in arg.headline + ["C_nojudge", "C_learned_vs_hand", "C_data_limit"]}
        move = sum(abs(head[c] - prev[c]) for c in arg.headline) if prev else 0.0
        xs = [x for x in arg.by_type["experiment"] if arg.N[x]["date"] == ds and arg.N[x]["status"] == "done"]
        rows.append({"date": ds, "experiments": xs, "credence": head, "headline_movement": round(move, 3)})
        prev = head
    return rows


def embed(arg, th, cred, rev):
    """3D positions. x: inside->outside the model. z: internal instrument -> lab truth.
    y (up): evidence scale for experiments and data; credence for claims (canopy)."""
    R = 420.0
    pos = {}
    qpos = {}
    for q in arg.by_type["question"]:
        n = arg.N[q]; qpos[q] = np.array([n["nov"] * R, -60.0, n["lab"] * R]); pos[q] = qpos[q].copy()
    # experiments orbit their first question; angle = order of asking; height = evidence scale
    order = defaultdict(int)
    xs = sorted(arg.by_type["experiment"], key=lambda x: (arg.N[x]["date"], x))
    for x in xs:
        q = arg.x_q[x][0] if arg.x_q.get(x) else "Q0"
        i = order[q]; order[q] += 1
        th_ = i * 2 * math.pi / 7.0
        r = 70 + 9 * i
        sc = exp_scale(arg, x, th)
        pos[x] = qpos[q] + np.array([r * math.cos(th_), sc * 70.0, r * math.sin(th_)])
    for x in xs:
        for k, r_ in enumerate(arg.x_r.get(x, [])):
            out = pos[x] - qpos[arg.x_q[x][0]]
            out[1] = 0; nrm = np.linalg.norm(out) or 1.0
            pos[r_] = pos[x] + out / nrm * 38 + np.array([0, 14 * k + 10, 0])
    for c in arg.claims:
        n = arg.N[c]
        pos[c] = np.array([n["nov"] * R * 0.9, 330 + 260 * float(cred[c]), n["lab"] * R * 0.9])
    for D in arg.datasets:
        users = [x for x in arg.by_type["experiment"] if D in arg.x_d.get(x, [])]
        qs = [qpos[arg.x_q[x][0]] for x in users if arg.x_q.get(x)]
        c = np.mean(qs, axis=0) if qs else np.zeros(3)
        c = c * 1.35
        n = arg.N[D]
        c[1] = (math.log10(1 + n["n_units"] * n["quality"]) + 0.5 * math.log10(1 + n["n_chem"])) * 70 * (1 if n["lab_truth"] else 0.3)
        pos[D] = c
    for M in arg.by_type["method"]:
        users = [x for x in arg.by_type["experiment"] if M in arg.x_m.get(x, [])]
        qs = [qpos[arg.x_q[x][0]] for x in users if arg.x_q.get(x)]
        c = np.mean(qs, axis=0) * 0.8 if qs else np.zeros(3)
        c[1] = -170
        pos[M] = c
    for A in arg.assumptions:
        cl = [e["s"] for e in arg.E if e["type"] == "assumes" and e["t"] == A]
        c = np.mean([pos[x] for x in cl], axis=0) if cl else np.zeros(3)
        pos[A] = c + np.array([0, -70, 0]) + 25 * np.array([math.sin(len(A)), 0, math.cos(len(A))])
    for B in arg.by_type["bug"]:
        tg = [e["t"] for e in arg.E if e["s"] == B and e["t"] in pos]
        c = np.mean([pos[t] for t in tg], axis=0) if tg else qpos["Q7"]
        pos[B] = c + np.array([40, -40, -40])
    for L in arg.by_type["literature"]:
        tg = [e["t"] for e in arg.E if e["s"] == L]
        c = np.mean([pos[t] for t in tg], axis=0)
        c[0] *= 1.35; c[2] *= 1.35
        pos[L] = c + np.array([0, 40, 0])
    # relaxation: keep anchors, push apart overlaps
    ids = list(pos)
    P = np.array([pos[i] for i in ids], float)
    A0 = P.copy()
    rng = np.random.default_rng(0)
    P += rng.normal(0, 2, P.shape)
    for _ in range(300):
        diff = P[:, None, :] - P[None, :, :]
        dist = np.linalg.norm(diff, axis=-1) + np.eye(len(P)) * 1e9
        push = np.clip(32 - dist, 0, None)[:, :, None] * diff / dist[:, :, None]
        P += 0.15 * push.sum(1) + 0.08 * (A0 - P)
    return {i: [round(float(v), 1) for v in P[k]] for k, i in enumerate(ids)}


INTERNAL_UNIT_WEIGHT = 0.01   # one graded model sample counts as 1% of one lab outcome


def evidence_base(arg, datasets, questions, th):
    """Size of the evidence a question rests on: log10 of quality-weighted independent units
    (lab outcomes count fully, internal samples at 1%), plus half log10 of lab chemistries."""
    if not datasets:
        return 0.0
    units, chem = 0.0, 0
    for D in datasets:
        n = arg.N[D]
        w = 1.0 if n["lab_truth"] else INTERNAL_UNIT_WEIGHT
        units += n["n_units"] * th["q"][arg.datasets.index(D)] * arg.taint_factor(D, questions, th) * w
        chem += n["n_chem"] if n["lab_truth"] else 0
    return math.log10(1 + units) + 0.5 * math.log10(1 + chem)


def lobe_of(arg, q):
    while arg.N[q].get("parent"):
        q = arg.N[q]["parent"]
    return q


def surface(arg, th, rev, start="2026-08-01", end="2026-12-03"):
    """The vessel. One lobe per top-level question (those with a 'short' name).
    E[lobe][t]: evidence base of the lobe from completed experiments up to date t.
    C[lobe][t]: credence of the lobe's claim at date t (replayed with what was known then).
    Lobes are spaced evenly, in the order of their direction in the (inside/outside, instrument/lab) plane."""
    lobes = [q for q in arg.by_type["question"] if arg.N[q].get("short")]
    lobes.sort(key=lambda q: math.atan2(arg.N[q]["lab"], arg.N[q]["nov"]))
    d0, d1 = d(start), d(end)
    days = [date.fromordinal(o) for o in range(d0.toordinal(), d1.toordinal() + 1)]
    xs = {L: [] for L in lobes}
    for x in arg.by_type["experiment"]:
        for q in arg.x_q.get(x, []):
            L = lobe_of(arg, q)
            if L in xs and x not in xs[L]:
                xs[L].append(x)
    cls = {}
    for q, rows in rev.items():
        for r in rows:
            cls.setdefault((lobe_of(arg, q), r["x"]), r["class"])
    event_dates = sorted({arg.N[x]["date"] for x in arg.by_type["experiment"] if arg.N[x]["status"] == "done"} | {start, end})
    cred_at = {ds: arg.credences(th, upto=d(ds)) for ds in event_dates}
    E, C = {}, {}
    for L in lobes:
        labq = arg.N[L]["lab"] > 0.3
        qs = [L] + [q for q in arg.by_type["question"] if arg.N[q].get("parent") == L]
        ev, cv = [], []
        for day in days:
            done = [x for x in xs[L] if arg.N[x]["status"] == "done" and d(arg.N[x]["date"]) <= day]
            ds = {D for x in done for D in arg.x_d.get(x, []) if arg.N[D]["lab_truth"] or not labq}
            ev.append(round(evidence_base(arg, ds, qs, th), 4))
            last = max([e for e in event_dates if d(e) <= day])
            c = arg.N[L].get("claim")
            cv.append(round(float(cred_at[last][c]), 4) if (c and done) else None)
        E[L], C[L] = ev, cv
    planned = {}
    for L in lobes:
        labq = arg.N[L]["lab"] > 0.3
        qs = [L] + [q for q in arg.by_type["question"] if arg.N[q].get("parent") == L]
        ds = {D for x in xs[L] if arg.N[x]["status"] in ("done", "planned", "running")
              for D in arg.x_d.get(x, []) if arg.N[D]["lab_truth"] or not labq}
        planned[L] = round(evidence_base(arg, ds, qs, th), 4)
    events = []
    for L in lobes:
        for x in xs[L]:
            if arg.N[x]["status"] == "cancelled":
                continue
            events.append({"lobe": L, "x": x, "label": arg.N[x]["label"], "date": arg.N[x]["date"],
                           "status": arg.N[x]["status"], "class": cls.get((L, x), "").replace(" (predicted)", "")})
    return {"start": start, "end": end, "days": [str(x) for x in days],
            "lobes": [{"q": L, "short": arg.N[L]["short"], "tiny": arg.N[L].get("tiny", arg.N[L]["short"]), "claim": arg.N[L].get("claim"),
                       "claim_label": arg.N[arg.N[L]["claim"]]["label"] if arg.N[L].get("claim") else None} for L in lobes],
            "E": E, "C": C, "E_planned": planned, "events": events,
            "legend": {"height": "date", "lobe": "question", "radius": "evidence base (log quality-weighted lab units + half log chemistries)",
                       "color": "credence of the lobe's claim on that date"}}


def eff_weight(arg, th, j):
    e = arg.E[arg.ev_edges[j]]
    return float(th["w"][j] * arg.result_quality(e["s"], th) * arg.validity(e["s"], th))


def tensions(arg, th, cred, floor=0.12):
    """Where the object disagrees with itself.
    contested: a claim our own evidence pulls both ways (both sides at least `floor` effective weight).
    reversals: an earlier and a later source pull one claim in opposite directions.
      'resolved' if the earlier source is cracked (validity < 0.6) or the later one comes from a repair;
      otherwise 'standing' (a live contradiction)."""
    rows = defaultdict(list)
    for j, i in enumerate(arg.ev_edges):
        e = arg.E[i]
        sd = arg.node_date(e["s"])
        rows[e["t"]].append({"src": e["s"], "sign": 1 if e["type"] == "supports" else -1, "eff": eff_weight(arg, th, j),
                             "date": str(sd) if sd else None, "valid": float(arg.validity(e["s"], th))})
    contested, reversals = [], []
    for c, rs in rows.items():
        sp = sum(r["eff"] for r in rs if r["sign"] > 0)
        sn = sum(r["eff"] for r in rs if r["sign"] < 0)
        if min(sp, sn) >= floor:
            contested.append({"claim": c, "for": round(sp, 3), "against": round(sn, 3), "balance": round(min(sp, sn) / max(sp, sn), 3),
                              "p": round(float(cred[c]), 3)})
        dated = sorted([r for r in rs if r["date"]], key=lambda r: r["date"])
        best = None
        for a in range(len(dated)):
            for b in range(a + 1, len(dated)):
                ra, rb = dated[a], dated[b]
                if ra["sign"] == rb["sign"] or ra["date"] == rb["date"]:
                    continue
                xb = arg.exp_of.get(rb["src"])
                resolved = ra["valid"] < 0.6 or bool(xb and repairs_of(arg, xb))
                w_ = min(ra["eff"], rb["eff"])
                if not resolved and w_ < 0.1:
                    continue
                cand = {"claim": c, "earlier": ra["src"], "earlier_date": ra["date"], "earlier_sign": ra["sign"],
                        "later": rb["src"], "later_date": rb["date"], "later_sign": rb["sign"],
                        "status": "resolved" if resolved else "standing", "weight": round(w_, 3)}
                key = (cand["status"] == "standing", w_)
                if best is None or key > (best["status"] == "standing", best["weight"]):
                    best = cand
        if best:
            reversals.append(best)
    contested.sort(key=lambda r: -r["balance"])
    reversals.sort(key=lambda r: (r["status"] != "standing", -r["weight"]))
    return {"contested": contested, "reversals": reversals}


def atlas(arg, th, cred, rev, surf):
    """Everything the linked charts need, all derived from the object."""
    lobes = [l["q"] for l in surf["lobes"]]
    ang = {L: (2 * math.pi * k / len(lobes) + math.pi / 2) for k, L in enumerate(lobes)}
    # claims: depth for the blueprint (longest path from a root), lobe angle for the canopy
    parents = defaultdict(list)
    for p_, chs in arg.children.items():
        for ch in chs:
            parents[ch].append(p_)
    depth = {}

    def dep(c):
        if c not in depth:
            depth[c] = 0 if not parents[c] else 1 + max(dep(p_) for p_ in parents[c])
        return depth[c]

    for c in arg.claims:
        dep(c)
    evid = []
    for j, i in enumerate(arg.ev_edges):
        e = arg.E[i]
        x = arg.exp_of.get(e["s"])
        L = None
        if x:
            q = arg.N[e["s"]].get("q") or (arg.x_q[x][0] if arg.x_q.get(x) else None)
            L = lobe_of(arg, q) if q else None
            if L not in ang:
                L = None
        evid.append({"src": e["s"], "claim": e["t"], "sign": 1 if e["type"] == "supports" else -1,
                     "eff": round(eff_weight(arg, th, j), 3), "w": e.get("w"), "x": x, "lobe": L,
                     "date": arg.N[x]["date"] if x else None, "kind": arg.N[e["s"]]["type"]})

    def claim_angle(c, seen=None):
        seen = seen or set()
        vs = [(ang[r["lobe"]], r["eff"]) for r in evid if r["claim"] == c and r["lobe"]]
        if not vs:
            subs = [claim_angle(ch, seen | {c}) for ch in arg.children[c] if ch not in seen]
            subs = [s for s in subs if s is not None]
            if not subs:
                return None
            vs = [(a, 1.0) for a in subs]
        sx = sum(w * math.cos(a) for a, w in vs); sy = sum(w * math.sin(a) for a, w in vs)
        return math.atan2(sy, sx) if (abs(sx) + abs(sy)) > 1e-9 else vs[0][0]

    claims = []
    for c in arg.claims:
        n = arg.N[c]
        claims.append({"id": c, "label": n["label"], "tag": n.get("tag", n["label"]), "role": n.get("role"), "p": round(float(cred[c]), 3),
                       "depth": depth[c], "children": arg.children[c], "assumes": arg.assumes[c],
                       "angle": claim_angle(c)})
    # blueprint layout: columns by depth, then evidence, then cracks; barycenter ordering
    maxd = max(depth.values())
    cols = defaultdict(list)
    for c in arg.claims:
        cols[depth[c]].append(c)
    ev_nodes = sorted({r["src"] for r in evid})
    cols[maxd + 1] = ev_nodes
    bug_nodes = [b for b in arg.by_type["bug"] if any(arg.E[i]["s"] == b for i in arg.inv_edges)]
    cols[maxd + 2] = bug_nodes
    nbr = defaultdict(set)
    for r in evid:
        nbr[r["src"]].add(r["claim"]); nbr[r["claim"]].add(r["src"])
    for p_, chs in arg.children.items():
        for ch in chs:
            nbr[p_].add(ch); nbr[ch].add(p_)
    for i in arg.inv_edges:
        e = arg.E[i]; nbr[e["s"]].add(e["t"]); nbr[e["t"]].add(e["s"])
    order = {k: list(v) for k, v in cols.items()}
    for k in order:
        order[k].sort(key=lambda n: (-(cred.get(n, 0) if n in cred else 0), n))
    for _ in range(8):
        for k in sorted(order)[1:] + sorted(order)[::-1][1:]:
            pos = {n: i / max(1, len(order[kk]) - 1) for kk in order for i, n in enumerate(order[kk])}
            order[k].sort(key=lambda n: (sum(pos[m] for m in nbr[n] if m in pos) / max(1, len([m for m in nbr[n] if m in pos]))
                                         if any(m in pos for m in nbr[n]) else 0.5))
    blueprint = {"columns": [order[k] for k in sorted(order)], "column_names": [f"claims, level {k}" for k in range(maxd + 1)] + ["evidence", "cracks"]}
    bugs = []
    for B in arg.by_type["bug"]:
        tg = [arg.E[i]["t"] for i in arg.inv_edges if arg.E[i]["s"] == B]
        bl = sorted({lobe_of(arg, arg.N[t].get("q")) for t in tg if arg.N[t].get("q")} & set(lobes))
        if B == "B_conf":
            bl = ["Q3"]
        bugs.append({"id": B, "label": arg.N[B]["label"], "date": arg.N[B]["date"], "class": arg.N[B]["class"],
                     "targets": tg, "lobes": bl, "repaired": any(e["type"] == "repairs" and e["t"] == B for e in arg.E),
                     "resolution": arg.N[B].get("resolution")})
    lanes = []
    for L in lobes:
        qs = [L] + [q for q in arg.by_type["question"] if arg.N[q].get("parent") == L]
        xs = sorted({x for x in arg.by_type["experiment"] if set(arg.x_q.get(x, [])) & set(qs)}, key=lambda x: (arg.N[x]["date"], x))
        visits = []
        for x in xs:
            c = None
            for q in qs:
                for r in rev.get(q, []):
                    if r["x"] == x and c is None:
                        c = r["class"].replace(" (predicted)", "")
            visits.append({"x": x, "label": arg.N[x]["label"], "date": arg.N[x]["date"], "status": arg.N[x]["status"],
                           "class": c or ("cancelled" if arg.N[x]["status"] == "cancelled" else ""),
                           "phase": arg.N[x].get("phase"), "results": arg.x_r.get(x, [])})
        lanes.append({"lobe": L, "short": arg.N[L]["short"], "tiny": arg.N[L].get("tiny"), "visits": visits})
    nodes = {nid: {"label": n["label"], "tag": n.get("tag") or n.get("tiny"), "type": n["type"], "date": n.get("date"), "src": n.get("src"),
                   "verdict": n.get("verdict"), "status": n.get("status"), "p": round(float(cred[nid]), 3) if nid in cred else None,
                   "valid": round(float(arg.validity(nid, th)), 3) if n["type"] == "result" else None}
             for nid, n in arg.N.items()}
    return {"claims": claims, "evidence": evid, "blueprint": blueprint, "bugs": bugs, "lanes": lanes, "nodes": nodes}


def words(p):
    return "strong" if p >= 0.8 else "defensible" if p >= 0.65 else "contested" if p >= 0.4 else "not defensible"


def paper_spine(arg, th, cred):
    lines = ["# Paper spine generated from the argument object", "",
             "Each section is a claim. Height in the 3D view = credence. Evidence is sorted by effective weight",
             "(strength x data quality x validity after bugs). Edit the JSON, rerun, and this outline changes.", ""]

    def evid(c):
        rows = []
        for j, i in enumerate(arg.ev_edges):
            e = arg.E[i]
            if e["t"] != c:
                continue
            eff = th["w"][j] * arg.result_quality(e["s"], th) * arg.validity(e["s"], th)
            rows.append((e["type"], eff, e["s"]))
        return sorted(rows, key=lambda r: -r[1])

    def bugs_on(c):
        out = set()
        for _, _, s in evid(c):
            for i in arg.inv_edges:
                if arg.E[i]["t"] == s:
                    out.add(arg.E[i]["s"])
        return sorted(out)

    seen = set()

    def walk(c, depth, num):
        if c in seen:
            return
        seen.add(c)
        p = float(cred[c])
        h = "#" * min(2 + depth, 4)
        lines.append(f"{h} {num} {arg.N[c]['label']}")
        lines.append(f"Credence {p:.2f} ({words(p)}).")
        ev = evid(c)
        sup = [r for r in ev if r[0] == "supports"]
        att = [r for r in ev if r[0] == "attacks"]
        if sup:
            lines.append("Evidence for: " + "; ".join(f"{arg.N[s]['label']} [{arg.N[s].get('src','')}] (w={w:.2f})" for _, w, s in sup))
        if att:
            lines.append("Evidence against: " + "; ".join(f"{arg.N[s]['label']} [{arg.N[s].get('src','')}] (w={w:.2f})" for _, w, s in att))
        if arg.assumes[c]:
            lines.append("Limits (assumptions): " + "; ".join(arg.N[a]["label"] for a in arg.assumes[c]))
        b = bugs_on(c)
        if b:
            lines.append("Caveats (bugs touching this evidence): " + "; ".join(f"{arg.N[x]['label']} ({arg.N[x]['date']})" for x in b))
        lines.append("")
        for k, ch in enumerate(arg.children[c]):
            walk(ch, depth + 1, f"{num}{k + 1}.")

    walk("C_root", 0, "")
    rest = [c for c in arg.claims if c not in seen]
    if rest:
        lines += ["## Outside the spine (candidates, side results)", ""]
        for c in sorted(rest, key=lambda c: -float(cred[c])):
            walk(c, 1, "-")
    return "\n".join(lines)


def main(path, outdir):
    os.makedirs(outdir, exist_ok=True)
    arg = Arg(path)
    th = arg.theta0()
    cred = {c: float(v) for c, v in arg.credences(th).items()}
    lev = leverage(arg, th)
    rev = revisits(arg, th)
    fl = flags(arg, th)
    top = topology(arg)
    _, sw = swings(arg, th)
    traj = trajectory(arg, th)
    pos = embed(arg, th, cred, rev)
    spine = paper_spine(arg, th, cred)

    fl["unrepaired_cracks"] = unrepaired_cracks(arg)
    diag = {"credence": {c: round(v, 3) for c, v in sorted(cred.items(), key=lambda kv: -kv[1])},
            "headline": arg.headline, "leverage_top": lev[:25], "revisits": rev, "flags": fl,
            "topology": top, "swings": sw, "trajectory": traj}
    with open(os.path.join(outdir, "diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=1, default=str)
    with open(os.path.join(outdir, "paper_spine.md"), "w") as f:
        f.write(spine)
    surf = surface(arg, th, rev)
    with open(os.path.join(outdir, "surface.json"), "w") as f:
        json.dump(surf, f)
    ten = tensions(arg, th, cred)
    diag["tensions"] = ten
    at = atlas(arg, th, cred, rev, surf)
    counts = {"claims": len(arg.claims),
              "strong": sum(v >= 0.8 for v in cred.values()), "defensible": sum(0.65 <= v < 0.8 for v in cred.values()),
              "contested": sum(0.4 <= v < 0.65 for v in cred.values()), "weak": sum(v < 0.4 for v in cred.values()),
              "returns": sum(1 for rows in rev.values() for r in rows if r["status"] == "done" and r["class"] != "first"),
              "circles": sum(1 for rows in rev.values() for r in rows if r["status"] == "done" and r["class"] == "circle"),
              "spirals": sum(1 for rows in rev.values() for r in rows if r["status"] == "done" and r["class"] == "spiral"),
              "unrepaired": len(fl["unrepaired_cracks"]),
              "standing": sum(1 for r in ten["reversals"] if r["status"] == "standing"),
              "contested_by_own_evidence": len(ten["contested"])}
    with open(os.path.join(outdir, "atlas.json"), "w") as f:
        json.dump({"surface": surf, "atlas": at, "tensions": ten, "counts": counts, "swings": sw,
                   "flags": fl, "credence": diag["credence"]}, f, default=str)
    with open(os.path.join(outdir, "diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=1, default=str)

    # viewer payload
    rev_cls = {}
    for q, rows in rev.items():
        for r in rows:
            rev_cls.setdefault(r["x"], r["class"])
    nodes = []
    for nid, n in arg.N.items():
        deg = len(arg.out[nid]) + len(arg.inn[nid])
        nodes.append({"id": nid, "type": n["type"], "label": n["label"], "pos": pos[nid], "deg": deg,
                      "p": round(cred[nid], 3) if nid in cred else None, "status": n.get("status"),
                      "date": n.get("date"), "verdict": n.get("verdict"), "rev": rev_cls.get(nid),
                      "src": n.get("src")})
    links = [{"s": e["s"], "t": e["t"], "type": e["type"], "w": e.get("w"), "sev": e.get("sev")} for e in arg.E]
    # revisit links: consecutive experiments on the same question
    for q, rows in rev.items():
        for a, b in zip(rows, rows[1:]):
            links.append({"s": a["x"], "t": b["x"], "type": "revisit", "cls": b["class"], "q": q})
    with open(os.path.join(outdir, "viewer_data.json"), "w") as f:
        json.dump({"nodes": nodes, "links": links, "diag": diag}, f, default=str)
    return diag


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
