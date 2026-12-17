#!/usr/bin/env python
"""
research/priority/onpoint.py -- Phase 25P crowding v2 (user decision 2026-12-16:
internal decision support; replaces raw-count crowding).

For each candidate's two OpenAlex queries: fetch the top 50 hits (same filter
and relevance sort as openalex_counts.py, with abstracts), have one non-Claude
model at temperature 0 label each hit "on-point for the candidate question:
yes/no", 10 hits per call. Crowding = n_2024_26 x on-point share, taking the
higher of the candidate's two queries.

  primary labeler   z-ai/glm-5.3:free (OpenRouter), all hits
  check labeler     gemini-3.8-flash (AI Studio free tier); agreement only, never used in crowding.
  (Switched 2026-12-16: Gemini was first chosen as primary but hit its free-tier quota
  after 28/104 batches; its completed batches are kept as the agreement check.)

Jobs:  --job fetch | label | summarize | sheets   (all: --job all)
Outputs (results/priority/): onpoint_hits.json, onpoint_labels_{gemini,glm}.jsonl
(every prompt + raw output), onpoint_crowding.json/.md. --job sheets rewrites
research/priority/sheets/X*.md and candidates.yaml crowding fields (git keeps v1).

Usage (tmux): uv run python research/priority/onpoint.py --job all
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import yaml  # noqa: E402

from openalex_counts import abstract_text, get, url_for  # noqa: E402

RES = ROOT / "results" / "priority"
PRIMARY, CHECK = "glm", "gemini"
HITS = RES / "onpoint_hits.json"
LAB = {"gemini": RES / "onpoint_labels_gemini.jsonl", "glm": RES / "onpoint_labels_glm.jsonl"}
MODELS = {"gemini": "gemini-3.8-flash", "glm": "z-ai/glm-5.3:free"}
BATCH = 10
# User decision 2026-12-17: crowding set to missing where the queries are off-target.
# For these, Blue ocean comes from rater scores only (no crowding blend).
MISSING = {
    "C12": "set to missing (user decision 2026-12-17): the queries are off-target; the nearest literature, "
           "CoT faithfulness, studies the reverse case (an answer not caused by the stated reasoning), "
           "not items the reasoning mentions and the answer drops",
    "C13": "set to missing (user decision 2026-12-17): both queries are off-target (one returns teaching "
           "papers, the other knowledge-graph hypothesis generation, not argument maps)",
}
ABSTRACT_CHARS = 1500

PROMPT = """You are labeling search results for a literature-crowding count.

Candidate research question:
"{question}"

A paper is ON-POINT if it directly works on this question or a central part of it. Sharing keywords, \
or working in a nearby field without addressing the question, is NOT on-point.

Papers:
{items}

For each paper, answer whether it is on-point for the candidate research question. \
Reply with JSON only, one entry per paper, in order: [{{"i": 1, "on_point": "yes"}}, {{"i": 2, "on_point": "no"}}, ...]"""


def load_env():
    for line in (ROOT / ".env").read_text().splitlines():
        m = re.match(r"^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$", line)
        if m and m.group(1) not in os.environ:
            os.environ[m.group(1)] = m.group(2).strip().strip('"').strip("'")


def candidates() -> list[dict]:
    return yaml.safe_load((HERE / "candidates.yaml").read_text())


# ------------------------------------------------------------------ fetch
def job_fetch():
    if HITS.exists():
        print("hits already fetched:", HITS); return
    out = {"fetched_utc": datetime.now(timezone.utc).isoformat(), "queries": {}}
    for c in candidates():
        for q in c["queries"]:
            url = url_for(q["query"], per_page=50, sort="relevance_score:desc",
                          select="id,title,publication_year,abstract_inverted_index")
            d = get(url)
            assert "_error" not in d, (q['query'], d)
            hits = [{"id": w["id"], "title": (w.get("title") or "").strip(), "year": w.get("publication_year"),
                     "abstract": abstract_text(w.get("abstract_inverted_index"))} for w in d.get("results", [])]
            out["queries"][f"{c['key']}|{q['query']}"] = {"url": url, "meta_count": d.get("meta", {}).get("count"),
                                                         "hits": hits}
            print(c["key"], q["query"], len(hits), "hits,", sum(h["abstract"] is not None for h in hits), "abstracts",
                  flush=True)
            time.sleep(0.25)
    RES.mkdir(parents=True, exist_ok=True)
    HITS.write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ label
def call_gemini(prompt: str) -> str:
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODELS['gemini']}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": os.environ["GOOGLE_GEMINI_API_KEY"], "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"] if not p.get("thought"))


def call_glm(prompt: str) -> str:
    body = {"model": MODELS["glm"], "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                                          "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    return d["choices"][0]["message"]["content"] or ""


CALL = {"gemini": call_gemini, "glm": call_glm}


def parse_labels(text: str, n: int) -> list[str] | None:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
        lab = {int(x["i"]): str(x["on_point"]).strip().lower() for x in arr}
    except Exception:
        return None
    out = [lab.get(i) for i in range(1, n + 1)]
    return out if all(v in ("yes", "no") for v in out) else None


def job_label(labeler: str, workers: int):
    hits = json.loads(HITS.read_text())["queries"]
    qtext = {c["key"]: c["question"] for c in candidates()}
    done = set()
    if LAB[labeler].exists():
        for line in LAB[labeler].open():
            r = json.loads(line)
            if r.get("labels"):
                done.add((r["qkey"], r["batch"]))
    tasks = []
    for qkey, v in hits.items():
        key = qkey.split("|", 1)[0]
        H = v["hits"]
        for b in range(0, len(H), BATCH):
            if (qkey, b // BATCH) in done:
                continue
            chunk = H[b:b + BATCH]
            items = "\n\n".join(
                f"{i + 1}. Title: {h['title']}\n   Abstract: " +
                ((h["abstract"] or "")[:ABSTRACT_CHARS] or "(no abstract in OpenAlex)") for i, h in enumerate(chunk))
            tasks.append((qkey, b // BATCH, [h["id"] for h in chunk], PROMPT.format(question=qtext[key], items=items)))
    print(f"{labeler}: {len(tasks)} calls to make", flush=True)
    lock = threading.Lock()

    def run(t):
        qkey, bi, ids, prompt = t
        raw, labels, err = None, None, None
        for attempt in range(6):
            try:
                raw = CALL[labeler](prompt)
                labels = parse_labels(raw, len(ids))
                if labels:
                    break
                err = "unparsable"
            except Exception as e:
                err = repr(e)[:300]
                if hasattr(e, "read"):
                    try:
                        err += " " + e.read()[:300].decode(errors="replace")
                    except Exception:
                        pass
            time.sleep(min(120, 10 * 2 ** attempt))
        rec = {"qkey": qkey, "batch": bi, "ids": ids, "model": MODELS[labeler], "temperature": 0,
               "prompt": prompt, "raw": raw, "labels": labels, "error": None if labels else err,
               "utc": datetime.now(timezone.utc).isoformat()}
        with lock:
            with LAB[labeler].open("a") as f:
                f.write(json.dumps(rec) + "\n")
        print(f"{labeler} {qkey} b{bi}: {labels if labels else 'FAILED ' + str(err)}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, tasks))


def read_labels(labeler: str) -> dict:
    out = {}
    if not LAB[labeler].exists():
        return out
    for line in LAB[labeler].open():
        r = json.loads(line)
        if r.get("labels"):
            for i, l in zip(r["ids"], r["labels"]):
                out[(r["qkey"], i)] = l
    return out


# ------------------------------------------------------------------ summarize
def job_summarize():
    hits = json.loads(HITS.read_text())["queries"]
    G, Z = read_labels(PRIMARY), read_labels(CHECK)
    per_q, per_c = {}, {}
    for c in candidates():
        best = None
        for q in c["queries"]:
            qkey = f"{c['key']}|{q['query']}"
            ids = [h["id"] for h in hits[qkey]["hits"]]
            lab = [G.get((qkey, i)) for i in ids]
            n_lab = sum(l is not None for l in lab)
            yes = sum(l == "yes" for l in lab)
            share = yes / n_lab if n_lab else None
            adj = q["n_2024_26"] * share if share is not None else (0.0 if q["n_2024_26"] == 0 else None)
            per_q[qkey] = {"candidate": c["key"], "query": q["query"], "n_2021_23": q["n_2021_23"],
                           "n_2024_26": q["n_2024_26"], "n_hits": len(ids), "n_labeled": n_lab,
                           "n_on_point": yes, "on_point_share": share, "adjusted_2024_26": adj,
                           "n_without_abstract": sum(h["abstract"] is None for h in hits[qkey]["hits"])}
            if adj is not None and (best is None or adj > best[0]):
                best = (adj, q["query"])
        per_c[c["key"]] = {"id": c["id"], "crowding_v2": round(best[0], 2) if best else None,
                           "from_query": best[1] if best else None, "crowding_v1_raw": c["crowding_v1_raw"]
                           if "crowding_v1_raw" in c else c["crowding"]}
        if c["key"] in MISSING:
            per_c[c["key"]].update({"crowding_v2_computed": per_c[c["key"]]["crowding_v2"], "crowding_v2": None,
                                    "missing_reason": MISSING[c["key"]]})
    both = [(G[k], Z[k]) for k in G if k in Z]
    agree = None
    if both:
        po = sum(a == b for a, b in both) / len(both)
        pa, pb = sum(a == "yes" for a, _ in both) / len(both), sum(b == "yes" for _, b in both) / len(both)
        pe = pa * pb + (1 - pa) * (1 - pb)
        agree = {"n_pairs": len(both), "raw_agreement": po, "cohens_kappa": (po - pe) / (1 - pe) if pe < 1 else None,
                 "yes_rate_primary": pa, "yes_rate_check": pb}
    out = {"made_utc": datetime.now(timezone.utc).isoformat(), "labeler": MODELS[PRIMARY], "check_labeler": MODELS[CHECK],
           "definition": "crowding_v2 = max over the candidate's two queries of n_2024_26 x on-point share "
                         "(share over the labeled top-50 relevance hits, 2021-2026 filter as the counts)",
           "per_candidate": per_c, "per_query": per_q, "labeler_agreement": agree,
           "n_unlabeled_primary": sum(len(v["hits"]) for v in hits.values()) - len(G)}
    (RES / "onpoint_crowding.json").write_text(json.dumps(out, indent=1))
    L = ["# Crowding v2: on-point-weighted OpenAlex counts", "",
         f"Labeler `{MODELS[PRIMARY]}` (temperature 0); check labeler `{MODELS[CHECK]}` (partial: free-tier quota). Made {out['made_utc']}.", "",
         "| cand | id | crowding v1 (raw) | crowding v2 | from query |", "|---|---|---|---|---|"]
    for k, v in per_c.items():
        v2 = f"missing (computed {v['crowding_v2_computed']})" if k in MISSING else v["crowding_v2"]
        L.append(f"| {k} | {v['id']} | {v['crowding_v1_raw']} | {v2} | `{v['from_query']}` |")
    L += [""] + [f"- **{k} crowding is missing.** {MISSING[k][0].upper() + MISSING[k][1:]}. "
                 "Blue ocean for this candidate comes from rater scores only." for k in MISSING]
    L += ["", "| cand | query | 2024–26 | on-point / labeled | adjusted |", "|---|---|---|---|---|"]
    for v in per_q.values():
        s = "—" if v["on_point_share"] is None else f"{v['n_on_point']}/{v['n_labeled']}"
        a = "—" if v["adjusted_2024_26"] is None else f"{v['adjusted_2024_26']:.1f}"
        L.append(f"| {v['candidate']} | `{v['query']}` | {v['n_2024_26']} | {s} | {a} |")
    L += ["", f"Labeler agreement (primary vs check): {json.dumps(agree)}"]
    (RES / "onpoint_crowding.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ sheets
def job_sheets():
    from build_stage1 import FOOTER
    cr = json.loads((RES / "onpoint_crowding.json").read_text())
    hits = json.loads(HITS.read_text())["queries"]
    G = read_labels(PRIMARY)
    cands = candidates()
    for c in cands:
        pc = cr["per_candidate"][c["key"]]
        c["crowding_v1_raw"] = pc["crowding_v1_raw"]
        c["crowding"] = pc["crowding_v2"]
        if c["key"] in MISSING:
            c["crowding_missing"] = pc["missing_reason"]
        c["crowding_definition"] = "v2: n_2024_26 x on-point share of top-50 hits (higher of two queries)"
        for q in c["queries"]:
            pq = cr["per_query"][f"{c['key']}|{q['query']}"]
            q["on_point"] = f"{pq['n_on_point']}/{pq['n_labeled']}" if pq["n_labeled"] else None
            q["adjusted_2024_26"] = pq["adjusted_2024_26"]
    head = [l for l in (HERE / "candidates.yaml").read_text().splitlines()
            if l.startswith("#") and not l.startswith("# Crowding replaced")]
    head.append(f"# Crowding replaced by v2 (on-point-weighted), results/priority/onpoint_crowding.json ({cr['made_utc']}).")
    (HERE / "candidates.yaml").write_text("\n".join(head) + "\n" +
                                          yaml.safe_dump(cands, sort_keys=False, allow_unicode=True, width=100))
    for c in cands:
        lines = [f"# {c['id']}", "", "## Question", "", c["question"], "", "## Evidence", "", c["evidence"], ""]
        if c.get("scope_note"):
            lines += ["*Notes on the numbers:* " + c["scope_note"], ""]
        lines += ["## Crowding (OpenAlex, title or abstract)", "",
                  "| query | 2021–23 | 2024–26 | on-point in top hits | on-point-weighted 2024–26 |",
                  "|---|---|---|---|---|"]
        for q in c["queries"]:
            adj = "—" if q["adjusted_2024_26"] is None else f"{q['adjusted_2024_26']:.0f}"
            lines.append(f"| `{q['query']}` | {q['n_2021_23']} | {q['n_2024_26']} | {q['on_point'] or '—'} | {adj} |")
        if c["key"] in MISSING:
            lines += ["", "Crowding: **missing**. The queries above are off-target for this question, so their "
                      "counts are not used; Blue ocean for this candidate comes from rater scores only.", "",]
        else:
            lines += ["", f"Crowding (higher on-point-weighted 2024–26 count): **{c['crowding']:.0f}**.", ""]
        lines += [
                  "Top 3 on-point titles per query:", ""]
        for q in c["queries"]:
            qkey = f"{c['key']}|{q['query']}"
            on = [h for h in hits[qkey]["hits"] if G.get((qkey, h["id"])) == "yes"][:3]
            lines.append(f"- `{q['query']}`: " + ("; ".join(f"*{h['title']}* ({h['year']})" for h in on)
                                                    or "no on-point hits"))
        foot = FOOTER + ("\nOn-point = a language model (not Claude) judged, from title and abstract, that the "
                         "paper directly works on this question or a central part of it.")
        lines += ["", foot, ""]
        (HERE / "sheets" / f"{c['id']}.md").write_text("\n".join(lines))
    print("sheets and candidates.yaml regenerated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["fetch", "label", "summarize", "sheets", "all"])
    ap.add_argument("--labeler", default="both", choices=["gemini", "glm", "both"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    load_env()
    if a.job in ("fetch", "all"):
        job_fetch()
    if a.job in ("label", "all"):
        labs = ["gemini", "glm"] if a.labeler == "both" else [a.labeler]
        with ThreadPoolExecutor(len(labs)) as ex:
            list(ex.map(lambda l: job_label(l, a.workers), labs))
    if a.job in ("summarize", "all"):
        job_summarize()
    if a.job in ("sheets", "all"):
        job_sheets()


if __name__ == "__main__":
    main()
