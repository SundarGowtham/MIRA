"""Phase 25P Stage 1, step 2: crowding counts from OpenAlex.

Spec: docs/phases/PHASE25P_SPEC.md, Stage 1 step 2. For each quoted-phrase query:
  - group_by=publication_year over 2021-2026 -> sum 2021-23 and 2024-26
  - top 50 hits -> 5 sample titles, distinct last-author institutions,
    and a phrase-adherence check (share of top hits whose title+abstract
    contains every quoted phrase, after punctuation normalization)
Rejects any count equal to the unfiltered all-works total, and any query whose
request errored. Flags (does not silently fix) queries whose phrase handling
looks odd. Generic User-Agent, no mailto, <= 4 requests/s.

Outputs (new files; refuses to overwrite):
  results/priority/openalex_counts.json
  results/priority/openalex_counts.md
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "results/priority/openalex_counts.json"
OUT_MD = ROOT / "results/priority/openalex_counts.md"
BASE = "https://api.openalex.org/works"
HEADERS = {"User-Agent": "research-literature-count-script/1.0"}
MIN_INTERVAL = 0.25  # seconds -> <= 4 req/s

# Candidate key -> two queries, verbatim from the spec (quoted phrases only).
QUERIES: dict[str, list[str]] = {
    "M1": ['"precursor" "language model"', '"hidden knowledge" "synthesis"'],
    "Q0": ['"inorganic synthesis" "language model"', '"synthesis recipes" "novel"'],
    "Q2": ['"novel synthesis routes" "machine learning"', '"synthesis planning" "inorganic"'],
    "Q3": ['"synthesis" "phase purity" "pairwise"', '"LLM-as-a-judge" "synthesis"'],
    "Q8": ['"precursor selection" "language model"', '"precursor recommendation" "solid-state"'],
    "C1": ['"verifiable rewards" "pass@k"', '"reasoning boundary" "reinforcement learning"'],
    "C2": ['"open-endedness" "scientific discovery"', '"novelty" "reinforcement learning" "language models"'],
    "C3": ['"hidden knowledge" "language models"', '"latent knowledge" "language models"'],
    "C4": ['"language model" "synthesis recipes"', '"precursor selection" "solid-state"'],
    "C5": ['"synthesis recipes" "phase purity"', '"LLM-as-a-judge" "materials"'],
    "C6": ['"anthropogenic biases"', '"literature bias" "materials"'],
    "C7": ['"novelty" "generative models" "materials discovery"', '"measuring innovation" "generative"'],
    "C8": ['"solid-state synthesis" "reaction pathway"', '"world model" "materials synthesis"'],
    "C9": ['"disruptive" "papers and patents"', '"scientific progress" "slowing"'],
    "C10": ['"literature-based discovery" "materials"', '"word embeddings" "materials science"'],
    "C11": ['"two-hop" "language models"', '"latent multi-hop reasoning"'],
    "C12": ['"chain-of-thought" "faithfulness"', '"unfaithful" "chain-of-thought"'],
    "C13": ['"argument mapping" "research"', '"hypothesis generation" "knowledge graph"'],
}

# Parse diagnostics for phrases with punctuation OpenAlex may tokenize oddly.
# Each: (label, single-phrase query). Compared only descriptively.
DIAGNOSTICS = [
    ('"LLM-as-a-judge"', '"LLM as a judge"', 'LLM-as-a-judge'),
    ('"pass@k"', '"pass k"', 'pass@k'),
    ('"chain-of-thought"', '"chain of thought"', 'chain-of-thought'),
    ('"two-hop"', '"two hop"', 'two-hop'),
    ('"open-endedness"', '"open endedness"', 'open-endedness'),
    ('"literature-based discovery"', '"literature based discovery"', 'literature-based discovery'),
    ('"solid-state"', '"solid state"', 'solid-state'),
]

_last = [0.0]


def get(url: str) -> dict:
    wait = MIN_INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        _last[0] = time.time()
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code != 200:
            return {"_error": f"HTTP {r.status_code}", "_body": r.text[:500]}
        return r.json()
    return {"_error": "retries exhausted"}


def filt(query: str) -> str:
    # Commas separate OpenAlex filters; none of the queries contain one.
    assert "," not in query
    return f"title_and_abstract.search:{query},publication_year:2021-2026"


def url_for(query: str, **params) -> str:
    q = {"filter": filt(query), **params}
    return BASE + "?" + urllib.parse.urlencode(q, quote_via=urllib.parse.quote)


def norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def phrases(query: str) -> list[str]:
    return re.findall(r'"([^"]+)"', query)


def abstract_text(inv: dict | None) -> str | None:
    if not inv:
        return None
    pos = []
    for word, idxs in inv.items():
        for i in idxs:
            pos.append((i, word))
    return " ".join(w for _, w in sorted(pos))


def top_hits(query: str) -> dict:
    url = url_for(query, per_page=50, sort="relevance_score:desc",
                  select="id,title,publication_year,authorships,abstract_inverted_index")
    data = get(url)
    sort_used = "relevance_score:desc"
    if "_error" in data:  # fall back to API default order, logged
        url = url_for(query, per_page=50,
                      select="id,title,publication_year,authorships,abstract_inverted_index")
        data = get(url)
        sort_used = "api default"
    if "_error" in data:
        return {"url": url, "error": data}
    results = data.get("results", [])
    insts: set[str] = set()
    no_inst = 0
    no_authors = 0
    ph = [norm(p) for p in phrases(query)]
    with_abs = adherent = adherent_title_only = 0
    titles = []
    for w in results:
        titles.append({"title": w.get("title"), "year": w.get("publication_year"), "id": w.get("id")})
        auths = w.get("authorships") or []
        if not auths:
            no_authors += 1
        else:
            last = auths[-1]  # last listed authorship = last author
            ids = [i.get("id") for i in (last.get("institutions") or []) if i.get("id")]
            if ids:
                insts.update(ids)
            else:
                no_inst += 1
        title = w.get("title") or ""
        ab = abstract_text(w.get("abstract_inverted_index"))
        if ab is not None:
            with_abs += 1
            text = norm(title + " " + ab)
            if all(p in text for p in ph):
                adherent += 1
        if all(p in norm(title) for p in ph):
            adherent_title_only += 1
    return {
        "url": url,
        "sort": sort_used,
        "n_hits_returned": len(results),
        "sample_titles": titles[:5],
        "distinct_last_author_institutions": len(insts),
        "last_author_no_institution": no_inst,
        "works_no_authorships": no_authors,
        "adherence": {
            "n_with_abstract": with_abs,
            "n_title_abstract_contains_all_phrases": adherent,
            "n_title_contains_all_phrases": adherent_title_only,
        },
    }


def count_query(query: str, total_all: int) -> dict:
    url = url_for(query, group_by="publication_year")
    data = get(url)
    rec: dict = {"query": query, "url_group_by": url}
    if "_error" in data:
        rec.update(rejected=True, reject_reason=f"request error: {data}")
        return rec
    rec["raw_group_by_response"] = data
    by_year = {int(g["key"]): int(g["count"]) for g in data.get("group_by", [])}
    meta_count = data.get("meta", {}).get("count")
    rec["by_year"] = {str(k): v for k, v in sorted(by_year.items())}
    rec["meta_count"] = meta_count
    rec["n_2021_23"] = sum(by_year.get(y, 0) for y in (2021, 2022, 2023))
    rec["n_2024_26"] = sum(by_year.get(y, 0) for y in (2024, 2025, 2026))
    out_of_range = {k: v for k, v in by_year.items() if not 2021 <= k <= 2026}
    reasons = []
    if meta_count == total_all or rec["n_2021_23"] + rec["n_2024_26"] == total_all:
        reasons.append("count equals unfiltered all-works total (filter dropped)")
    if out_of_range:
        reasons.append(f"years outside 2021-2026 returned ({out_of_range}): year filter ignored")
    rec["rejected"] = bool(reasons)
    rec["reject_reason"] = "; ".join(reasons) or None
    rec["top50"] = top_hits(query)
    return rec


def main() -> None:
    for p in (OUT_JSON, OUT_MD):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    fetched = datetime.now(timezone.utc).isoformat()
    unf = get(BASE)
    total_all = unf["meta"]["count"]
    print(f"unfiltered total works: {total_all}", flush=True)

    results: dict[str, list[dict]] = {}
    for key, qs in QUERIES.items():
        results[key] = []
        for q in qs:
            rec = count_query(q, total_all)
            results[key].append(rec)
            print(f"{key:4s} {q:60s} 21-23={rec.get('n_2021_23')} 24-26={rec.get('n_2024_26')} "
                  f"inst={rec.get('top50', {}).get('distinct_last_author_institutions')} "
                  f"rej={rec['rejected']}", flush=True)

    diags = []
    for quoted, spaced, bare in DIAGNOSTICS:
        row = {"phrase": quoted}
        for label, q in (("quoted", quoted), ("quoted_spaced", spaced), ("unquoted", bare)):
            u = url_for(q, group_by="publication_year")
            d = get(u)
            row[label] = {"query": q, "url": u,
                          "count_2021_2026": None if "_error" in d else d.get("meta", {}).get("count"),
                          "error": d.get("_error")}
        diags.append(row)
        print("diag", row["phrase"], {k: v["count_2021_2026"] for k, v in row.items() if k != "phrase"}, flush=True)

    per_cand = {}
    for key, recs in results.items():
        ok = [r for r in recs if not r["rejected"]]
        if not ok:
            per_cand[key] = {"crowding": None, "growth": None, "note": "both queries rejected"}
            continue
        best = max(ok, key=lambda r: r["n_2024_26"])
        per_cand[key] = {
            "crowding": best["n_2024_26"],
            "crowding_query": best["query"],
            "growth": round(best["n_2024_26"] / max(best["n_2021_23"], 1), 3),
            "n_rejected_queries": len(recs) - len(ok),
        }

    out = {
        "spec": "docs/phases/PHASE25P_SPEC.md Stage 1 step 2",
        "fetched_utc": fetched,
        "unfiltered_total_url": BASE,
        "unfiltered_total": total_all,
        "user_agent": HEADERS["User-Agent"],
        "institution_counting": (
            "last author = last entry of the work's authorships list; distinct OpenAlex "
            "institution IDs over the top-50 hits (all institutions of that authorship). "
            "Works whose last author has no institution ID are excluded from the distinct "
            "count and tallied in last_author_no_institution."
        ),
        "growth_definition": "2024-26 / max(2021-23, 1) of the query that sets crowding",
        "queries": results,
        "parse_diagnostics": diags,
        "per_candidate": per_cand,
    }
    OUT_JSON.write_text(json.dumps(out, indent=1))

    lines = [
        "# Phase 25P: OpenAlex crowding counts",
        "",
        f"Fetched {fetched} (UTC). Unfiltered total works: {total_all:,}. "
        "Spec: `docs/phases/PHASE25P_SPEC.md`, Stage 1 step 2. Raw responses: `openalex_counts.json`.",
        "",
        "Adherence = top-50 hits that have an abstract in OpenAlex and contain every quoted phrase in "
        "title+abstract (punctuation normalized), out of those with an abstract.",
        "",
        "| cand | query | 2021–23 | 2024–26 | inst. (top 50) | no-inst. last authors | adherence | rejected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, recs in results.items():
        for r in recs:
            t = r.get("top50", {})
            a = t.get("adherence", {})
            adh = f"{a.get('n_title_abstract_contains_all_phrases')}/{a.get('n_with_abstract')}" if a else "–"
            lines.append(
                f"| {key} | `{r['query']}` | {r.get('n_2021_23', '–')} | {r.get('n_2024_26', '–')} | "
                f"{t.get('distinct_last_author_institutions', '–')} | {t.get('last_author_no_institution', '–')} | "
                f"{adh} | {'YES: ' + r['reject_reason'] if r['rejected'] else 'no'} |")
    lines += ["", "## Per candidate", "", "| cand | crowding (2024–26) | growth | query |", "|---|---|---|---|"]
    for key, c in per_cand.items():
        lines.append(f"| {key} | {c['crowding']} | {c['growth']} | `{c.get('crowding_query')}` |")
    lines += ["", "## Parse diagnostics (2021–2026 totals)", "",
              "| phrase | quoted | quoted, spaces | unquoted |", "|---|---|---|---|"]
    for d in diags:
        lines.append(f"| `{d['phrase']}` | {d['quoted']['count_2021_2026']} | "
                     f"{d['quoted_spaced']['count_2021_2026']} | {d['unquoted']['count_2021_2026']} |")
    lines += ["", "## Sample titles (top 5 by relevance)", ""]
    for key, recs in results.items():
        for r in recs:
            lines.append(f"**{key}** `{r['query']}`")
            for s in r.get("top50", {}).get("sample_titles", []):
                lines.append(f"- {s['title']} ({s['year']})")
            lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
