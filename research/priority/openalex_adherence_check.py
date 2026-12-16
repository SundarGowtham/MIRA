"""Phase 25P Stage 1, step 2 follow-up: does OpenAlex honor the quoted phrases?

openalex_counts.py found low strict phrase adherence in the top-50 hits for some
queries. This re-fetches the same top-50 hits (same URLs as openalex_counts.json)
and checks each hit's title+abstract three ways:
  strict  : every quoted phrase appears verbatim (punctuation -> space)
  stemmed : every phrase appears after crude suffix stemming of both sides
            (s/es/ing/ed/ly), i.e. what a stemming phrase index would accept
  words   : every word of every phrase appears somewhere, in any order
For hits failing `stemmed`, logs which phrase is missing and a title.
Descriptive only: it does not change any count in openalex_counts.json.

Output (new file; refuses to overwrite): results/priority/openalex_adherence.json
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openalex_counts import QUERIES, abstract_text, get, url_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/priority/openalex_adherence.json"


def toks(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def stem(w: str) -> str:
    for suf in ("ings", "ing", "ies", "es", "ed", "ly", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def main() -> None:
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    out = {"fetched_utc": datetime.now(timezone.utc).isoformat(), "queries": {}}
    for key, qs in QUERIES.items():
        for q in qs:
            phr = re.findall(r'"([^"]+)"', q)
            url = url_for(q, per_page=50, sort="relevance_score:desc",
                          select="id,title,abstract_inverted_index")
            data = get(url)
            if "_error" in data:
                out["queries"][q] = {"candidate": key, "url": url, "error": data}
                continue
            n_abs = strict = stemmed = words = 0
            misses = []
            for w in data.get("results", []):
                ab = abstract_text(w.get("abstract_inverted_index"))
                if ab is None:
                    continue
                n_abs += 1
                t = toks((w.get("title") or "") + " " + ab)
                ts = [stem(x) for x in t]
                tset = set(ts)
                s_ok = all(contains(t, toks(p)) for p in phr)
                st_ok = all(contains(ts, [stem(x) for x in toks(p)]) for p in phr)
                w_ok = all(stem(x) in tset for p in phr for x in toks(p))
                strict += s_ok
                stemmed += st_ok
                words += w_ok
                if not st_ok and len(misses) < 3:
                    missing = [p for p in phr if not contains(ts, [stem(x) for x in toks(p)])]
                    misses.append({"title": w.get("title"), "id": w.get("id"),
                                   "missing_phrases": missing, "all_words_present": w_ok})
            out["queries"][q] = {"candidate": key, "url": url, "n_with_abstract": n_abs,
                                 "strict": strict, "stemmed": stemmed, "all_words": words,
                                 "examples_failing_stemmed": misses}
            print(f"{key:4s} {q:60s} abs={n_abs} strict={strict} stemmed={stemmed} words={words}",
                  flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
