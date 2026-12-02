#!/usr/bin/env python
"""Gate S (Stage 0): parse rate of one generation of 22A children on 4 targets
must be >= 0.70. Writes results/phase22/gate_s.json. Exit 2 (gate failed) with
5 example outputs in runs/phase22/gate_s/failed_examples.txt otherwise."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.phase22_common import OUT_DIR, STAGE_DIR, notify, provenance  # noqa: E402

BAR = 0.70


def main():
    d = STAGE_DIR / "gate_s"
    kids = [json.loads(l) for l in (d / "F.jsonl").open() if l.strip()]
    gen0 = [json.loads(l) for l in (d / "gen0.jsonl").open() if l.strip()]
    rate = sum(r["parsed"] for r in kids) / len(kids)
    by_t = {}
    for r in kids:
        b = by_t.setdefault(r["target"], {"n": 0, "parsed": 0, "valid": 0, "copies_parent": 0,
                                          "selection": r["selection"]})
        b["n"] += 1; b["parsed"] += r["parsed"]; b["valid"] += r["valid"]
        if r["parents"] and r["recipe"] and any(p["recipe"] == r["recipe"] for p in r["parents"]):
            b["copies_parent"] += 1
    gen_minutes = None
    doc = {**provenance(require_commit=False), "gate": "S", "bar": BAR, "n_children": len(kids),
           "parse_rate": rate, "valid_rate": sum(r["valid"] for r in kids) / len(kids),
           "gen0_parse_rate": sum(r["parsed"] for r in gen0) / len(gen0),
           "median_child_tokens": sorted(r["n_tokens"] for r in kids)[len(kids) // 2],
           "median_child_prompt_tokens": sorted(r["prompt_tokens"] for r in kids)[len(kids) // 2],
           "clipped_children": sum(r["clipped"] for r in kids), "by_target": by_t, "pass": rate >= BAR}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate_s.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "by_target"}, indent=1))
    if rate < BAR:
        bad = [r for r in kids if not r["parsed"]][:5] or kids[:5]
        (d / "failed_examples.txt").write_text("\n\n=====\n\n".join(r["completion"][-3000:] for r in bad))
        notify(f"MIRA phase22 Gate S FAILED: children parse {rate:.2f} < {BAR}. 5 examples in "
               f"runs/phase22/gate_s/failed_examples.txt")
        sys.exit(2)
    notify(f"MIRA phase22 Gate S passed: children parse {rate:.2f} (n={len(kids)})")


if __name__ == "__main__":
    main()
