"""Phase 25P Stage 1, steps 1 and 3: candidates, neutral IDs, evidence sheets, rating form.

Spec: docs/phases/PHASE25P_SPEC.md. Reads the OpenAlex counts written by
openalex_counts.py (run first). Writes, refusing to overwrite anything:
  research/priority/candidates.yaml
  research/priority/id_map.json          (key -> neutral ID; logged, not rater-facing)
  research/priority/sheets/X01.md ... X18.md
  research/priority/rate_form.csv
  research/priority/ratings/.gitkeep

Neutral IDs: keys in spec-table order, random.Random(2512).shuffle(keys);
the i-th key after the shuffle gets ID X{i+1:02d}.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNTS = ROOT / "results/priority/openalex_counts.json"
SEED = 2512
SUBQ = ["I1", "I2", "I3", "B1", "B2", "B3", "N1", "N2", "N3", "A1", "A2", "A3"]

# Spec table, verbatim, in table order.
TABLE = [
    ("M1", "When a trained scientific generator never writes a better recipe, is the missing piece absent from the model, present but never joined to the target, or known but never said, and what structured outside supply closes the gap?",
     "MIRA 23A/23B: 17 of 18 never-written ASTRAL sets blocked by one precursor; 15 of 17 written for other targets; element-filtered swap recovers 8/18, LLM mutation 1/18, unfiltered 0/18. Adjacent: Gekhman et al. 2025 (hidden knowledge); Allen-Zhu & Li (stored vs extractable); Swanson 1986 (ABC); Schaper & Louis 2014 (arrival of the frequent)."),
    ("Q0", "Can a model of synthesis innovate, writing recipes that are both new and better in the lab?",
     "MIRA 22D, 23A, 24. Adjacent: Simonton 2012; Boden."),
    ("Q2", "Where can new recipes come from: training, search or outside data?",
     "MIRA 20, 22A, 22C, 23."),
    ("Q3", "Does any judge (model, rule, physics) agree with the lab on which recipe is better?",
     "MIRA 24 (86 matched pairs; no evidence any beats chance; \"pick the hotter\" 0.771). van Tilborg et al. 2026 (0.72, temperature-driven)."),
    ("Q8", "Where do new precursors (atoms) come from?",
     "MIRA 23A/23B: 17 of 18 never-written ASTRAL sets blocked by one precursor; 15 of 17 written for other targets; element-filtered swap recovers 8/18, LLM mutation 1/18, unfiltered 0/18."),
    ("C1", "Does RL expand a model's capability boundary or only sharpen it?",
     "Yue et al. NeurIPS 2025; ProRL 2025; MIRA 20, 22C."),
    ("C2", "Where does genuine novelty come from in scientific generators: selection or variation?",
     "Replicator = Bayes identity (Harper 2009; Shalizi 2009); Wagner 2014; MIRA 22A (63% combinations, 37% new atoms)."),
    ("C3", "Do scientific generators hold knowledge they do not express?",
     "Gekhman et al. 2025 (40% gap); MIRA: KPO3 in 141 traces, never in the answer."),
    ("C4", "Can a generator write synthesis routes that a robot lab proved better than the textbook?",
     "Chen et al. Nature Synthesis 2024 (ASTRAL); Prein et al. 2025; Kim, Jung & Schrier 2024; MIRA 22D."),
    ("C5", "Can any judge recognize a better experiment before it is run?",
     "van Tilborg et al. 2026; MIRA 24."),
    ("C6", "Does training on the literature trap models in conventional practice, and how do they escape?",
     "Jia et al. Nature 2019; Sun & David 2025; MIRA: corpus SFT hits 7/35 → 2/35."),
    ("C7", "How should innovation in a generative model be defined and measured (new × better)?",
     "Uzzi 2013; CD index; MIRA innovation matrix."),
    ("C8", "Can a learned world model of solid-state reactions serve as the judge?",
     "ReactCA 2024; McDermott reaction networks; Precursor Genome (Walters et al. 2026)."),
    ("C9", "Has science slowed, and can machines change how questions are asked?",
     "Park et al. 2023; Holst et al. 2026; Bloom et al. 2020."),
    ("C10", "Can literature-based discovery find new materials or routes?",
     "Swanson 1986; Tshitoyan et al. 2019; Sourati & Evans 2023."),
    ("C11", "Do models leave their own A–B–C links unjoined (Swanson inside the weights)?",
     "\"Two-hop curse\" line; MIRA 23A."),
    ("C12", "What happens to items a model mentions in its reasoning but drops from its answer?",
     "CoT-faithfulness work (Turpin et al. 2023); MIRA KPO3."),
    ("C13", "Can a computable map of a project's argument steer research?",
     "MIRA `argument/`; Sourati & Evans 2023."),
]
# Spec note: Q8's evidence cell reads "MIRA 23A/23B as in M1"; it is expanded to
# M1's MIRA sentence (without M1's "Adjacent" literature, which the Q8 cell does
# not cite) so the sheet does not point at another candidate's key.

# Scope notes for numbers whose wording on its own could mislead. Each is
# sourced in sheet_sources.md. Keyed by candidate; shown under "Notes on the numbers".
SCOPE_NOTES = {
    "Q3": "86 = decisive comparisons at matched temperature (Precursor Genome). "
          "0.771 = agreement of \"pick the hotter recipe\" across temperatures "
          "(345 decisive comparisons), where temperature, not precursor choice, "
          "decides most outcomes.",
    "C3": "141 = reasoning traces for one target (KNiPO4) out of 1,024 Base "
          "samples that mention KPO3; none of the 1,011 parsed answers for that "
          "target lists KPO3 as a precursor.",
    "C6": "Rule-picked ASTRAL hits out of 35 targets, 32 samples each: Base 7/35, "
          "after SFT on the literature corpus 2/35.",
    "C12": "KPO3: mentioned in 141 of Base's reasoning traces for KNiPO4, never "
           "listed in the answer for that target.",
    "M1": "\"Never-written\" = absent from 1,024 Base samples per target.",
    "Q8": "\"Never-written\" = absent from 1,024 Base samples per target.",
}

FOOTER = """---
*About the references.* "MIRA" is a research project that fine-tunes an
8-billion-parameter language model to write solid-state synthesis recipes
(precursors plus heating steps) and compares them with robot-lab data.
"ASTRAL" is a set of 35 targets for which a robot lab found a precursor set
that beats the textbook route. "Base" is the model before any MIRA training.
Codes such as "22A" or "24" refer to MIRA's internal phase reports.
Crowding counts are OpenAlex works whose title or abstract matches every
quoted phrase. OpenAlex stems words inside quotes (e.g. "faithfulness" also
matches "faithful"), so some counted works are off-topic; the sample titles
show what a query actually finds. 2026 is a partial year."""


def die_if_exists(p: Path) -> None:
    if p.exists():
        sys.exit(f"refusing to overwrite {p}")


def main() -> None:
    sheets_dir = HERE / "sheets"
    outs = [HERE / "candidates.yaml", HERE / "id_map.json", HERE / "rate_form.csv",
            HERE / "ratings/.gitkeep"] + [sheets_dir / f"X{i:02d}.md" for i in range(1, 19)]
    for p in outs:
        die_if_exists(p)
    counts = json.loads(COUNTS.read_text())

    keys = [k for k, _, _ in TABLE]
    assert len(keys) == 18 and len(set(keys)) == 18
    shuffled = list(keys)
    random.Random(SEED).shuffle(shuffled)
    id_of = {k: f"X{i + 1:02d}" for i, k in enumerate(shuffled)}

    (HERE / "id_map.json").write_text(json.dumps({
        "seed": SEED,
        "method": "random.Random(2512).shuffle(keys in spec-table order); i-th shuffled key -> X{i+1:02d}",
        "table_order": keys,
        "key_to_id": id_of,
        "id_to_key": {v: k for k, v in id_of.items()},
        "note": "Not rater-facing. Raters see only neutral IDs.",
    }, indent=1) + "\n")

    cands = []
    for k, q, ev in TABLE:
        recs = counts["queries"][k]
        pc = counts["per_candidate"][k]
        cands.append({
            "key": k, "id": id_of[k], "question": q, "evidence": ev,
            "scope_note": SCOPE_NOTES.get(k),
            "queries": [{"query": r["query"], "n_2021_23": r["n_2021_23"], "n_2024_26": r["n_2024_26"],
                         "distinct_last_author_institutions_top50":
                             r["top50"]["distinct_last_author_institutions"],
                         "rejected": r["rejected"]} for r in recs],
            "crowding": pc["crowding"], "growth": pc["growth"],
        })
    (HERE / "candidates.yaml").write_text(
        "# Phase 25P candidates (spec table, verbatim). Not rater-facing: contains keys.\n"
        f"# Neutral IDs from random.Random({SEED}).shuffle over table order; counts from "
        f"results/priority/openalex_counts.json (fetched {counts['fetched_utc']}).\n"
        + yaml.safe_dump(cands, sort_keys=False, allow_unicode=True, width=100))

    sheets_dir.mkdir(exist_ok=True)
    for c in cands:
        lines = [f"# {c['id']}", "", "## Question", "", c["question"], "",
                 "## Evidence", "", c["evidence"], ""]
        if c["scope_note"]:
            lines += ["*Notes on the numbers:* " + c["scope_note"], ""]
        lines += ["## Crowding (OpenAlex, title or abstract)", "",
                  "| query | 2021–23 | 2024–26 | distinct last-author institutions, top 50 |",
                  "|---|---|---|---|"]
        for r in c["queries"]:
            lines.append(f"| `{r['query']}` | {r['n_2021_23']} | {r['n_2024_26']} | "
                         f"{r['distinct_last_author_institutions_top50']} |")
        lines += ["", f"Crowding (larger 2024–26 count): **{c['crowding']}**. "
                      f"Growth (2024–26 ÷ 2021–23 of that query): **{c['growth']}**.", "",
                  "Top 3 titles per query:", ""]
        for r in counts["queries"][c["key"]]:
            titles = [s for s in r["top50"]["sample_titles"][:3]]
            lines.append(f"- `{r['query']}`: " + ("; ".join(
                f"*{(s['title'] or '').strip()}* ({s['year']})" for s in titles) or "no hits"))
        lines += ["", FOOTER, ""]
        (sheets_dir / f"{c['id']}.md").write_text("\n".join(lines))

    with (HERE / "rate_form.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sheet"] + SUBQ)
        for i in range(1, 19):
            xid = f"X{i:02d}"
            w.writerow([xid, f"sheets/{xid}.md"] + [""] * len(SUBQ))

    (HERE / "ratings").mkdir(exist_ok=True)
    (HERE / "ratings/.gitkeep").write_text("")
    print("ids:", id_of)


if __name__ == "__main__":
    main()
