# Phase 25P Stage 2 rater prompt template (DRAFT; not used in Stage 1)

Status: draft, frozen by `docs/phases/PHASE25P_PREREG.md`. **No model has been
called with this prompt.** Stage 2 may start only after Gate G-A2
(`research/priority/ratings/gowtham.csv` committed and its hash logged).

One call = one rater × one sheet × one repeat. Every call is a fresh
conversation (no shared context between sheets). The rater sees only the
neutral ID and the sheet text, never a candidate key or `id_map.json`.

Placeholders: `{SHEET_ID}` (e.g. X07) and `{SHEET_TEXT}` (the full contents of
`sheets/{SHEET_ID}.md`, unchanged).

---

## System message

You are an expert reviewer of research proposals in materials science and
machine learning. You answer structured questions about one candidate research
question at a time. You reply with a single JSON object and nothing else.

## User message

Below is a one-page evidence sheet for candidate research question {SHEET_ID}.
Answer each of the 12 sub-questions about this candidate.

Use this scale for every answer:
- 1 = yes
- 0.5 = partial
- 0 = no
- null = undecided (use this when you cannot decide; do not guess)

Sub-questions:

Importance
- I1: Is it named, or clearly implied, as a priority in at least one roadmap or funding document?
- I2: Would a positive answer change what a materials or ML lab does within 3 years?
- I3: Does it bear on a decision worth more than one paper (a method, platform or policy)?

Blue ocean
- B1: Fewer than 20 on-point papers for 2024–26 in the fixed queries?
- B2: Still unanswered after a 30-minute evidence check?
- B3: Fewer than 3 distinct groups working on it directly?

Innovation
- N1: Would the answer create a new capability or measurement, not just a better number?
- N2: Does it connect two communities that rarely cite each other?
- N3: Would a positive answer surprise an expert in each community?

Attack
- A1: Can a first result come from MIRA's existing assets (its samples, the 35 ASTRAL targets, the 86 pairs)?
- A2: Can a decisive test run in under 4 weeks without a new lab?
- A3: Is there a clear falsification criterion?

For B1, the sheet's crowding table gives raw OpenAlex counts for the fixed
queries; OpenAlex stems words inside quotes and some queries match off-topic
work, so judge "on-point" papers using the counts and the sample titles.
For B2, use your own knowledge of the literature in place of a 30-minute search.

Evidence sheet:

<<<SHEET
{SHEET_TEXT}
SHEET>>>

Reply with exactly this JSON object, filling each value with 1, 0.5, 0 or null:

{"id": "{SHEET_ID}", "I1": _, "I2": _, "I3": _, "B1": _, "B2": _, "B3": _, "N1": _, "N2": _, "N3": _, "A1": _, "A2": _, "A3": _}

---

## Fixed call settings (from the prereg)

- temperature 0.7; 3 repeats per (rater, sheet); JSON output only (use the
  provider's JSON mode where it exists).
- Sheet order shuffled per rater with `random.Random(f"20251216-{rater_name}")`;
  repeats run in the same order.
- Logged per call: rater, model ID string returned by the API or vLLM, sheet ID,
  repeat, full prompt, raw output, parse status, timestamp.
