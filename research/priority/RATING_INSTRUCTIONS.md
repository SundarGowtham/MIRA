# Phase 25P rating instructions

You will rate 18 candidate research questions, X01–X18. Each has a one-page
sheet in `sheets/` (the `sheet` column of `rate_form.csv` links to it). Read
the sheet, then answer the 12 sub-questions below for that candidate.

**Answer scale** (one cell per sub-question):

| answer | meaning |
|---|---|
| `1` | yes |
| `0.5` | partial |
| `0` | no |
| *(blank)* | undecided |

Blanks are allowed and are excluded from the scores, not counted as 0. Use
them when you cannot decide; do not guess.

**How to save.** Copy `rate_form.csv` to `ratings/gowtham.csv`, fill in the
12 cells for every row, and do not change the `id`, `sheet` or header
columns. Then commit `ratings/gowtham.csv`. Stage 2 does not start until that
file is committed (Gate G-A2); its hash is logged when Stage 2 starts and the
file must not change afterwards.

**Stay blind until your ratings are committed.** Do not open `id_map.json`,
`candidates.yaml`, `sheet_sources.md`, `results/priority/`, or §1 of
`docs/phases/PHASE25P_PREREG.md`: each reveals which ID is which question key.

Rate each candidate on its own. Do not compare candidates or try to produce
a ranking; the ranking is computed later from everyone's answers.

## The 12 sub-questions (verbatim from the spec)

**Importance.**
- **I1**: Is it named, or clearly implied, as a priority in at least one roadmap or funding document?
- **I2**: Would a positive answer change what a materials or ML lab does within 3 years?
- **I3**: Does it bear on a decision worth more than one paper (a method, platform or policy)?

**Blue ocean.**
- **B1**: Fewer than 20 on-point papers for 2024–26 in the fixed queries?
- **B2**: Still unanswered after a 30-minute evidence check?
- **B3**: Fewer than 3 distinct groups working on it directly?

**Innovation.**
- **N1**: Would the answer create a new capability or measurement, not just a better number?
- **N2**: Does it connect two communities that rarely cite each other?
- **N3**: Would a positive answer surprise an expert in each community?

**Attack.**
- **A1**: Can a first result come from MIRA's existing assets (its samples, the 35 ASTRAL targets, the 86 pairs)?
- **A2**: Can a decisive test run in under 4 weeks without a new lab?
- **A3**: Is there a clear falsification criterion?

*Note for B1:* the crowding table on each sheet gives the raw OpenAlex
counts for the fixed queries. OpenAlex stems words inside quoted phrases, and
some queries match off-topic work (see the sample titles), so "on-point"
papers may be fewer than the raw count. Judge B1 on-point, using the counts
and titles as evidence.
