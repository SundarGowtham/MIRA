# The MIRA argument object

*v0.1, 2026-12-03. Files: `mira_argument.json` (the object), `engine.py` (the computations), `viewer_template.html` (the 3D view). Run: `python argument/engine.py argument/mira_argument.json argument/out`.*

The argument is one typed graph. Flowcharts and Mermaid are 2D shadows of it; the 3D view is one projection; the paper outline is one traversal. Everything else is computed from the JSON.

## 1. Components

| # | component | what it is | where |
|---|---|---|---|
| 1 | **Object** | typed graph: 10 node kinds, 15 edge kinds, every node dated and sourced | `mira_argument.json` |
| 2 | **Geometry** | an embedding with meaningful axes (below); one projection of the object | `engine.embed` |
| 3 | **Credence field** | how strongly evidence holds each claim up; differentiable | `engine.Arg.credences` |
| 4 | **Leverage** | gradient of headline credence w.r.t. every judgment call (edge strength, data quality, bug severity, assumption risk) | `engine.leverage` (autograd) |
| 5 | **Topology** | revisit classes per question, directed loops, cracks, re-proposed experiments, reuse of known confounds, restated claims, recurring bug classes | `engine.revisits`, `flags`, `topology` |
| 6 | **Planner** | swing of each planned experiment: how far its two outcomes would move the claims apart | `engine.swings` |
| 7 | **Clock** | the object replayed by date: credence over time, movement per experiment | `engine.trajectory` |
| 8 | **Paper compiler** | traversal of the claim tree into an outline with evidence, caveats and limits | `engine.paper_spine` |
| 9 | **Update protocol** | the rules below; the engine flags violations | this file |

## 2. Node kinds

`question` (IBIS issue) · `experiment` (status: done, running, planned, cancelled) · `result` (verdict: pass, fail, finding, mixed, untestable, withdrawn; `q` = the question it answers) · `claim` (role: thesis, headline, supporting, candidate) · `dataset` (lab_truth, unit, n_units, n_chem, quality) · `method` · `assumption` (risk, removable) · `bug` (class; optional taints_dataset, resolution) · `literature`.

## 3. Edge kinds

`asks` X→Q · `yields` X→R · `uses` X→D/M · `supports`/`attacks` R/L→C (w) · `requires` C→parent C · `assumes` C→A · `invalidates` B→R (sev) · `repairs` X→B · `motivates` R→Q · `subquestion` Q→Q · `raises`, `found`, `explains` (bug bookkeeping).

## 4. Geometry (the 3D view)

- x: inside the model ← → outside the model
- z: our own instrument ← → lab truth
- y (up): for experiments and data, evidence scale = log10(1 + Σ quality-weighted lab units) + ½·log10(1 + chemistries); for claims, credence (the gold canopy)
- each question is a point; its experiments orbit it in date order, at the height of their evidence. A **flat ring is a circle; a rising helix is a spiral.**

## 4b. The surface (the main view)

`engine.surface()` writes `surface.json`; `surface_template.html` draws it.

- One lobe per top-level question (nodes with `short`), spaced evenly in the order of their direction in the (inside/outside, instrument/lab) plane.
- Height = date. Radius of a lobe = sqrt of its evidence base: log10(1 + quality-weighted independent units; lab outcomes count fully, internal samples at 1%) + ½·log10(1 + lab chemistries), from the union of data used so far. New data swells a lobe; returns on the same data leave it flat.
- Color = credence of the lobe's claim (`claim` on the question) on that date, replayed with what was known then.
- Dots: black = new data, gray = same data, red = circle.
- A horizontal cut is the argument on one date. The slice stacks the cuts from the 1st of each month: coinciding rings mean no new evidence. The dashed outline is the shape after the planned steps.

## 4c. The atlas (main page)

One object, four charts, glued by selection (click anything; every chart follows). Template: `atlas_template.html`; data: `atlas.json` from `engine.atlas()`.

1. **Object.** The surface (4b) plus the claim canopy above it: claims hang by depth (thesis at the apex), colored by credence; threads run from each claim down to the date and lobe of the results that hold it (green) or pull on it (red); bugs are dark red marks on the surface.
2. **Blueprint.** The claim graph read left to right: thesis and roots → claims → evidence → bugs (Lean-blueprint style: a fixed legend, color = credence, hollow = cracked evidence).
3. **Loops.** One lane per question over time; arcs join returns, colored by revisit class (red = circle). Hollow = planned, × = cancelled.
4. **Contradictions and repeats.** From `engine.tensions()`: a claim pulled both ways by our own evidence; reversals (an earlier and a later source pulling one claim in opposite directions), resolved if the earlier source is cracked or the later one is a declared repair, otherwise standing; plus re-proposals, confound reuse, restated claims and recurring bug classes.

## 5. Credence (bookkeeping, not truth)

Effective weight of an evidence edge = w × data quality × size factor × (1 − confound taint) × Π(1 − bug severity). Leaf claim: σ(2·Σ signed weights). Parent claim: product of its children (all must hold) × its own evidence term if any. Each assumed premise multiplies by (1 − risk). The numbers rank and compare; they are not probabilities that a claim is true. Every strength, quality, severity and risk is a judgment call in the JSON, and the leverage table says which of them the paper is most sensitive to.

## 6. Revisit classes

first · **spiral** (new unit, or new data that is deeper) · **shift** (new data, same depth) · **repair** (declares the bug it repairs) · **tight** (same data, new method or a new kind of answer) · **circle** (same data, and same methods or a repeated negative). For lab questions only lab-truth data counts as new. Planned steps are judged against completed history.

## 7. Update protocol

1. Every new phase adds its nodes before it runs: the question it asks, the data and methods it uses, the claims it could move (as `hypothetical`), and any bug it repairs.
2. Run the engine. If the planned step classifies as **circle**, or its swing is below every alternative's, it needs a written reason to run.
3. After it runs: add results (with `q`), evidence edges, and any bugs found (with what they invalidate). Rerun; commit the JSON and the outputs together.
4. A question is never re-asked without one of: new data, a new unit, a declared repair, or a new method whose answer could differ.
