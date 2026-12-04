# argument/

The MIRA argument as one computable object. See `SCHEMA.md`.

- `mira_argument.json`: the object (edit this; every view is derived from it)
- `engine.py`: credence, leverage, loops, contradictions, planner, layouts
- `build.py`: rebuild everything into `out/` (`python argument/build.py`; needs numpy, networkx, autograd)
- `out/atlas.html`: open in a browser; the main view

Rule: every new phase adds its nodes before it runs (question, data, methods, hypothetical claims it could move), then its results after. Rebuild and commit the JSON and `out/` together.
