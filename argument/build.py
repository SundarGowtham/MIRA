"""Rebuild every view of the argument object: python argument/build.py
Writes argument/out/{diagnostics,surface,atlas}.json, paper_spine.md, atlas.html, surface.html."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import engine
out = os.path.join(here, "out")
engine.main(os.path.join(here, "mira_argument.json"), out)
for tpl, data, name in [("atlas_template.html", "atlas.json", "atlas.html"), ("surface_template.html", "surface.json", "surface.html")]:
    t = open(os.path.join(here, tpl)).read()
    d = open(os.path.join(out, data)).read().replace("</", "<\\/")
    key = "__ATLAS__" if "__ATLAS__" in t else "__SURFACE__"
    open(os.path.join(out, name), "w").write(t.replace(key, d))
print("built", out)
