"""Render README.md from docs/README.template.md, filling every {{Macro}} from the paper's macro files.

    python src/analysis/render_readme.py          # write README.md
    python src/analysis/render_readme.py --check  # fail if README.md is out of date
Numbers therefore always equal the paper's (report/numbersfinal.tex), which is generated from results/.
"""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def macros():
    out = {}
    for f in ("report/numbersfinal.tex",):
        for name, val in re.findall(
            r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", (REPO / f).read_text(encoding="utf-8"), re.M
        ):
            v = val.replace("\\%", "%")
            v = v.replace("--", "–")
            v = re.sub(r"(\d)\\times10\^\{(-?\d+)\}", r"\1\\times10^{\2}", v)
            out[name] = v
    return out


def render():
    m = macros()
    tpl = (REPO / "docs" / "README.template.md").read_text(encoding="utf-8")
    missing = sorted({k for k in re.findall(r"\{\{(\w+)\}\}", tpl) if k not in m})
    if missing:
        raise SystemExit(f"README template uses undefined macros: {missing}")
    return re.sub(r"\{\{(\w+)\}\}", lambda x: m[x.group(1)], tpl)


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        ok = (REPO / "README.md").read_text(encoding="utf-8") == text
        print("README up to date" if ok else "README OUT OF DATE: run src/analysis/render_readme.py")
        sys.exit(0 if ok else 1)
    (REPO / "README.md").write_text(text, encoding="utf-8")
    print("wrote README.md")
