"""Inline the pipeline's PNGs into the report template as data URIs.

The published artifact must be self-contained — no external asset requests are
allowed — so the figures are embedded rather than linked.

Writes two copies of the same page:
  report/index.html  canonical output (the published Artifact tracks this path)
  docs/index.html    what GitHub Pages serves

    .venv\\Scripts\\python.exe report/build_report.py
"""

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = {"{{EQUITY_PNG}}": "equity.png", "{{REGIMES_PNG}}": "regimes.png"}


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    html = (REPORT / "template.html").read_text(encoding="utf-8")

    for token, name in FIGURES.items():
        png = ROOT / "outputs" / name
        if not png.exists():
            sys.exit(f"missing {png} — run main.py first")
        html = html.replace(token, data_uri(png))
        print(f"  embedded {name} ({png.stat().st_size / 1024:,.0f} KB)")

    if "{{" in html:
        sys.exit("unsubstituted placeholder left in template")

    out = REPORT / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"\n  wrote {out} ({out.stat().st_size / 1024:,.0f} KB)")

    # GitHub Pages serves from docs/ on the default branch.
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "index.html").write_text(html, encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    print(f"  wrote {docs / 'index.html'}")


if __name__ == "__main__":
    main()
