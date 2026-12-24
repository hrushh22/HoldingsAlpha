"""Render the results folder into one static page.

python scripts/build_site.py --results results --out docs/results.html

The report, labs and archive pages in docs/ are hand written. This script only writes the All results page.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

PAGES = [
    ("v1_volatility.md", "Volatility forecasting: deep models against HAR"),
    ("v1c_desk_vol.md", "Volatility forecasts inside the desk risk layer"),
    ("m1_orderflow.md", "Order flow: short horizon prediction and tradability"),
    ("d1_deep_hedging.md", "Deep hedging with transaction costs"),
    ("desk_backtest_gru.md", "Agentic desk backtest"),
    ("lookahead_audit.md", "Look-ahead audit of the local model"),
    ("kronos_vs_gru.md", "Foundation model against ridge and GRU"),
    ("c1_funding_carry.md", "Crypto: funding forecasts and carry"),
    ("ladder.md", "Equities: model ladder"),
    ("h1_exploratory.md", "Equities: factor controlled signals"),
    ("pilot.md", "Equities: pilot"),
    ("u1_transformer.md", "Deep learning: cross-sectional transformer"),
    ("u2_decision.md", "Portfolios: two-stage versus end-to-end"),
    ("c2_surface.md", "Crypto: options surface snapshot"),
    ("c3_microstructure.md", "Crypto: lead-lag and order flow"),
    ("c4_defi.md", "Crypto: DeFi arbitrage and fees"),
    ("u4_flows.md", "Equity: fund flow pressure"),
    ("coverage.md", "Data coverage and survivorship"),
    ("conformal.md", "Conformal coverage"),
    ("preregistration.md", "Preregistration"),
]

CSS = """
:root{color-scheme:light;--bg:#fff;--fg:#191919;--muted:#5c5c5c;--grid:#ebebeb;--card:#f6f6f6;--line:#d6d6d6;--link:#1757ac}
@media(prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#191919;--fg:#efefef;
--muted:#a3a3a3;--grid:#2c2c2c;--card:#232323;--line:#444;--link:#84b9f3}}

:root[data-theme="dark"]{color-scheme:dark;--bg:#191919;--fg:#efefef;--muted:#a3a3a3;--grid:#2c2c2c;--card:#232323;--line:#444;--link:#84b9f3}
*{box-sizing:border-box}
body{margin:0;font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--fg);background:var(--bg)}
a{color:var(--link)}
header.top{border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:20}
nav.main{max-width:64rem;margin:0 auto;padding:.65rem 1rem;display:flex;gap:1.1rem;align-items:center;flex-wrap:wrap}
nav.main a{text-decoration:none}nav.main a:hover{text-decoration:underline}
nav.main .brand{font-weight:700;margin-right:auto;color:var(--fg)}
nav.main a[aria-current="page"]{color:var(--fg);font-weight:600}


button{font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:6px;
padding:.3rem .75rem;cursor:pointer}
main{max-width:64rem;margin:0 auto;padding:1rem 1rem 4rem}h1{font-size:2rem;line-height:1.2;margin:1.6rem 0 .4rem}
h2{font-size:1.35rem;margin:2.6rem 0 .5rem;padding-top:.8rem;border-top:1px solid var(--line)}
h3{margin-top:1.4rem;font-size:1.1rem}
h4{margin-top:1.2rem}
table{border-collapse:collapse;margin:1rem 0;font-size:.9rem;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--grid);padding:.32rem .55rem;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{background:var(--card);font-weight:600}
.note{background:var(--card);border-left:4px solid var(--muted);padding:.6rem .9rem;border-radius:6px}
.toc{columns:2;padding-left:1.1rem}@media(max-width:40rem){.toc{columns:1}}
svg{max-width:100%;height:auto}svg text{fill:var(--fg)}
footer{max-width:64rem;margin:0 auto;padding:1rem;color:var(--muted);font-size:.85rem;border-top:1px solid var(--line)}
"""

NAV = (
    '<header class="top"><nav class="main" aria-label="Main"><a class="brand" href="index.html">HoldingsAlpha</a>'
    '<a href="index.html">Report</a><a href="demo.html">Labs</a><a href="research.html">Archive</a>'
    '<a href="results.html" aria-current="page">All results</a><a href="https://github.com/hrushh22/HoldingsAlpha">GitHub</a>'
    '<button id="theme" type="button" aria-label="Switch between light and dark theme">Theme</button></nav></header>'
)

THEME_JS = (
    "(function(){var d=document.documentElement,s=null;try{s=localStorage.getItem('theme')}catch(e){}"
    "if(s)d.setAttribute('data-theme',s);document.getElementById('theme').addEventListener('click',function(){"
    "var n=getComputedStyle(d).colorScheme==='dark'?'light':'dark';d.setAttribute('data-theme',n);"
    "try{localStorage.setItem('theme',n)}catch(e){}})})();"
)


def inline(text: str) -> str:
    return html.escape(text)


def render(md: str, shift: int = 1) -> str:
    out: list[str] = []
    para: list[str] = []
    rows: list[list[str]] = []
    bullets: list[str] = []

    def flush() -> None:
        nonlocal para, rows, bullets
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para = []
        if rows:
            head, body = rows[0], [r for r in rows[2:]]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>")
            for r in body:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            out.append("</table>")
            rows = []
        if bullets:
            out.append("<ul>" + "".join(f"<li>{inline(b)}</li>" for b in bullets) + "</ul>")
            bullets = []

    for line in md.splitlines():
        if not line.strip():
            flush()
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#")) + shift
            out.append(f"<h{min(level, 6)}>{inline(line.lstrip('# '))}</h{min(level, 6)}>")
        elif line.startswith("|"):
            if para or bullets:
                flush()
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif line.startswith("- "):
            if para or rows:
                flush()
            bullets.append(line[2:])
        elif line.startswith("  ") and bullets:
            bullets[-1] += " " + line.strip()
        else:
            if rows or bullets:
                flush()
            para.append(line.strip())
    flush()
    return "\n".join(out)


def bars(title: str, labels: list[str], series: dict[str, list[float]]) -> str:
    """Grouped bar chart as inline SVG."""
    w, h, pad = 640, 260, 40
    vals = [v for s in series.values() for v in s]
    lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
    span = (hi - lo) or 1.0
    colors = ["#257de0", "#f47230", "#00a383"]
    gw = (w - 2 * pad) / len(labels)
    bw = gw * 0.8 / len(series)
    y0 = pad + (hi / span) * (h - 2 * pad)
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    parts.append(f'<line x1="{pad}" x2="{w - pad}" y1="{y0:.1f}" y2="{y0:.1f}" stroke="#888"/>')
    for i, lab in enumerate(labels):
        for j, vs in enumerate(series.values()):
            v = vs[i]
            bh = abs(v) / span * (h - 2 * pad)
            x = pad + i * gw + gw * 0.1 + j * bw
            y = y0 - bh if v >= 0 else y0
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{colors[j % 3]}"/>')
        parts.append(
            f'<text x="{pad + i * gw + gw / 2:.1f}" y="{h - 12}" font-size="11" text-anchor="middle" '
            f'fill="currentColor">{html.escape(lab)}</text>'
        )
    for j, name in enumerate(series):
        parts.append(
            f'<rect x="{pad + j * 190}" y="6" width="10" height="10" fill="{colors[j % 3]}"/>'
            f'<text x="{pad + j * 190 + 14}" y="15" font-size="11" fill="currentColor">{html.escape(name)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def table_rows(md: str, first_header: str) -> tuple[list[str], list[list[str]]]:
    lines = md.splitlines()
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0] == first_header:
            head = cells
            rows = []
            for r in lines[i + 2 :]:
                if not r.startswith("|"):
                    break
                rows.append([c.strip() for c in r.strip().strip("|").split("|")])
            return head, rows
    return [], []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    body = [
        "<h1>All results</h1>",
        '<p class="note">Every results page in the repository rendered as written. '
        "The preregistered studies come first and the earlier equity research track follows. "
        'Each page lists its own limits. The <a href="index.html">report</a> summarises the main findings '
        'and the <a href="demo.html">labs</a> let you explore them.</p>',
    ]
    charts = []
    c1 = a.results / "c1_funding_carry.md"
    if c1.exists():
        head, rows = table_rows(c1.read_text(), "Year")
        if rows:
            charts.append(
                bars(
                    "Carry return by year",
                    [r[0] for r in rows],
                    {head[k]: [float(r[k] or 0) for r in rows] for k in range(1, len(head))},
                )
            )
    lad = a.results / "ladder.md"
    if lad.exists():
        head, rows = table_rows(lad.read_text(), "Model")
        if rows:
            idx = head.index("Net Sharpe")
            charts.append(
                bars("Net Sharpe by model", [r[0] for r in rows], {"Net Sharpe": [float(r[idx]) for r in rows]})
            )
    body += charts
    present = [(n, t) for n, t in PAGES if (a.results / n).exists()]
    toc = "".join(
        f'<li><a href="#{re.sub(r"[^a-z0-9]+", "-", t.lower())}">{html.escape(t)}</a></li>' for _, t in present
    )
    body.insert(2, f'<ul class="toc">{toc}</ul>')
    for name, title in present:
        p = a.results / name
        body.append(f'<section id="{re.sub(r"[^a-z0-9]+", "-", title.lower())}">{render(p.read_text())}</section>')
    doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>HoldingsAlpha: all results</title>'
        f"<style>{CSS}</style></head><body>{NAV}<main>{''.join(body)}</main>"
        "<footer>HoldingsAlpha. Rendered from the results folder. Demo mode: stored results only.</footer>"
        f"<script>{THEME_JS}</script></body></html>"
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(doc)
    print(a.out, len(doc))


if __name__ == "__main__":
    main()
