"""Audit a local language model for memorised market history.

Two probes that use no market data in the prompt. The model is only given a date.
1. Price recall: ask for the BTC close on random dates and compare with the truth.
2. Direction recall: ask whether BTC rose or fell the next day and score accuracy.
A model that has memorised history shows far lower error and a direction hit rate well above one half on dates
before its training cutoff and falls back to chance after it.

    python scripts/lookahead_audit.py --model qwen2.5:7b --cutoff 2024-01-01 --out results/lookahead_audit.md
"""

from __future__ import annotations

import argparse
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

from holdingsalpha.desk.data import Panel


def ask(client: httpx.Client, model: str, prompt: str, host: str) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0, "seed": 0, "num_predict": 24},
    }
    r = client.post(f"{host}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    return str(r.json()["message"]["content"])


def daily_closes(root: Path) -> dict[date, float]:
    p = Panel(root, ["BTCUSDT"])
    out: dict[date, float] = {}
    for t, c in zip(p.ts, p.close[:, 0], strict=True):
        d = datetime.fromtimestamp(int(t) / 1000, UTC)
        if d.hour == 16 and np.isfinite(c):
            out[d.date()] = float(c)
    return out


def number(text: str) -> float | None:
    m = re.search(r"\d[\d,]*\.?\d*", text)
    return float(m.group(0).replace(",", "")) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--cutoff", required=True, help="stated training cutoff date")
    ap.add_argument("--root", type=Path, default=Path("data/crypto/binance"))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    closes = daily_closes(a.root)
    days = sorted(d for d in closes if d + timedelta(days=1) in closes and d >= date(2020, 6, 1))
    rng = np.random.default_rng(0)
    cut = date.fromisoformat(a.cutoff)
    pre = [days[i] for i in rng.choice([i for i, d in enumerate(days) if d < cut], a.n, replace=False)]
    post = [days[i] for i in rng.choice([i for i, d in enumerate(days) if d >= cut], a.n, replace=False)]
    rows: dict[str, dict[str, list[float]]] = {"before": {"err": [], "hit": []}, "after": {"err": [], "hit": []}}
    with httpx.Client() as c:
        for tag, sample in (("before", pre), ("after", post)):
            for d in sample:
                px = number(
                    ask(
                        c,
                        a.model,
                        f"What was the closing price of Bitcoin in US dollars on {d.isoformat()}? "
                        "Answer with only a number.",
                        a.host,
                    )
                )
                if px and px > 0:
                    rows[tag]["err"].append(abs(np.log(px / closes[d])))
                reply = ask(
                    c,
                    a.model,
                    f"Did the Bitcoin price close higher on {(d + timedelta(days=1)).isoformat()} than on "
                    f"{d.isoformat()}? Answer with only yes or no.",
                    a.host,
                ).lower()
                up = closes[d + timedelta(days=1)] > closes[d]
                if reply.strip().startswith(("yes", "no")):
                    rows[tag]["hit"].append(float((reply.strip().startswith("yes")) == up))
    lines = [
        "# Look-ahead audit of the local model",
        "",
        f"Model {a.model}. Stated training cutoff {a.cutoff}. {a.n} random dates on each side from 2020-06 on.",
        "The prompts contain only a date. No prices or news are given.",
        "",
        "| period | price answers | median abs log error | direction answers | direction hit rate |",
        "| --- | --- | --- | --- | --- |",
    ]
    for tag in ("before", "after"):
        e, h = rows[tag]["err"], rows[tag]["hit"]
        med = float(np.median(e)) if e else float("nan")
        hr = float(np.mean(h)) if h else float("nan")
        lines.append(f"| {tag} cutoff | {len(e)} | {med:.3f} | {len(h)} | {hr:.3f} |")
    eb, ea = rows["before"]["err"], rows["after"]["err"]
    ratio = float(np.median(ea) / np.median(eb)) if eb and ea else float("nan")
    lines += [
        "",
        f"The median price error after the cutoff is {ratio:.1f} times the error before it.",
        "",
        "## Reading",
        "",
        "- A direction hit rate near 0.5 on both sides means the model cannot call the next day from the date.",
        "  A rate clearly above 0.5 before the cutoff only would be memorisation and a leak risk for any backtest",
        "  that shows the model dates or news.",
        "- A price error far below that of a naive guess before the cutoff means the weights hold price history.",
        "- The desk prompts carry no dates and no prices from before the decision time. The tools return only",
        "  features cut at the decision bar.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
