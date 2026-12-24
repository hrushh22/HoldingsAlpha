"""Live paper forward test of the desk on public eight hour perpetual bars. No keys are needed.

decide fits the ridge forecaster on the fetched history and runs one desk decision at the latest closed bar.
score marks earlier decisions with the realised next bar return net of funding and costs.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from holdingsalpha.crypto.collectors.http import make_client, request_json
from holdingsalpha.desk import agents, features, forecaster, risk
from holdingsalpha.desk.broker import Broker
from holdingsalpha.desk.data import BAR_MS, SYMBOLS, Panel
from holdingsalpha.desk.desk import views_to_weights
from holdingsalpha.desk.llm import LLM, PolicyLLM
from holdingsalpha.desk.tools import DeskState

Bars = list[tuple[int, float, float]]  # open time ms, close, quote volume
Funding = list[tuple[int, float]]  # settlement time ms, rate
Fetch = Callable[[str, int], tuple[Bars, Funding]]
START_EQUITY = 1_000_000.0
HISTORY_BARS = 400
LEDGER_HEADER = ["key", "file", "sha256", "made_at_ms"]
SCORE_HEADER = ["key", "bar_ts", "gross_ret", "funding_ret", "cost_ret", "net_ret", "equity"]
BINANCE = "https://fapi.binance.com/fapi/v1"
OKX = "https://www.okx.com/api/v5"


def last_closed(now_ms: int) -> int:
    """Open time of the latest bar that has fully closed."""
    return (now_ms // BAR_MS - 1) * BAR_MS


def _binance(client: httpx.Client, symbol: str, n: int) -> tuple[Bars, Funding]:
    k = request_json(client, "GET", f"{BINANCE}/klines", params={"symbol": symbol, "interval": "8h", "limit": n + 2})
    f = request_json(client, "GET", f"{BINANCE}/fundingRate", params={"symbol": symbol, "limit": 1000})
    bars = [(int(r[0]), float(r[4]), float(r[7])) for r in k]
    return bars, [(int(r["fundingTime"]), float(r["fundingRate"])) for r in f]


def _okx(client: httpx.Client, symbol: str, n: int) -> tuple[Bars, Funding]:
    inst = f"{symbol[:-4]}-USDT-SWAP"
    rows: list[list[str]] = []
    after: str | None = None
    while len(rows) < 2 * n + 4:
        p: dict[str, Any] = {"instId": inst, "bar": "4H", "limit": 300}
        if after:
            p["after"] = after
        page = request_json(client, "GET", f"{OKX}/market/candles", params=p)["data"]
        if not page:
            break
        rows += page
        after = page[-1][0]
    # OKX has no eight hour bar so two aligned four hour bars are merged
    halves: dict[int, list[tuple[int, float, float]]] = {}
    for r in rows:
        if r[8] == "1":
            halves.setdefault(int(r[0]) // BAR_MS * BAR_MS, []).append((int(r[0]), float(r[4]), float(r[7])))
    bars: Bars = []
    for k, h in sorted(halves.items()):
        if len(h) == 2:
            h.sort()
            bars.append((k, h[1][1], h[0][2] + h[1][2]))
    fund: Funding = []
    after = None
    for _ in range(5):
        p = {"instId": inst, "limit": 100}
        if after:
            p["after"] = after
        page = request_json(client, "GET", f"{OKX}/public/funding-rate-history", params=p)["data"]
        if not page:
            break
        fund += [(int(r["fundingTime"]), float(r.get("realizedRate") or r["fundingRate"])) for r in page]
        after = page[-1]["fundingTime"]
    return bars, fund


def make_fetch() -> Fetch:
    """Binance perpetuals first and OKX swaps when Binance is blocked or fails."""
    client = make_client()

    def fetch(symbol: str, n: int) -> tuple[Bars, Funding]:
        try:
            return _binance(client, symbol, n)
        except (httpx.HTTPError, KeyError, ValueError, IndexError):
            return _okx(client, symbol, n)

    return fetch


def build_panel(data: dict[str, tuple[Bars, Funding]], now_ms: int) -> Panel:
    """Aligned panel of closed bars only. Funding is keyed to the bar it settles in as in the research panel."""
    last = last_closed(now_ms)
    symbols = list(data)
    ts = sorted({t for s in symbols for t, _, _ in data[s][0] if t <= last})
    idx = {t: i for i, t in enumerate(ts)}
    n, m = len(ts), len(symbols)
    p = Panel.__new__(Panel)
    p.symbols = symbols
    p.ts = np.array(ts, dtype=np.int64)
    p.close = np.full((n, m), np.nan)
    p.funding = np.zeros((n, m))
    p.qv = np.full((n, m), np.nan)
    for j, s in enumerate(symbols):
        for t, c, q in data[s][0]:
            if t in idx:
                p.close[idx[t], j] = c
                p.qv[idx[t], j] = q
        for t, r in data[s][1]:
            k = t // BAR_MS * BAR_MS
            if k in idx:
                p.funding[idx[k], j] += r
    p.ret = np.vstack([np.full((1, m), np.nan), p.close[1:] / p.close[:-1] - 1])
    return p


def inputs_hash(panel: Panel, t: int, tail: int = 48) -> str:
    """Digest of the last bars the decision could see."""
    lo = max(0, t + 1 - tail)
    h = hashlib.sha256()
    for a in (panel.ts[lo : t + 1], np.round(panel.close[lo : t + 1], 8), np.round(panel.funding[lo : t + 1], 10)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def forecast(panel: Panel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features and volatility plus a prediction row at the latest bar from a ridge fit on earlier bars."""
    feat = features.build(panel)
    vol = features.vol_forecast(panel)
    n, m = len(panel), len(panel.symbols)
    train = np.arange(forecaster.WINDOW, n - 2)
    model = forecaster.fit_ridge(forecaster.windows(feat, train), forecaster.targets(panel.ret, train))
    pred = np.zeros((n, m))
    pred[n - 1] = forecaster.predict_ridge(model, forecaster.windows(feat, np.array([n - 1]))).reshape(m)
    return feat, vol, pred


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _append_csv(path: Path, header: list[str], row: list[object]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)


def load_state(root: Path) -> dict[str, Any]:
    p = root / "state.json"
    if p.exists():
        out: dict[str, Any] = json.loads(p.read_text())
        return out
    return {"equity": START_EQUITY, "weights": dict.fromkeys(SYMBOLS, 0.0), "curve": [START_EQUITY]}


def _save_state(root: Path, st: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "state.json").write_text(json.dumps(st, sort_keys=True, indent=1) + "\n")


def score(root: Path, panel: Panel, now_ms: int) -> int:
    """Score decisions in order once the bar after them has closed. Returns the number newly scored."""
    st = load_state(root)
    done = {r["key"] for r in _read_csv(root / "scores.csv")}
    last = last_closed(now_ms)
    pos = {int(t): i for i, t in enumerate(panel.ts)}
    count = 0
    for row in _read_csv(root / "ledger.csv"):
        if row["key"] in done:
            continue
        d = json.loads((root / "decisions" / row["file"]).read_text())
        nxt = d["bar_ts"] + BAR_MS
        if nxt > last or nxt not in pos:
            break
        syms: list[str] = d["symbols"]
        cols = [panel.symbols.index(s) for s in syms]
        r = np.array([panel.close[pos[nxt], c] / d["close"][s] - 1 for s, c in zip(syms, cols, strict=True)])
        # funding that settles at the end of the scored bar
        fi = pos.get(nxt + BAR_MS)
        fund = panel.funding[fi, cols] if fi is not None else np.zeros(len(syms))
        prev = np.array([d["prev_weights"][s] for s in syms])
        tgt = np.array([d["target"][s] for s in syms])
        k = d["slices"]
        held = prev + (tgt - prev) * (k + 1) / (2 * k)
        eq0 = float(d["equity_before"])
        b = Broker(equity=eq0 - float(d["cost"]), weights=held)
        b.step(r, fund)
        eq1 = b.equity
        grown = tgt * (1 + r)
        w1 = grown / max(1e-9, 1 + float(np.sum(grown - tgt)))
        _append_csv(
            root / "scores.csv",
            SCORE_HEADER,
            [
                row["key"],
                d["bar_ts"],
                float(np.sum(held * r)),
                float(-np.sum(held * fund)),
                float(d["cost"]) / eq0,
                eq1 / eq0 - 1,
                eq1,
            ],
        )
        st = {"equity": eq1, "weights": dict(zip(syms, map(float, w1), strict=True)), "curve": [*st["curve"], eq1]}
        count += 1
    if count:
        _save_state(root, st)
    return count


def decide(root: Path, panel: Panel, now_ms: int, llm: LLM | None = None) -> Path | None:
    """Run one desk decision at the latest closed bar. Returns None when that bar already has a decision."""
    t = len(panel) - 1
    bar_ts = int(panel.ts[t])
    key = str(bar_ts)
    if any(r["key"] == key for r in _read_csv(root / "ledger.csv")):
        return None
    score(root, panel, now_ms)
    st = load_state(root)
    feat, vol, pred = forecast(panel)
    lim = risk.Limits()
    syms = panel.symbols
    prev = np.array([float(st["weights"].get(s, 0.0)) for s in syms])
    broker = Broker(equity=float(st["equity"]), weights=prev.copy())
    state = DeskState(panel, feat, pred, vol, broker, lim, equity_curve=list(st["curve"]), t=t)
    trace = agents.Trace()
    agent = llm or PolicyLLM()
    r = agents.run_agent(agent, "research", state, {"symbols": syms, "bar": bar_ts}, trace)
    views = r["views"] if r and isinstance(r.get("views"), dict) else {}
    proposal = views_to_weights(views, syms, vol[t])
    state.proposal = proposal
    rk = agents.run_agent(agent, "risk", state, {"proposal": [float(x) for x in proposal]}, trace)
    scale = 1.0
    if rk and rk.get("decision") == "veto":
        scale = 0.0
    elif rk and isinstance(rk.get("scale"), int | float):
        scale = float(np.clip(rk["scale"], 0.0, 1.0))
    target, notes = risk.enforce(proposal * scale, vol[t], state.drawdown(), lim)
    ex = agents.run_agent(agent, "execution", state, {"turnover": float(np.abs(target - prev).sum())}, trace)
    slices = 4 if ex and ex.get("style") == "twap4" else 1
    eq0 = broker.equity
    cost = broker.rebalance(target, panel.qv[t], slices)
    record = {
        "bar_ts": bar_ts,
        "model": f"ridge+{agent.name}",
        "symbols": syms,
        "target": {s: round(float(x), 6) for s, x in zip(syms, target, strict=True)},
        "prev_weights": {s: float(x) for s, x in zip(syms, prev, strict=True)},
        "close": {s: float(panel.close[t, j]) for j, s in enumerate(syms)},
        "equity_before": eq0,
        "cost": cost,
        "slices": slices,
        "risk_notes": notes,
        "inputs_sha256": inputs_hash(panel, t),
        "trace": [{k: v for k, v in e.items() if k != "t"} for e in trace.entries],
    }
    body = json.dumps(record, sort_keys=True, indent=1) + "\n"
    path = root / "decisions" / f"{bar_ts}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    _append_csv(root / "ledger.csv", LEDGER_HEADER, [key, path.name, hashlib.sha256(body.encode()).hexdigest(), now_ms])
    return path


def fetch_panel(fetch: Fetch, now_ms: int, symbols: list[str] | None = None, n: int = HISTORY_BARS) -> Panel:
    data = {s: fetch(s, n) for s in (symbols or SYMBOLS)}
    return build_panel(data, now_ms)
