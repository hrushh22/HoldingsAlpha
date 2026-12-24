import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from holdingsalpha.desk import live
from holdingsalpha.desk.data import BAR_MS, SYMBOLS

N = 300
NOW = (10_000 + N) * BAR_MS + 20 * 60 * 1000


def fake_fetch(extra: int = 0) -> live.Fetch:
    def fetch(symbol: str, n: int) -> tuple[live.Bars, live.Funding]:
        rng = np.random.default_rng(SYMBOLS.index(symbol))
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N + 5 + extra)))
        bars = [((10_000 + i) * BAR_MS, float(px[i]), 1e8) for i in range(N + 5 + extra)]
        fund = [((10_000 + i) * BAR_MS, 0.0001) for i in range(N + 5 + extra)]
        return bars, fund

    return fetch


def lines(p: Path) -> list[dict[str, str]]:
    with p.open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_decision_idempotent_and_hash(tmp_path: Path) -> None:
    panel = live.fetch_panel(fake_fetch(), NOW)
    assert int(panel.ts[-1]) == live.last_closed(NOW)
    path = live.decide(tmp_path, panel, NOW)
    assert path is not None
    assert live.decide(tmp_path, panel, NOW) is None
    rows = lines(tmp_path / "ledger.csv")
    assert len(rows) == 1
    assert rows[0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rec = json.loads(path.read_text())
    assert set(rec["target"]) == set(SYMBOLS)
    assert rec["trace"] and rec["inputs_sha256"]
    assert sum(abs(x) for x in rec["target"].values()) <= 1.5 + 1e-9


def test_score_realised_return(tmp_path: Path) -> None:
    now0 = (10_000 + 250) * BAR_MS + 20 * 60 * 1000
    p0 = live.fetch_panel(fake_fetch(), now0)
    path = live.decide(tmp_path, p0, now0)
    assert path is not None
    assert live.score(tmp_path, p0, now0) == 0
    now1 = now0 + 2 * BAR_MS
    p1 = live.fetch_panel(fake_fetch(), now1)
    assert live.score(tmp_path, p1, now1) == 1
    assert live.score(tmp_path, p1, now1) == 0
    rec = json.loads(path.read_text())
    row = lines(tmp_path / "scores.csv")[0]
    nxt = rec["bar_ts"] + BAR_MS
    i, k = list(p1.ts).index(nxt), list(p1.ts).index(nxt + BAR_MS)
    held = np.array([rec["prev_weights"][s] for s in SYMBOLS])
    tgt = np.array([rec["target"][s] for s in SYMBOLS])
    held = held + (tgt - held) * (rec["slices"] + 1) / (2 * rec["slices"])
    r = p1.close[i] / np.array([rec["close"][s] for s in SYMBOLS]) - 1
    expect = float(np.sum(held * (r - p1.funding[k]))) - rec["cost"] / rec["equity_before"]
    parts = float(row["gross_ret"]) + float(row["funding_ret"]) - float(row["cost_ret"])
    assert abs(parts - float(row["net_ret"])) < 1e-5
    assert abs(float(row["net_ret"]) - expect) < 1e-5
    st = live.load_state(tmp_path)
    assert abs(st["equity"] - float(row["equity"])) < 1e-6
    assert len(st["curve"]) == 2
