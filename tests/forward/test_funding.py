import json
from pathlib import Path

import httpx

from holdingsalpha.forward import funding

BASE = 1_700_000_000_000 // funding.SETTLEMENT_MS * funding.SETTLEMENT_MS


def _history(n: int = 80) -> list[tuple[int, float]]:
    return [(BASE + i * funding.SETTLEMENT_MS, 0.0001 + 0.00001 * (i % 5)) for i in range(n)]


def test_predict_targets_next_settlement() -> None:
    h = _history()
    p = funding.predict(h)
    assert p["target_time_ms"] == h[-1][0] + funding.SETTLEMENT_MS
    assert p["persistence"] == h[-1][1]


def test_prediction_is_hashed_and_not_duplicated(tmp_path: Path) -> None:
    p = funding.predict(_history())
    first = funding.write_prediction(tmp_path, "BTC-USDT-SWAP", p, 123)
    assert first is not None
    assert funding.write_prediction(tmp_path, "BTC-USDT-SWAP", p, 456) is None
    row = (tmp_path / "ledger.csv").read_text().splitlines()[1].split(",")
    import hashlib

    assert hashlib.sha256(first.read_bytes()).hexdigest() == row[2]
    assert json.loads(first.read_text())["model"] == funding.MODEL_VERSION


def test_scoring_waits_for_the_outcome(tmp_path: Path) -> None:
    h = _history()
    p = funding.predict(h)
    funding.write_prediction(tmp_path, "X", p, 1)
    assert funding.score(tmp_path, {"X": h}) == 0
    later = [*h, (h[-1][0] + funding.SETTLEMENT_MS, 0.0003)]
    assert funding.score(tmp_path, {"X": later}) == 1
    assert funding.score(tmp_path, {"X": later}) == 0
    err = float((tmp_path / "scores.csv").read_text().splitlines()[1].split(",")[4])
    assert abs(err - (p["persistence"] - 0.0003)) < 1e-12


def test_fetch_history_paginates_and_sorts() -> None:
    pages = {
        None: [
            {"fundingTime": str(BASE + 3 * funding.SETTLEMENT_MS), "realizedRate": "0.0003", "fundingRate": "0.1"},
            {"fundingTime": str(BASE + 2 * funding.SETTLEMENT_MS), "realizedRate": "", "fundingRate": "0.0002"},
        ],
        str(BASE + 2 * funding.SETTLEMENT_MS): [
            {"fundingTime": str(BASE + funding.SETTLEMENT_MS), "realizedRate": "0.0001", "fundingRate": "0.0"}
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        data = pages.get(request.url.params.get("after"), [])
        return httpx.Response(200, json={"code": "0", "data": data})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = funding.fetch_history(client, "BTC-USDT-SWAP")
    assert [r for _, r in out] == [0.0001, 0.0002, 0.0003]
    assert out == sorted(out)
