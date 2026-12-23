"""Forward test of next settlement funding forecasts on OKX perpetual swaps.

Each run writes one JSON prediction per instrument for the next settlement and records its
SHA-256 in an append-only ledger. A later run scores every prediction whose settlement has
passed. The model is frozen at version har-v1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np

from holdingsalpha.crypto.collectors.http import make_client, now_ms, request_json
from holdingsalpha.crypto.perps.forecast import HAR

OKX_HISTORY = "https://www.okx.com/api/v5/public/funding-rate-history"
INSTRUMENTS = ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP")
MODEL_VERSION = "har-v1"
SETTLEMENT_MS = 8 * 3600 * 1000
MIN_HISTORY = 60


def fetch_history(client: httpx.Client, inst: str, pages: int = 3) -> list[tuple[int, float]]:
    """Oldest first list of settlement time in ms and the rate that was paid."""
    rows: dict[int, float] = {}
    after: str | None = None
    for _ in range(pages):
        params: dict[str, str | int] = {"instId": inst, "limit": 100}
        if after:
            params["after"] = after
        body = request_json(client, "GET", OKX_HISTORY, params=params)
        data = body.get("data", [])
        if not data:
            break
        for r in data:
            paid = r.get("realizedRate") or r.get("fundingRate")
            if paid in (None, ""):
                continue
            rows[int(r["fundingTime"])] = float(paid)
        after = str(min(int(r["fundingTime"]) for r in data))
    return sorted(rows.items())


def predict(history: list[tuple[int, float]]) -> dict[str, float | int]:
    y = np.array([r for _, r in history], dtype=np.float64)
    if len(y) < MIN_HISTORY:
        raise ValueError("not enough history")
    har = HAR()
    har.fit(y)
    return {
        "last_time_ms": history[-1][0],
        "target_time_ms": history[-1][0] + SETTLEMENT_MS,
        "persistence": float(y[-1]),
        "har": har.predict(y),
        "n_history": len(y),
    }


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


def write_prediction(root: Path, inst: str, pred: dict[str, float | int], made_at_ms: int) -> Path | None:
    """Write the prediction file and its hash. Returns None when this settlement already has one."""
    ledger = root / "ledger.csv"
    key = f"{inst}-{pred['target_time_ms']}"
    if any(r["key"] == key for r in _read_csv(ledger)):
        return None
    record = {"instrument": inst, "made_at_ms": made_at_ms, "model": MODEL_VERSION, **pred}
    body = json.dumps(record, sort_keys=True, indent=1) + "\n"
    path = root / "predictions" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()
    _append_csv(ledger, ["key", "file", "sha256", "made_at_ms"], [key, path.name, digest, made_at_ms])
    return path


def score(root: Path, histories: dict[str, list[tuple[int, float]]]) -> int:
    """Score predictions whose settlement is in the history. Returns the number newly scored."""
    scores = root / "scores.csv"
    done = {r["key"] for r in _read_csv(scores)}
    count = 0
    for row in _read_csv(root / "ledger.csv"):
        if row["key"] in done:
            continue
        pred = json.loads((root / "predictions" / row["file"]).read_text())
        realized = dict(histories.get(pred["instrument"], []))
        if pred["target_time_ms"] not in realized:
            continue
        actual = realized[pred["target_time_ms"]]
        _append_csv(
            scores,
            ["key", "instrument", "target_time_ms", "realized", "err_persistence", "err_har"],
            [
                row["key"],
                pred["instrument"],
                pred["target_time_ms"],
                actual,
                pred["persistence"] - actual,
                pred["har"] - actual,
            ],
        )
        count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("forward"))
    a = ap.parse_args()
    client = make_client()
    histories = {inst: fetch_history(client, inst) for inst in INSTRUMENTS}
    scored = score(a.root, histories)
    made = 0
    for inst, hist in histories.items():
        if len(hist) >= MIN_HISTORY and write_prediction(a.root, inst, predict(hist), now_ms()):
            made += 1
    print(f"scored {scored} predictions and wrote {made} new ones")


if __name__ == "__main__":
    main()
