"""C2 on a live Deribit snapshot: SVI and SSVI surface fits, arbitrage checks and a variance risk premium reading.

python scripts/run_c2_snapshot.py --out results/c2_surface.md --json docs/surface.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np

from holdingsalpha.crypto.collectors.http import make_client, now_ms, request_json
from holdingsalpha.crypto.options.instruments import parse_instrument
from holdingsalpha.crypto.options.ssvi import calendar_arbitrage_check, fit_ssvi
from holdingsalpha.crypto.options.svi import fit_svi, svi_butterfly_violations, svi_total_variance

DERIBIT = "https://www.deribit.com/api/v2/public"


def fetch(client: httpx.Client, currency: str) -> tuple[list[dict[str, object]], float, float | None]:
    book = request_json(
        client, "GET", f"{DERIBIT}/get_book_summary_by_currency", params={"currency": currency, "kind": "option"}
    )["result"]
    end = now_ms()
    dvol = request_json(
        client,
        "GET",
        f"{DERIBIT}/get_volatility_index_data",
        params={
            "currency": currency,
            "start_timestamp": end - 3 * 86_400_000,
            "end_timestamp": end,
            "resolution": "3600",
        },
    )["result"]["data"]
    return book, float(book[0]["underlying_price"]) if book else 0.0, (float(dvol[-1][4]) if dvol else None)


def slices(book: list[dict[str, object]], snapshot_ms: float) -> dict[str, dict[str, np.ndarray | float]]:
    by: dict[str, list[tuple[float, float, float]]] = {}
    for row in book:
        iv = row.get("mark_iv")
        fwd = row.get("underlying_price")
        if not iv or not fwd or float(iv) <= 0:
            continue
        ins = parse_instrument(str(row["instrument_name"]))
        t = ins.year_fraction(snapshot_ms)
        f = float(fwd)
        otm = (ins.is_call and ins.strike >= f) or (not ins.is_call and ins.strike < f)
        if t < 3 / 365 or not otm:
            continue
        by.setdefault(ins.expiry.date().isoformat(), []).append((float(np.log(ins.strike / f)), float(iv) / 100, t))
    out: dict[str, dict[str, np.ndarray | float]] = {}
    for exp, pts in by.items():
        if len(pts) < 8:
            continue
        arr = np.array(sorted(pts))
        t = float(arr[0, 2])
        out[exp] = {"k": arr[:, 0], "iv": arr[:, 1], "w": arr[:, 1] ** 2 * t, "t": t}
    return dict(sorted(out.items(), key=lambda kv: float(kv[1]["t"])))  # type: ignore[arg-type]


def realised_vol(root: Path, days: int = 30) -> float | None:
    files = sorted((root / "futures" / "um" / "monthly" / "klines" / "BTCUSDT" / "8h").glob("*.zip"))
    if not files:
        return None
    from holdingsalpha.crypto.perps.binance_files import read_klines_zip

    close = np.concatenate([read_klines_zip(f)["close"].to_numpy() for f in files[-3:]]).astype(np.float64)
    lr = np.diff(np.log(close))[-days * 3 :]
    return float(lr.std() * np.sqrt(3 * 365))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--binance", type=Path, default=Path("data/crypto/binance"))
    a = ap.parse_args()
    client = make_client(30.0)
    book, spot, dvol = fetch(client, "BTC")
    snap = float(now_ms())
    sl = slices(book, snap)
    names = list(sl)
    fits = {}
    rows = []
    grid = np.linspace(-0.6, 0.6, 61)
    for exp in names:
        k, w, t = np.asarray(sl[exp]["k"]), np.asarray(sl[exp]["w"]), float(sl[exp]["t"])
        p = fit_svi(k, w)
        model = svi_total_variance(k, p)
        rmse = float(np.sqrt(np.mean((np.sqrt(model / t) - np.sqrt(w / t)) ** 2)))
        viol = int(svi_butterfly_violations(grid, p).sum())
        fits[exp] = p
        rows.append((exp, t * 365, len(k), rmse * 100, viol))
    ks = [np.asarray(sl[e]["k"]) for e in names]
    ws = [np.asarray(sl[e]["w"]) for e in names]
    ts = np.array([float(sl[e]["t"]) for e in names])
    ss = fit_ssvi(ks, ws, ts)
    s_rmse = (
        float(
            np.mean(
                [
                    np.sqrt(np.mean((np.sqrt(ss.total_variance(k)[i] / ts[i]) - np.sqrt(w / ts[i])) ** 2))
                    for i, (k, w) in enumerate(zip(ks, ws, strict=True))
                ]
            )
        )
        * 100
    )
    svi_w = np.array([svi_total_variance(grid, fits[e]) for e in names])
    cal = calendar_arbitrage_check(grid, svi_w)
    atm = [
        (float(sl[e]["t"]), float(np.sqrt(svi_total_variance(np.array([0.0]), fits[e])[0] / float(sl[e]["t"]))))
        for e in names
    ]
    t30 = float(np.interp(30 / 365, [x[0] for x in atm], [x[1] for x in atm]))
    rv = realised_vol(a.binance)
    lines = [
        "# C2: BTC options surface from a live Deribit snapshot",
        "",
        f"Snapshot taken when this report was generated. BTC index near {spot:,.0f}. Points are out of the money mark",
        "implied volatilities from the public book summary. Each expiry gets a raw SVI slice. One SSVI surface is",
        "fitted",
        "across expiries with the sufficient no-arbitrage conditions as constraints.",
        "",
        "| Expiry | Days | Strikes | SVI RMSE in vol points | Butterfly violations on the grid |",
        "|---|---|---|---|---|",
    ]
    for exp, d, n, r, v in rows:
        lines.append(f"| {exp} | {d:.0f} | {n} | {r:.2f} | {v} |")
    lines += [
        "",
        f"SSVI shared parameters: rho {ss.rho:.3f}, eta {ss.eta:.3f}, gamma {ss.gamma:.3f}. Mean RMSE across expiries "
        f"{s_rmse:.2f} vol points against the per-expiry SVI average of {np.mean([r[3] for r in rows]):.2f}.",
        f"Calendar spread violations across adjacent SVI slices on the grid: {int(cal.sum())} of {cal.size} cells.",
        "",
        "## Variance risk premium reading",
        "",
        f"Surface implied volatility at 30 days {t30:.1%}."
        + (f" DVOL {dvol:.1f}." if dvol else "")
        + (f" Realised volatility, last 30 days of the Binance files, {rv:.1%}. The files end earlier." if rv else ""),
    ]
    if rv:
        lines.append(f"Implied minus realised {t30 - rv:+.1%} but the windows differ. Treat it as one reading.")
    lines += [
        "",
        "## Reading",
        "",
        "- This is one live snapshot so it demonstrates the surface tooling and not a trading result.",
        "- SSVI fits worse than per-expiry SVI here because it shares parameters across expiries. In return its",
        "  conditions rule out butterfly and calendar arbitrage by construction. That is the trade it offers.",
        "- The preregistered C2 question needs many snapshots. The hourly collector is building that history.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    payload = {
        "spot": spot,
        "t30_iv": t30,
        "dvol": dvol,
        "realised": rv,
        "expiries": [
            {
                "expiry": e,
                "days": float(sl[e]["t"]) * 365,
                "k": [round(float(x), 4) for x in np.asarray(sl[e]["k"])],
                "iv": [round(float(x), 4) for x in np.asarray(sl[e]["iv"])],
                "svi": [
                    round(float(np.sqrt(svi_total_variance(np.array([g]), fits[e])[0] / float(sl[e]["t"]))), 4)
                    for g in grid
                ],
            }
            for e in names
        ],
        "grid": [round(float(g), 3) for g in grid],
    }
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(payload))
    print(a.out.read_text())


if __name__ == "__main__":
    main()
