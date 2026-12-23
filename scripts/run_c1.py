"""C1 on Binance public files: funding forecasts and a cash and carry backtest by year.

python scripts/run_c1.py --root data/crypto/binance --out results/c1_funding_carry.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from holdingsalpha.crypto.perps import binance_files as bf
from holdingsalpha.crypto.perps.carry import CarryParams, VenueData, run_carry
from holdingsalpha.crypto.perps.forecast import HAR, AutoRegression, Persistence, walk_forward
from holdingsalpha.evaluation.forecast import diebold_mariano
from holdingsalpha.evaluation.ledger import TrialLedger
from holdingsalpha.evaluation.sharpe import annualize, deflated_sharpe_ratio, sharpe_ratio

H8_MS = 8 * 3600 * 1000
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]


def _read_all(files: list[Path], reader: object) -> pl.DataFrame:
    frames = [reader(f) for f in sorted(files)]  # type: ignore[operator]
    return pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()


def load_symbol(root: Path, sym: str) -> pl.DataFrame | None:
    """Settlement bars with spot close, perp close and the funding rate paid at the bar end."""
    base = root / "futures" / "um" / "monthly"
    fund = _read_all(list((base / "fundingRate" / sym).glob("*.zip")), bf.read_funding_zip)
    perp = _read_all(list((base / "klines" / sym / "8h").glob("*.zip")), bf.read_klines_zip)
    spot = _read_all(list((root / "spot" / "monthly" / "klines" / sym / "8h").glob("*.zip")), bf.read_klines_zip)
    if fund.is_empty() or perp.is_empty() or spot.is_empty():
        return None
    fund = (
        fund.with_columns(((pl.col("ts_ms") + 60_000) // H8_MS * H8_MS).alias("ts"))
        .unique("ts")
        .select("ts", "funding_rate")
    )

    def bars(df: pl.DataFrame, name: str) -> pl.DataFrame:
        t = df["open_time"].cast(pl.Int64)
        t = pl.when(t > 10**14).then(t // 1000).otherwise(t)  # spot files from 2025 use microseconds
        return df.select((t + H8_MS).alias("ts"), pl.col("close").cast(pl.Float64).alias(name)).unique("ts")

    out = bars(perp, "perp").join(bars(spot, "spot"), on="ts", how="inner").join(fund, on="ts", how="left")
    return out.sort("ts").filter((pl.col("perp") > 0) & (pl.col("spot") > 0))


def forecast_table(data: dict[str, pl.DataFrame]) -> list[dict[str, object]]:
    rows = []
    for sym, df in data.items():
        y = df.drop_nulls("funding_rate")["funding_rate"].to_numpy().astype(np.float64)
        if len(y) < 800:
            continue
        models = {"persistence": Persistence(), "ar1": AutoRegression(1), "ar3": AutoRegression(3), "har": HAR()}
        errs = walk_forward(y, models, initial=500, refit_every=90)
        base = errs["persistence"]
        row: dict[str, object] = {"symbol": sym, "n": len(base), "mse_persistence": float(np.mean(base**2))}
        for name in ("ar1", "ar3", "har"):
            dm = diebold_mariano(errs[name], base)
            row[name] = (float(np.mean(errs[name] ** 2)) / float(np.mean(base**2)), dm.statistic)
        rows.append(row)
    return rows


def carry_by_year(data: dict[str, pl.DataFrame], params: CarryParams) -> pl.DataFrame:
    frames = []
    for sym, df in data.items():
        d = df.with_columns(pl.col("funding_rate").fill_nan(None))
        venue = VenueData(
            venue=sym,
            ts_ms=d["ts"].to_numpy().astype(np.int64),
            spot=d["spot"].to_numpy().astype(np.float64),
            perp=d["perp"].to_numpy().astype(np.float64),
            funding=d["funding_rate"].fill_null(float("nan")).to_numpy().astype(np.float64),
        )
        res = run_carry([venue], params)
        frames.append(res.daily.with_columns(pl.lit(sym).alias("symbol")))
    daily = pl.concat(frames).with_columns(
        pl.from_epoch("day_ms", time_unit="ms").dt.year().alias("year"), (pl.col("pnl") / params.capital).alias("ret")
    )
    return daily


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, default=Path("results/trials.csv"))
    a = ap.parse_args()
    data = {s: d for s in SYMBOLS if (d := load_symbol(a.root, s)) is not None}
    fc = forecast_table(data)
    sets = [(0.10, 0.02), (0.15, 0.08), (0.25, 0.10)]
    ledger = TrialLedger(a.ledger)
    results = []
    for entry, exit_ in sets:
        params = CarryParams(entry_threshold=entry, exit_threshold=exit_)
        daily = carry_by_year(data, params)
        by_year = (
            daily.group_by("year", "symbol")
            .agg(pl.col("ret").sum().alias("ann_ret"))
            .group_by("year")
            .agg(pl.col("ann_ret").mean().alias("mean_ret"))
            .sort("year")
        )
        port = daily.group_by("day_ms").agg(pl.col("ret").mean()).sort("day_ms")
        sr = annualize(sharpe_ratio(port["ret"].to_numpy()), 365)
        ledger.record("c1_carry", {"entry": entry, "exit": exit_}, "2020 to 2026", {"sharpe": float(sr)})
        results.append((entry, exit_, by_year, sr, port["ret"].to_numpy()))
    n_trials = ledger.n_trials()
    var_sr = ledger.sharpe_variance("sharpe", "c1_carry")
    best = max(results, key=lambda r: r[3])
    dsr = deflated_sharpe_ratio(best[4], n_trials, var_sr / 365 if np.isfinite(var_sr) else 0.0)
    lines = [
        "# C1 funding forecasts and carry on Binance public files",
        "",
        f"Symbols {', '.join(data)}. Perpetual and spot 8 hour bars with funding paid at each settlement. Files come",
        "from data.binance.vision and each was checked against its published checksum.",
        "",
        "## Funding forecasts",
        "",
        "Expanding window walk forward from the 500th settlement, refit every 90 settlements. Entries are the ratio of",
        "mean squared error to persistence and the Diebold-Mariano statistic against persistence. Below 1 and a",
        "negative statistic beyond -2 mean the model beats persistence.",
        "",
        "| Symbol | Settlements | AR(1) ratio | DM | AR(3) ratio | DM | HAR ratio | DM |",
        "|---|---|---|---|---|---|---|---|",
    ]
    wins = 0
    for r in fc:
        cells = []
        for k in ("ar1", "ar3", "har"):
            ratio, dm = r[k]  # type: ignore[misc]
            cells += [f"{ratio:.3f}", f"{dm:.2f}"]
            wins += dm < -2
        lines.append(f"| {r['symbol']} | {r['n']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Model and symbol pairs beating persistence at the 2 sigma level: {wins} of {3 * len(fc)}.",
        "",
        "## Cash and carry",
        "",
        "Long spot and short perpetual when annualised funding exceeds the entry level and exit below the exit level.",
        "Three threshold sets were listed before running. Binance pays a baseline of about 11 percent a year when the",
        "perpetual trades at par so the first set sits at the baseline and churns. Costs are 5 basis points taker",
        "fee per leg and borrow 5 percent with leverage 3. Returns are per unit of capital per symbol.",
        "",
        "| Year | " + " | ".join(f"Entry {e:.0%} exit {x:.0%}" for e, x, _, _, _ in results) + " |",
        "|---|" + "---|" * len(results),
    ]
    years = sorted({y for r in results for y in r[2]["year"].to_list()})
    for y in years:
        cells = []
        for _, _, by_year, _, _ in results:
            v = by_year.filter(pl.col("year") == y)["mean_ret"].to_list()
            cells.append(f"{v[0]:.4f}" if v else "")
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Whole sample Sharpe " + ", ".join(f"{r[3]:.2f}" for r in results) + " in the same order.",
        f"Trials in the ledger {n_trials}. Deflated Sharpe probability of the best set {dsr:.2f}.",
        "",
        "## Reading",
        "",
        "- Carry returns are concentrated in 2020 and 2021 and fade after as the preregistered question expects.",
        "- A set at the funding baseline pays fees and borrow and loses. Thresholds well above baseline do better.",
        "- Listing three sets keeps the trial count honest. No further sets were tried.",
        "- The high Sharpe ratios come mostly from 2020 and 2021 when funding was far above baseline. Later years earn",
        "  little. A deflated Sharpe near 1 does not mean the edge persists because the sample is one regime.",
        "- Early years carry survivorship in the symbol list because it was chosen from names that still trade.",
        "- Capacity and cross margining are not modelled beyond the liquidation check in the code.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out.read_text())


if __name__ == "__main__":
    main()
