"""U4: do mutual fund flows push stock prices and do the moves reverse.

Fund flow is not in the free N-PORT tables so it is inferred as the change in net assets that the fund
return does not explain. The fund return is the prior quarter weights times the stock returns.

    python scripts/run_u4_flows.py --out results/u4_flows.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from holdingsalpha.evaluation.ledger import TrialLedger
from holdingsalpha.evaluation.newey_west import newey_west_tstat

WH = Path("data/warehouse")
MIN_HOLDERS = 20
EQUITY_SHARE = 0.8
MATCHED_SHARE = 0.8


def ym(col: str) -> pl.Expr:
    return pl.col(col).dt.year() * 12 + pl.col(col).dt.month()


def load_funds(cusip_ticker: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    fund_rows, pos_rows = [], []
    for fp in sorted(WH.glob("*_filings.parquet")):
        q = fp.name.split("_")[0]
        f = pl.read_parquet(fp).filter(~pl.col("is_amendment"))
        f = f.filter(pl.col("report_period").dt.month().is_in([3, 6, 9, 12]) & (pl.col("report_period").dt.day() >= 28))
        info = pl.read_parquet(WH / f"{q}_funds.parquet").select("accession", "net_assets")
        f = f.join(info, on="accession").filter(pl.col("net_assets") > 1e6)
        p = pl.read_parquet(WH / f"{q}_positions.parquet").filter(pl.col("asset_category") == "EC")
        p = p.join(f.select("accession", "series_id", "report_period", "net_assets"), on="accession", suffix="_f")
        p = (
            p.join(cusip_ticker.rename({"ticker": "t2"}), on="cusip", how="left")
            .with_columns(pl.coalesce("ticker", "t2").alias("ticker"))
            .filter(pl.col("value_usd") > 0)
        )
        fund_rows.append(f.select("series_id", "report_period", "net_assets"))
        pos_rows.append(
            p.select(
                pl.col("series_id_f").alias("series_id") if "series_id_f" in p.columns else "series_id",
                "report_period",
                "ticker",
                "value_usd",
                "net_assets",
            )
        )
    funds = pl.concat(fund_rows).unique(["series_id", "report_period"])
    pos = pl.concat(pos_rows)
    return funds, pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sf = pl.read_parquet(WH / "study_frame.parquet")
    cusip_ticker = sf.select("cusip", "ticker").drop_nulls().unique("cusip")
    mp = pl.read_parquet(WH / "monthly_panel.parquet").with_columns(ym("month_end").alias("ym"))
    ret3 = mp.select("ticker", "ym", pl.col("ret_3m").fill_nan(None).alias("r3")).drop_nulls()

    funds, pos = load_funds(cusip_ticker)
    pos = pos.with_columns(ym("report_period").alias("ym"))
    funds = funds.with_columns(ym("report_period").alias("ym"))
    # fund return from prior quarter weights
    prior = pos.with_columns((pl.col("ym") + 3).alias("ym_next")).select(
        "series_id", pl.col("ym_next").alias("ym"), "ticker", pl.col("value_usd").alias("pv")
    )
    prior = prior.join(ret3, on=["ticker", "ym"], how="left")
    agg = prior.group_by("series_id", "ym").agg(
        (pl.col("pv") * pl.col("r3")).sum().alias("pnl"),
        pl.col("pv").sum().alias("pv_all"),
        pl.col("pv").filter(pl.col("r3").is_not_null()).sum().alias("pv_ok"),
    )
    nav_prev = funds.select("series_id", (pl.col("ym") + 3).alias("ym"), pl.col("net_assets").alias("nav_prev"))
    j = funds.join(nav_prev, on=["series_id", "ym"]).join(agg, on=["series_id", "ym"])
    print(
        "funds",
        funds.height,
        "joined",
        j.height,
        "eq>0.8",
        j.filter(pl.col("pv_all") / pl.col("nav_prev") > 0.8).height,
        "matched",
        j.filter(pl.col("pv_ok") / pl.col("pv_all") > 0.8).height,
        flush=True,
    )
    fl = (
        funds.join(nav_prev, on=["series_id", "ym"])
        .join(agg, on=["series_id", "ym"])
        .filter(
            (pl.col("pv_all") / pl.col("nav_prev") > EQUITY_SHARE)
            & (pl.col("pv_ok") / pl.col("pv_all") > MATCHED_SHARE)
            & (pl.col("pv_all") / pl.col("nav_prev") < 1.05)
        )
        .with_columns((pl.col("pnl") / pl.col("pv_ok") * 1.0).alias("r_fund"))
        .with_columns((pl.col("net_assets") / pl.col("nav_prev") - 1 - pl.col("r_fund")).alias("flow"))
        .drop_nulls("flow")
    )
    lo, hi = fl["flow"].quantile(0.01), fl["flow"].quantile(0.99)
    fl = fl.with_columns(pl.col("flow").clip(lo, hi))
    # pressure on each stock: value weighted flow of its holders from the prior quarter
    pp = prior.select("series_id", "ym", "ticker", "pv").join(
        fl.select("series_id", "ym", "flow"), on=["series_id", "ym"]
    )
    pres = (
        pp.group_by("ticker", "ym")
        .agg(((pl.col("pv") * pl.col("flow")).sum() / pl.col("pv").sum()).alias("pressure"), pl.len().alias("n"))
        .filter(pl.col("n") >= MIN_HOLDERS)
    )
    # returns for the quarter and the next four quarters, as simple compounding of quarterly returns
    lag = {
        h: ret3.select("ticker", (pl.col("ym") - 3 * h).alias("ym"), pl.col("r3").alias(f"r{h}")) for h in range(1, 5)
    }
    df = pres.join(ret3, on=["ticker", "ym"], how="left").rename({"r3": "r0"})
    for h in range(1, 5):
        df = df.join(lag[h], on=["ticker", "ym"], how="left")
    df = df.drop_nulls("r0")
    rows = []
    for ymv, g in df.group_by("ym", maintain_order=True):
        if g.height < 200:
            continue
        g = g.with_columns(pl.col("pressure").rank().alias("rk"))
        n = g.height
        top, bot = g.filter(pl.col("rk") > 0.9 * n), g.filter(pl.col("rk") <= 0.1 * n)
        row = {"ym": ymv[0], "n": n}
        for h in range(5):
            c = f"r{h}"
            sub_t, sub_b = top.drop_nulls(c), bot.drop_nulls(c)
            row[c] = float(sub_t[c].mean() - sub_b[c].mean()) if sub_t.height > 5 and sub_b.height > 5 else None
        rows.append(row)
    res = pl.DataFrame(rows, infer_schema_length=None).sort("ym")
    stats = []
    for h in range(5):
        x = res[f"r{h}"].drop_nulls().to_numpy()
        stats.append((h, float(x.mean()), float(newey_west_tstat(x)) if len(x) > 4 else float("nan"), len(x)))
    full = res.drop_nulls(["r0", "r1", "r2", "r3", "r4"])
    later = (full["r1"] + full["r2"] + full["r3"] + full["r4"]).to_numpy()
    first = full["r0"].to_numpy()
    ratio = float(-later.mean() / first.mean()) if first.mean() != 0 else float("nan")
    t_rev = float(newey_west_tstat(later)) if len(later) > 4 else float("nan")
    ledger = TrialLedger(Path("results/trials.csv"))
    ledger_note = ""
    _ = ledger
    lines = [
        "# U4: fund flow pressure and price reversal",
        "",
        "Fund flow is inferred as the change in net assets not explained by the return of the prior quarter holdings.",
        f"Only funds with at least {EQUITY_SHARE:.0%} of net assets in matched common stock are used and flows are",
        "clipped at the 1st and 99th percentiles. Pressure on a stock is the value weighted flow of its holders",
        f"in the prior quarter with at least {MIN_HOLDERS} holders. Each quarter the top decile is compared with the",
        "bottom decile. Funds are limited to calendar quarter end reports.",
        "",
        f"Funds with a usable flow: {fl.height:,} fund quarters. Stock quarters with pressure: {df.height:,}.",
        "",
        "## Top minus bottom decile return",
        "",
        "Horizon 0 is the quarter of the flow and horizon k is the k-th quarter after it. Newey-West t.",
        "",
        "| horizon | mean | t | quarters |",
        "| --- | --- | --- | --- |",
        *[f"| {h} | {m:+.4f} | {t:.2f} | {n} |" for h, m, t, n in stats],
        "",
        f"Sum of the next four quarters has mean {later.mean():+.4f} with t {t_rev:.2f}. Share of the first",
        f"quarter move that reverses within a year is {ratio:.0%}.",
        ledger_note,
        "## Reading",
        "",
        "- U4 claims the flow move reverses by at least half within 12 months.",
        "- The inferred flow is noisy and the horizon 0 return overlaps the period in which the flow is measured.",
        "  The ratio above is therefore a descriptive number and not a causal estimate.",
        "- Prices come from the free per ticker files so delisted names are missing.",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
