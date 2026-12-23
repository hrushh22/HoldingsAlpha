# HoldingsAlpha

Point-in-time research on fund holdings, flows and liquidity in US equities and crypto.

Status: early build. The crypto data collectors run every hour. Everything else is being built and nothing below is a result yet.

## What this is

Most backtests in public repos quietly use data before it was available. This project is built around the opposite rule: every record is usable only from the moment it became public, every model is compared against strong baselines with honest statistics and every claim is tested on data the models never saw.

Equities
- A warehouse of SEC N-PORT and 13F fund holdings keyed on EDGAR acceptance time
- Holdings-change and fund-flow features, fund trade prediction and the causal price impact of flow-induced trading
- Cross-sectional return models from ridge and gradient boosting up to a pretrained transformer over the whole stock cross-section
- Backtests judged with Fama-MacBeth regressions, combinatorial purged cross-validation, the Deflated Sharpe Ratio and the probability of backtest overfitting
- Portfolio construction with costs and risk, including portfolios learned end to end through a differentiable optimizer

Crypto
- Hourly snapshots of Deribit BTC and ETH option chains, perpetual funding on Deribit, OKX and Hyperliquid and the DVOL index
- Perpetual funding forecasts and delta-neutral carry
- An arbitrage-free implied volatility surface and the variance risk premium
- Cross-venue microstructure and market making on a C++ order book
- Uniswap v3 liquidity provider returns against loss-versus-rebalancing

Live
- Forward tests whose daily predictions are committed with their hash before they can be checked

## Layout

```
src/holdingsalpha/
  crypto/collectors/   hourly public data snapshots
tests/
.github/workflows/     CI and the hourly collector
```

## Running

```
make setup     # uv sync
make check     # ruff, mypy, pytest
make collect   # one crypto snapshot into data/crypto/raw
```

## Data

All data comes from free public sources. Raw data is never committed. See THIRD_PARTY.md.

## License

MIT
