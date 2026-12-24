# HoldingsAlpha

Point-in-time research on fund holdings, flows and liquidity in US equities and crypto.

Status: research build with first results on open data. Every result so far is exploratory and none is one of the preregistered tests. The headline outcome is honest: the holdings signals and fitted models do not beat their baselines after costs on 16 test quarters. The crypto funding forecasts and carry show clear but regime dependent results. Nothing here should be read as a performance claim.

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
  evaluation/          Newey-West, Fama-MacBeth, rank IC, purged and combinatorial CV, Deflated Sharpe,
                       probability of backtest overfitting, Diebold-Mariano, trial ledger
  ingest/              SEC N-PORT and 13F data sets, Fama-French, FRED, price loaders
  warehouse/           point-in-time core: NYSE calendar, availability times, as-of joins, identifier maps
  portfolio/           covariance estimators, optimizers, cost models, VaR tests, differentiable optimizer layers
  conformal/           split, adaptive and weighted conformal prediction, conformal risk control
  crypto/
    collectors/        hourly public data snapshots
    options/           Black-76, implied volatility, SVI and SSVI surfaces, arbitrage checks, hedged PnL
    perps/             funding forecasts, no-arbitrage benchmark, carry backtest, Binance bulk files
    micro/             order flow imbalance, lead-lag, Hawkes processes, Avellaneda-Stoikov, markouts
    defi/              Uniswap v3 math, loss-versus-rebalancing, hedged liquidity provision
    flows/             stablecoin issuance, event studies, predictive regressions
cpp/                   C++20 limit order book with Python bindings and benchmarks
tests/
.github/workflows/     CI, C++ build, the hourly collector, the forward test and the results page
scripts/               data builders and the study runs that write results/
```

## Results so far

Everything below was built on open data with the code in this repository. Each page lists its own limits.

- results/ladder.md: ridge and elastic net and gradient boosting and a small neural net against three fixed rules in walk-forward tests with a label embargo. No model reaches a net t statistic of 2 and the deflated Sharpe probability of the best one is 0.21.
- results/h1_exploratory.md: holdings signals with size and momentum and reversal controls. Conviction weighted buying and ownership breadth change show little. Number of holders has a significant slope that disagrees with its quintile spread.
- results/conformal.md: split and adaptive conformal coverage under shift. Adaptive helps in two of three years where split misses and the preregistered claim is not supported.
- results/c1_funding_carry.md: funding forecasts beat persistence in 12 of 24 model and symbol pairs and carry earns mostly in 2020 and 2021.
- results/u2_decision.md: a portfolio layer trained end to end on the Sharpe ratio against the same layer on a separate forecast. End to end looks better but the paired difference and the deflated Sharpe probability do not support the claim.
- results/u1_transformer.md: a cross-sectional transformer pretrained on prices and fine-tuned on holdings with four sizes and an attention ablation on a free GPU. None of the three preregistered claims is supported.
- results/c2_surface.md: SVI fits for eight live Deribit expiries and a shared parameter SSVI surface with no calendar or butterfly violations. One snapshot.
- results/c3_microstructure.md: one half hour of Binance trades with perpetual leading spot by about 50 ms and a Hawkes fit that is poor.
- results/c4_defi.md: swaps in the Uniswap v3 USDC and WETH pool against the Binance price. About 63 percent of volume trades toward the exchange price and the arbitrage profit is close to fee income.
- results/u4_flows.md: inferred mutual fund flows and a price move that reverses over the following year. The flow is inferred so read it as descriptive.
- results/coverage.md: how much of fund equity value has prices and how delisting would move the spreads.
- docs/demo.html: an interactive page with stock look-through and the volatility surface and the live forward test.
- results/pilot.md: a first pass with prices implied by fund filings.
- results/preregistration.md: every question the project will answer written before any test window number existed.
- forward/equity: frozen out of sample equity scores that are scored when the labels arrive.
- forward/: live funding forecasts for OKX perpetuals written and hashed before each settlement and scored afterward.
- A results page is built from these files by scripts/build_site.py into docs/index.html.

A bug worth knowing about: an early version of the return alignment had a sign error that paired signals with past returns. The result looked spectacular and was wrong. Return alignment now has unit tests that fail on that error.

## Reproducing

```
make setup
python scripts/fetch_binance.py --root data/crypto/binance
python scripts/run_c1.py --root data/crypto/binance --out results/c1_funding_carry.md
python scripts/build_from_mirror.py --src data/raw/nport_hf --out data/warehouse
python scripts/fetch_prices.py --warehouse data/warehouse --out data/raw/prices_hf
python scripts/make_study_frame.py --warehouse data/warehouse --prices data/raw/prices_hf
python scripts/run_ladder.py --frame data/warehouse/study_frame.parquet --out results/ladder.md
```

The N-PORT Parquet mirror is the Hugging Face dataset trader298/sec-nport and the prices come from AYUSHKHAIRE/all-stock-market-data-daily-updates. Both state a CC0 license. Their provenance is third party so treat the equity results as a demonstration.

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

## Equity forward test

forward/equity holds frozen scores for the two newest holdings quarters. Each file has a sha256 in forward/equity/ledger.csv and was written before the labels existed. Run python scripts/equity_forward.py score after new prices are downloaded to add the rank information coefficient to forward/equity/scores.csv. The prediction of the preregistered claim U5 is a live rank IC over the first six months that falls inside the 90 percent bootstrap range of the backtest.
