# HoldingsAlpha

Deep learning and quantitative research on crypto and equity markets, built on free public data. Every claim is preregistered before the data is touched and every result is reported with its test, including the ones that failed.

Live demo: https://hrushh22.github.io/HoldingsAlpha/demo.html
Results site: https://hrushh22.github.io/HoldingsAlpha/

## Headline results

| Study | Question | Result | Preregistered claims |
| --- | --- | --- | --- |
| Volatility forecasting (V1) | Do deep sequence models beat HAR on realised volatility of 8 crypto perpetuals from one minute data? | Yes. At 24 hours a state space model, a TCN and an LSTM cut QLIKE loss by 11 to 16 percent against HAR with Diebold-Mariano t between minus 4.6 and minus 7.0 on 2024 to 2026 test data. At 1 hour they cut it by about 48 percent and HAR drops out of the model confidence set. | V1-a and V1-b supported. V1-c not supported. |
| Order flow (M1) | How predictable is the next price move from the order book and is it tradable? | The direction of the mid price over the next second is called correctly 79 percent of the time on BTC and 75 percent on ETH on held out days. A transformer beats the linear order flow model at 5 and 10 seconds. No taker or maker rule makes money after fees. | M1-a and M1-c supported. M1-b not supported. |
| Deep hedging (D1) | Does a neural hedging policy beat Black-Scholes delta under transaction costs? | Yes. Tail loss (95 percent expected shortfall) falls by about 2.2 points of spot at every cost level on 100,000 held out paths from a Heston model calibrated to a live Deribit surface. The gain grows with costs. Most of it comes from Black-Scholes being the wrong model. | D1-a and D1-b supported. |
| Look-ahead audit | Does an open language model remember market history? | Yes. Given only a date Qwen2.5 7B recalls the Bitcoin price with a median error of about 10 percent before its training cutoff and 7.7 times that after it. It has no skill on next day direction. | Exploratory. |
| Agentic desk | Can research, risk and execution agents trade safely on point in time tools? | The desk runs end to end with a local open model or a deterministic policy. Hard limits in code cut max drawdown from about 65 percent to 20 percent. No return forecaster tested (ridge, GRU, Kronos) makes money after costs. | Engineering result. No alpha claim. |

The earlier equity research track (fund holdings, a model ladder, a pretrained cross-sectional transformer, decision focused portfolios, conformal prediction) found no edge after costs. It is kept as a record of method below.

## How it works

```mermaid
flowchart LR
  A[data.binance.vision bulk files with sha256 checks] --> B[point in time features]
  O[OKX public API] --> L[live paper desk every 8 hours]
  B --> V[volatility models: HAR GARCH EWMA LSTM TCN PatchTST S4D]
  B --> M[order flow models: OFI logit boosting DeepLOB transformer]
  B --> F[return forecasters: ridge GRU Kronos]
  F --> R[research agent]
  R --> K[risk agent] --> E[execution agent]
  K -. hard limits in code .-> E
  E --> P[paper broker with fees impact and funding]
  L --> H[hashed decision ledger in git]
```

- Point in time tools. The agents can only call tools that read data up to the decision bar. A unit test changes every later bar and checks that no tool output moves.
- Risk in code. Name caps, a volatility target, a gross cap and a drawdown breaker are applied after the agents decide. An agent can only lower risk.
- Local model. The agents run on Qwen2.5 7B (Apache 2.0) through Ollama on a laptop. No paid API.
- Tamper evident live runs. In live mode a job writes each desk decision and funding forecast with its sha256 before the outcome exists and scores it afterwards. See Demo and live below.
- Preregistration. results/preregistration.md holds every claim. Its git history shows each amendment was committed before the matching data was downloaded.

## Results pages

Main studies
- results/v1_volatility.md: volatility forecasting with Diebold-Mariano tests and a Hansen model confidence set
- results/m1_orderflow.md: order flow predictability against tradability on 4.2 billion book updates
- results/d1_deep_hedging.md: deep hedging against Black-Scholes and a no trade band
- results/lookahead_audit.md: memorised price history in the local model
- results/desk_backtest_gru.md and results/desk_backtest.md: the agentic desk against baselines
- results/v1c_desk_vol.md: the volatility forecast inside the desk risk layer (not supported and why)
- results/kronos_vs_gru.md: a finance foundation model zero shot against ridge and a GRU

Earlier research track
- results/ladder.md, results/h1_exploratory.md, results/u1_transformer.md, results/u2_decision.md, results/conformal.md, results/u4_flows.md, results/coverage.md, results/pilot.md
- results/c1_funding_carry.md, results/c2_surface.md, results/c3_microstructure.md, results/c4_defi.md

## Layout

```
src/holdingsalpha/
  vol/           realised variance, HAR GARCH EWMA, deep sequence models, QLIKE, Diebold-Mariano, model confidence set
  crypto/micro/  order flow imbalance features, DeepLOB and transformer models, lead-lag, Hawkes, market making
  hedging/       Heston pricer and calibration, path simulation, deep hedging with CVaR, benchmarks
  desk/          agents, tools, risk limits, paper broker, local model backend, live paper desk
  evaluation/    Newey-West, Fama-MacBeth, purged CV, deflated Sharpe, overfitting probability, trial ledger
  crypto/        options surfaces, funding and carry, DeFi, flows
  dl/ models/ features/ warehouse/ portfolio/ conformal/ execution/ forward/
cpp/             C++20 limit order book with Python bindings
scripts/         data builders and the study runs that write results/
train/           jobs for the free Kaggle GPU
tests/           unit tests including leak tests
```

## Reproducing

```
make setup
python scripts/fetch_klines_1m.py && python scripts/make_rv.py && python scripts/eval_vol.py
python scripts/train_vol_deep.py            # or scripts/kaggle_vol.py for the free Kaggle GPU
python scripts/m1_download.py && python scripts/m1_build.py && python scripts/m1_tabular.py && python scripts/m1_deep.py && python scripts/m1_eval.py
python scripts/run_d1.py
python scripts/run_desk.py --root data/crypto/binance --model gru --out results/desk_backtest_gru.md
python scripts/lookahead_audit.py --model qwen2.5:7b --cutoff 2024-01-01 --out results/lookahead_audit.md
make check
```

## Demo and live

The project runs in two modes.

Demo (default). Everything in the results pages and the demo site comes from stored data and finished runs. Nothing runs on a schedule and nothing needs an account. This is enough to understand and check the project.

Live (optional). Three GitHub Actions jobs fetch fresh public data and write hashed records to the repo:
- desk-live: one paper decision of the agentic desk on OKX public prices, scored on the next bar. No orders are sent anywhere.
- forward-test: a forecast of the next OKX funding rate written before it settles and scored afterwards.
- crypto-collect: one snapshot of the free crypto sources.

To run live once, open the Actions tab, pick a job and press Run workflow. To run live continuously, uncomment the schedule lines at the top of the workflow file. The same jobs run locally with python scripts/desk_live.py decide and python scripts/desk_live.py score.

## Data and compute

All data is free and public with no key: data.binance.vision bulk files checked against their published sha256, the OKX and Deribit public APIs, and for the equity track CC0 mirrors of SEC N-PORT filings and daily prices on Hugging Face. Raw data is never committed. Training used a laptop GPU and the free Kaggle T4. See THIRD_PARTY.md.

| Resource | Use | Terms |
| --- | --- | --- |
| data.binance.vision | bars, trades, book updates, funding | free public files, every zip checked against its published sha256 |
| OKX public API | live paper desk and funding forecasts | free, no key |
| Deribit public API | options surface snapshot | free, no key |
| Hugging Face trader298/sec-nport and AYUSHKHAIRE/all-stock-market-data-daily-updates | equity track | CC0 as stated by the publishers, third party copies |
| Ollama v0.40.25 | runs the local model | MIT, official GitHub release checked against its published sha256 |
| Qwen2.5 7B | agent model and audit | Apache 2.0 open weights |
| Kronos-small and its tokenizer | foundation model test | MIT open weights, code pinned to one commit |
| Kaggle notebooks and GitHub Actions | GPU training and scheduled jobs | free tiers |

No paid service and no card is used. No key or token is stored in the repository.

## Limits

Every study is one sample with one split. The volatility comparison gives the deep models time of day inputs that the preregistered HAR lacks. Deep hedging is tested in a simulated world. Order flow covers three months of two symbols. None of this is a trading recommendation.

## License

MIT
