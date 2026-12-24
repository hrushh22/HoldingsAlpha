# Preregistration

This file lists every question the project will answer. It was committed before any test window number exists. Each question is reported whether the answer is positive or negative. Changes after the first test result are made only by appending a dated amendment below. Existing text is never edited.

## Rules that apply to every question

- Every configuration tried is written to the trial ledger. Sharpe ratios are deflated by the ledger count.
- Holdout data is scored once at the end of the modelling phase.
- Features use only data available at the filing acceptance time plus one trading day.
- Neural models use 3 seeds. Standard errors use Newey-West with a lag stated in the result.
- Micro-cap and size split checks are reported next to every headline number.

## Equity track

- H1: holdings features predict next-month and next-quarter returns after Fama-French five factor, momentum and OSAP controls.
- H2: nonlinear models beat a linear composite on out-of-sample R squared and on deflated Sharpe.
- H3: predicted buying pressure adds information beyond realised past buying.
- H4: zero-shot time series foundation models do not beat ridge.
- U1-a: pretraining improves out-of-sample rank IC over training from scratch at equal compute.
- U1-b: cross-stock attention beats the same model with attention removed.
- U1-c: out-of-sample performance keeps improving with model size within the tested range.
- U2: the end-to-end portfolio beats the two-stage portfolio on net Sharpe after deflation and on turnover.
- U3: adaptive conformal inference holds coverage within 2 points of target in every calendar year where split conformal does not.
- U4: flow-induced pressure moves prices and at least half of the move reverses within 12 months.
- U5: live rank IC over the first 6 months falls inside the 90 percent bootstrap range of the backtest.

## Crypto track

- C1: the best funding forecast beats persistence out of sample by a Diebold-Mariano test and carry returns after costs shrink from 2020 to 2026.
- C2: SSVI beats raw SVI on out-of-sample implied volatility error for held-out strikes and implied volatility exceeds later realised volatility on average. Whether a delta-hedged short straddle earns that premium after bid-ask costs is reported either way.
- C3: the perpetual leads spot on the same venue and the largest venue leads smaller ones at sub-second horizons.
- H6: fitted Avellaneda-Stoikov beats the best fixed spread on PnL per unit of inventory risk on held-out days.
- C4: realised loss versus rebalancing scales with price variance as the model predicts within a stated tolerance and fee income covers it in some pools but not others.
- C5: flow measures predict next-day returns beyond lagged returns and funding. An event study around large flow days shows whether any effect reverses.

## Amendments

### Amendment 1 (2026-12-24): volatility, order flow and hedging studies

Written before any data for these studies was downloaded or any model was fit.

V1 volatility forecasting. Data: one minute klines of USD-M perpetual futures for BTC ETH BNB XRP SOL DOGE ADA LTC from data.binance.vision with checksums. Target: realised variance over the next 1 hour and the next 24 hours from one minute log returns. Models: EWMA, GARCH(1,1), HAR-RV with daily weekly and monthly terms, LSTM, TCN, PatchTST, a small state space model and Kronos zero shot. Split: train to 2023-12-31 then walk forward with yearly refits and test from 2024-01-01 to the last available day. Loss: QLIKE on variance. Tests: Diebold-Mariano against HAR with Newey-West errors and a model confidence set at the 10 percent level.
- V1-a: at least one deep model has lower QLIKE than HAR at the 24 hour horizon pooled over symbols with a Diebold-Mariano t below minus 2.
- V1-b: HAR is excluded from the 10 percent model confidence set at the 1 hour horizon.
- V1-c: replacing the 21 bar volatility estimate in the desk risk layer with the best V1 forecast lowers realised portfolio volatility error against the 20 percent target and does not lower Sharpe by more than 0.1.

M1 order flow. Data: bookTicker and aggTrades of BTCUSDT and ETHUSDT perpetuals for three consecutive months with checksums. Target: sign and size of the mid price change over 1 5 10 and 60 seconds. Models: order flow imbalance and queue imbalance linear models, logistic regression, gradient boosting, a DeepLOB style CNN LSTM and a small transformer on event sequences. Split by day: first 60 percent train, next 20 percent validation, last 20 percent test.
- M1-a: on test days the best model has directional accuracy above 55 percent at the 1 second horizon excluding zero moves.
- M1-b: the deep models beat the linear order flow model on test log loss at 5 and 10 seconds.
- M1-c: a taker strategy that trades on the best signal at 4 bps per side loses money net of costs. A maker version that only posts on the predicted side is reported with its fill assumption.

D1 deep hedging. A Heston model calibrated to the stored Deribit SVI surface simulates paths. A neural policy hedges a 30 day at the money call with proportional costs of 2 5 and 10 bps and is compared with Black-Scholes delta hedging at the calibrated volatility and with a no trade band delta hedge.
- D1-a: at every cost level the policy has lower 95 percent expected shortfall of hedging PnL than Black-Scholes delta on held out simulated paths.
- D1-b: the advantage grows with the cost level.

Anything not listed here is exploratory and is labelled as such.
