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

None.
