# C3: BTCUSDT microstructure on 2026-11-10

Trades from data.binance.vision, each file checked against its published checksum. The window is 14:00 to
14:30 UTC for lead-lag and the first two minutes of it for the Hawkes fit.

## Perpetual and spot lead-lag

Trades in the window: spot 9,836 and perpetual 18,300 distinct timestamps.
Hayashi-Yoshida correlation of log price changes with the perpetual shifted by each lag between minus
and plus half a second. A positive lag means the perpetual follows spot.

Correlation is highest at a lag of -50 ms. The ratio of squared correlation at
positive to negative lags is 0.55. A ratio above one means spot leads the perpetual.

## Order flow clustering

Bivariate Hawkes fit on 5,283 perpetual market orders. Branching ratio 0.73, which is the
share of orders triggered by earlier orders. Time rescaling KS statistics by mark: 0.585 (p 0.000), 0.547 (p 0.000).

## Reading

- One day and one window show the tooling. They are not a result about the market in general.
- A small KS p value means the exponential kernel does not fully describe the flow.
- The ratio is below one and the peak lag is negative so the perpetual moved first by about 50 ms in this window.
  That fits the common view that derivatives lead spot but one half hour does not establish it.
- The KS statistics near 0.55 are a poor fit. Trades are split into many fills at nearly the same instant and
  the one exponential kernel cannot reproduce that. A sum of two kernels or aggregation of fills would be next.
