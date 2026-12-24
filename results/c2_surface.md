# C2: BTC options surface from a live Deribit snapshot

Snapshot taken when this report was generated. BTC index near 47,415. Points are out of the money mark
implied volatilities from the public book summary. Each expiry gets a raw SVI slice. One SSVI surface is
fitted
across expiries with the sufficient no-arbitrage conditions as constraints.

| Expiry | Days | Strikes | SVI RMSE in vol points | Butterfly violations on the grid |
|---|---|---|---|---|
| 2026-12-27 | 3 | 17 | 0.42 | 0 |
| 2027-01-01 | 8 | 21 | 0.59 | 0 |
| 2027-01-08 | 15 | 16 | 0.32 | 0 |
| 2027-01-29 | 36 | 76 | 1.30 | 0 |
| 2027-02-26 | 64 | 50 | 0.87 | 0 |
| 2027-03-26 | 92 | 66 | 0.89 | 0 |
| 2027-06-25 | 183 | 64 | 0.41 | 0 |
| 2027-09-24 | 274 | 67 | 0.31 | 0 |

SSVI shared parameters: rho -0.387, eta 1.442, gamma 0.500. Mean RMSE across expiries 6.54 vol points against the per-expiry SVI average of 0.64.
Calendar spread violations across adjacent SVI slices on the grid: 0 of 427 cells.

## Variance risk premium reading

Surface implied volatility at 30 days 58.6%. DVOL 63.8. Realised volatility over the last 30 days of the downloaded Binance files 49.0%. The files end earlier.
Implied minus realised +9.6% but the windows differ. One snapshot proves nothing.

## Reading

- This is one live snapshot so it demonstrates the surface tooling and not a trading result.
- SSVI fits worse than per-expiry SVI here because it shares parameters across expiries. In return its
  conditions rule out butterfly and calendar arbitrage by construction. That is the trade it offers.
- The preregistered C2 question needs many snapshots. The hourly collector is building that history.
