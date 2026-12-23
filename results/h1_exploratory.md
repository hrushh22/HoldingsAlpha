# H1 exploratory run with real prices

Not the preregistered test. The earlier pilot already used every quarter of this mirror so no clean holdout
remains. Prices come from an open per ticker dataset with adjusted closes and a survivor tilt because stocks
that left the dataset are missing. Features at quarter t are paired with the return from t+1 to t+2.

Stock quarters 99,536 over 26 quarter ends from 2019-12-31 to 2026-03-31.
Median stocks per quarter 4,016.

Fama-MacBeth slope is on a standardised signal with log held value, 12-1 momentum and last quarter return
as controls with Newey-West errors at 2 lags. Alpha is the top minus bottom fifth return
regressed on the five factors plus momentum compounded to quarters.

| Signal | FM slope | NW t | Quintile spread alpha | NW t | Quarters |
|---|---|---|---|---|---|
| breadth_change | -0.00098 | -0.41 | -0.0027 | -0.31 | 26 |
| conviction_net_buying | 0.00256 | 1.15 | 0.0283 | 2.28 | 18 |
| n_holders | 0.01118 | 3.80 | -0.0106 | -1.78 | 26 |
| hhi | -0.00220 | -0.73 | 0.0038 | 0.64 | 26 |

## Reading

- Breadth change and ownership concentration show nothing once controls are in.
- Conviction weighted net buying has a positive spread alpha with t near 2.3 on 18 quarters. With the tests
  logged so far that does not clear a multiple testing bar. The Fama-MacBeth slope is not significant.
- The number of holders has a significant positive slope with controls but a negative spread alpha.
  The two views disagree. Held value is not market capitalisation so this may still proxy for size.
- Stocks missing from the price dataset are dropped and these are often delisted losers so results tilt toward
  survivors. The preregistered test needs a price source with delisted names.

Tests tried so far are in results/trials.csv and must be counted when judging any t statistic here.
