# U2: two-stage versus end-to-end portfolios

Both use the same per-stock network on 13 price and holdings features. Two-stage fits the rank of the next
return then feeds the forecast to a dollar neutral mean-variance layer. End-to-end trains the network through
that layer to maximise the Sharpe ratio of the resulting book. The layer uses a diagonal covariance from
trailing volatility and unit gross exposure. Costs are 20 basis points per unit traded.
Test quarters 16 from 2022-06-30 to 2026-03-31. Three seeds are averaged. Returns are
winsorised to the range -50 percent to 100 percent.

| Method | Gross Sharpe | Net Sharpe | Net mean per quarter | NW t | Turnover | Effective names |
|---|---|---|---|---|---|---|
| two_stage | 0.23 | -0.05 | -0.0004 | -0.15 | 1.17 | 709 |
| end_to_end | 1.54 | 1.12 | 0.0053 | 2.18 | 0.99 | 796 |

Difference in net return per quarter, end-to-end minus two-stage: mean 0.0057 with Newey-West t 1.47.
Alpha against the market and momentum factors compounded to quarters, with Newey-West t:
- two_stage: alpha -0.0086 with t -2.37, market beta 0.18 and momentum beta 0.05 on 16 quarters.
- end_to_end: alpha 0.0024 with t 1.68, market beta 0.06 and momentum beta 0.02 on 16 quarters.

Trials in the ledger 26. Deflated Sharpe probability of the better method 0.14.

## Reading

- Preregistered question: end-to-end beats two-stage on net Sharpe after deflation and on turnover. The point estimates favour end-to-end on both but the deflated Sharpe probability is 0.14 so the
  claim is not supported at the usual bar. The paired difference has a Newey-West t below 2.
- Sixteen quarters are a short sample so the ranking could reverse with more data.
- Weights scale with the inverse of variance so a book can lean on low volatility names. Effective names
  and the factor alphas above are the first checks. A survivor tilt in the price data flatters such a book.
- Turnover was not penalised in the training loss. Adding that is the obvious next step.
