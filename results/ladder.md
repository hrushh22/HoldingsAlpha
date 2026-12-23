# Model ladder on the open N-PORT mirror

Exploratory. Walk-forward fits with a two quarter label embargo. Features at quarter t are paired with the
return from quarter end t+1 to t+2. Prices come from an open dataset with a survivor tilt.
Test quarters 16 from 2022-06-30 to 2026-03-31 and 61,668 stock quarters.
Costs are 20 basis points one way on every name replaced in the top and bottom fifth.

| Model | Mean rank IC | NW t | Hit | Gross Sharpe | Net Sharpe | Net mean per quarter | NW t | Turnover |
|---|---|---|---|---|---|---|---|---|
| holdings_composite | 0.0101 | 0.69 | 0.62 | 0.00 | -0.11 | -0.0022 | -0.22 | 0.56 |
| momentum | 0.0165 | 0.74 | 0.62 | -0.48 | -0.55 | -0.0146 | -1.19 | 0.46 |
| reversal | -0.0151 | -1.08 | 0.44 | -0.00 | -0.12 | -0.0032 | -0.32 | 0.77 |
| ridge | 0.0061 | 0.31 | 0.56 | -0.47 | -0.54 | -0.0168 | -1.37 | 0.53 |
| elastic_net | 0.0070 | 0.35 | 0.62 | -0.51 | -0.57 | -0.0189 | -1.46 | 0.53 |
| gbm | 0.0145 | 1.15 | 0.69 | -0.13 | -0.22 | -0.0055 | -0.49 | 0.57 |
| mlp | 0.0180 | 1.51 | 0.75 | 0.17 | 0.05 | 0.0011 | 0.11 | 0.64 |

Best by net Sharpe is mlp. Trials in the ledger 19.
Deflated Sharpe probability of the best model 0.21. A value near 1 means skill is likely.
Probability of backtest overfitting across the seven strategies 0.76 using 8 blocks.

## Reading

- Models with a net Newey-West t above 2: 0 of 7.
- Models with a rank IC t above 2: 0 of 7.
- No fitted model beats the fixed rules by a margin that survives costs and the trial count.
- Sharpe ratios on 16 quarters are very imprecise. The deflated value and the overfitting probability
  are the honest summary and both say the best model is not distinguishable from luck.
- The preregistered tests still need a delisting aware price source and a window not used here.
