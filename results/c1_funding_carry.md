# C1 funding forecasts and carry on Binance public files

Symbols BTCUSDT, ETHUSDT, BNBUSDT, XRPUSDT, SOLUSDT, DOGEUSDT, ADAUSDT, LTCUSDT. Perpetual and spot 8 hour bars with funding paid at each settlement. Files come
from data.binance.vision and each was checked against its published checksum.

## Funding forecasts

Expanding window walk forward from the 500th settlement, refit every 90 settlements. Entries are the ratio of
mean squared error to persistence and the Diebold-Mariano statistic against persistence. Below 1 and a
negative statistic beyond -2 mean the model beats persistence.

| Symbol | Settlements | AR(1) ratio | DM | AR(3) ratio | DM | HAR ratio | DM |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 7077 | 0.945 | -1.24 | 0.839 | -3.47 | 0.817 | -3.86 |
| ETHUSDT | 7077 | 0.908 | -1.87 | 0.850 | -2.55 | 0.812 | -2.92 |
| BNBUSDT | 6956 | 0.895 | -3.06 | 0.799 | -5.29 | 0.798 | -5.42 |
| XRPUSDT | 7046 | 0.935 | -0.98 | 0.892 | -1.90 | 0.854 | -2.27 |
| SOLUSDT | 6291 | 0.882 | -0.89 | 0.919 | -0.52 | 0.928 | -0.45 |
| DOGEUSDT | 6503 | 0.915 | -0.70 | 0.842 | -1.32 | 0.817 | -1.47 |
| ADAUSDT | 6986 | 0.887 | -2.34 | 0.826 | -3.06 | 0.788 | -3.41 |
| LTCUSDT | 7037 | 0.929 | -1.49 | 0.858 | -1.87 | 0.831 | -2.13 |

Model and symbol pairs beating persistence at the 2 sigma level: 12 of 24.

## Cash and carry

Long spot and short perpetual when annualised funding exceeds the entry level and exit below the exit level.
Three threshold sets were listed before running. Binance pays a baseline of about 11 percent a year when the
perpetual trades at par so the first set sits at the baseline and churns. Costs are 5 basis points taker
fee per leg and borrow 5 percent with leverage 3. Returns are per unit of capital per symbol.

| Year | Entry 10% exit 2% | Entry 15% exit 8% | Entry 25% exit 10% |
|---|---|---|---|
| 2020 | 0.1097 | 0.1171 | 0.1188 |
| 2021 | 0.2437 | 0.2571 | 0.2556 |
| 2022 | -0.0773 | 0.0000 | 0.0000 |
| 2023 | -0.0216 | 0.0204 | 0.0201 |
| 2024 | 0.0411 | 0.0627 | 0.0589 |
| 2025 | -0.0736 | -0.0028 | -0.0009 |
| 2026 | -0.0584 | -0.0026 | -0.0001 |

Whole sample Sharpe 1.80, 5.81, 4.88 in the same order.
Trials in the ledger 24. Deflated Sharpe probability of the best set 1.00.

## Reading

- Carry returns are concentrated in 2020 and 2021 and fade after as the preregistered question expects.
- A set at the funding baseline pays fees and borrow and loses. Thresholds well above baseline do better.
- Listing three sets keeps the trial count honest. No further sets were tried.
- The high Sharpe ratios come mostly from 2020 and 2021 when funding was far above baseline. Later years earn
  little. A deflated Sharpe near 1 does not mean the edge persists because the sample is one regime.
- Early years carry survivorship in the symbol list because it was chosen from names that still trade.
- Capacity and cross margining are not modelled beyond the liquidation check in the code.
