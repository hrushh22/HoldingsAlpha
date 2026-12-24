# Kronos zero shot against ridge and a GRU

Next eight hour bar, 8 USD-M perpetual futures, bars from 2023-01-01 to 2026-11-30.
Kronos-small is used as released with no training on these data and a 256 bar context.
Ridge and the GRU are refit each January on earlier bars only.
Long short holds the top 2 and bottom 2 symbols and pays a 4 bps fee on turnover.
Funding is not included here. Mean is in bps per bar. t values use Newey-West.

| model | mean rank IC | IC NW t | long short Sharpe | net bps per bar | net NW t |
| --- | --- | --- | --- | --- | --- |
| kronos | -0.0059 | -1.00 | -3.02 | -12.6 | -5.97 |
| ridge | -0.0116 | -1.84 | -0.63 | -2.9 | -1.20 |
| gru | +0.0163 | 2.57 | -0.79 | -3.6 | -1.52 |

Bars scored: 4289.

## Reading

- A rank IC near zero with a small t means no usable ranking signal at this horizon.
- Eight symbols make each cross section tiny so one bar IC is very noisy.
- One sample and one split. Treat the numbers as a test of the idea and not as a trading claim.
