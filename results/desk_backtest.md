# Agentic desk backtest

Eight hour bars of USD-M perpetual futures for 8 symbols from 2022-01-01. A ridge forecaster is refit each January on earlier bars only. Costs are a
4 bps taker fee plus square root impact and funding is paid or received each bar. Volatility target 20 percent.

| strategy | Sharpe | annual return | max drawdown | NW t |
| --- | --- | --- | --- | --- |
| equal weight buy and hold | 0.21 | -6.2% | 69.4% | 0.47 |
| forecast no risk layer | -1.29 | -24.7% | 75.7% | -2.83 |
| forecast with risk layer | -0.87 | -4.1% | 20.3% | -1.87 |
| agents (policy backend) | -0.69 | -3.9% | 20.0% | -1.55 |

Agent runs fell back to no view in 0 of 5383 bars.

## Reading

- The forecast uses only bars up to the decision time and refits only on earlier bars.
- Agents can only reduce risk. Position caps and the drawdown breaker are enforced in code.
- Rows come from one run on one sample. They are not a deployment claim.
