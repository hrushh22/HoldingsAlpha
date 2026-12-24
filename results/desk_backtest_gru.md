# Agentic desk backtest

Eight hour bars of USD-M perpetual futures for 8 symbols from 2022-01-01. A GRU forecaster is refit each January on earlier bars only. Costs are a
4 bps taker fee plus square root impact and funding is paid or received each bar.
Volatility target 20 percent.

| strategy | Sharpe | annual return | max drawdown | NW t |
| --- | --- | --- | --- | --- |
| equal weight buy and hold | 0.21 | -6.2% | 69.4% | 0.47 |
| forecast no risk layer | -0.89 | -18.2% | 64.5% | -1.89 |
| forecast with risk layer | -1.06 | -4.5% | 20.4% | -2.18 |
| agents (policy backend) | -1.15 | -4.4% | 20.0% | -2.51 |

Agent runs fell back to no view in 0 of 5383 bars.

## Local model window of 45 bars

Backend ollama:qwen2.5:7b. Same tools and same risk limits as the policy backend.

| backend | final equity | max drawdown | fallbacks |
| --- | --- | --- | --- |
| policy | 990,207 | 2.0% | 0 |
| ollama:qwen2.5:7b | 972,755 | 5.2% | 13 |

The local model failed to return usable JSON in 13 of 135 agent calls (about 10 percent). Each failure fell back to no
view or full risk scaling under the same hard limits so the desk stayed within its limits throughout. On this short window
the model desk did worse than the deterministic policy. The window is too short to rank them.

## Reading

- The forecast uses only bars up to the decision time and refits only on earlier bars.
- Agents can only reduce risk. Position caps and the drawdown breaker are enforced in code.
- Rows come from one run on one sample. They are not a deployment claim.
