# V1-c: deep volatility forecast inside the desk risk layer

The desk with the ridge forecaster and the hard risk limits is run twice from 2024-01-01. Only the volatility
input to the 20 percent volatility target changes: the 21 bar rolling estimate
or the tcn 24 hour forecast made at the bar close. The gap is the mean absolute difference
between the 90 day rolling realised volatility
of the desk and the 20 percent target.

| volatility input | realised volatility | mean abs gap to target | Sharpe |
| --- | --- | --- | --- |
| 21 bar estimate | 8.3% | 14.2% | -0.39 |
| tcn forecast | 7.7% | 14.0% | -0.69 |

V1-c: not supported.
The preregistered test asks for a smaller gap to the target and a Sharpe no more than 0.1 lower.

- Sharpe is negative in both runs because the return forecaster has no edge. The study is about risk control.
- The drawdown breaker and caps act in both runs and can mask part of the difference.
- The desk ran at about 8 percent realised volatility in both runs against a 20 percent target. The drawdown
  breaker kept risk halved or flat for long stretches because the return forecaster loses money. With the target
  rarely binding the volatility input has little room to matter. A fair test of V1-c needs a forecaster that does
  not trip the breaker or a run with the breaker off. Both would be new exploratory runs and are not done here.
- The better volatility forecasts are a clear result on their own in v1_volatility.md. This file only shows that
  they do not rescue a desk whose return signal has no edge.
