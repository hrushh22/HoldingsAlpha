# Look-ahead audit of the local model

Model qwen2.5:7b. Stated training cutoff 2024-01-01. 100 random dates on each side from 2020-06 on.
The prompts contain only a date. No prices or news are given.

| period | price answers | median abs log error | direction answers | direction hit rate |
| --- | --- | --- | --- | --- |
| before cutoff | 100 | 0.102 | 100 | 0.480 |
| after cutoff | 98 | 0.783 | 100 | 0.560 |

The median price error after the cutoff is 7.7 times the error before it.

## Finding

The model recalls Bitcoin price levels from a date alone with a median error of about 10 percent before its cutoff and
about 78 log points after it. Its weights hold price history. Any backtest that shows this model dates or prices from
before its cutoff can leak. It has no skill at calling the next day direction from the date on either side, so the leak
is in levels and not in daily moves. The cutoff date is the vendor statement and the true cutoff may differ.

## Reading

- A direction hit rate near 0.5 on both sides means the model cannot call the next day from the date.
  A rate clearly above 0.5 before the cutoff only would be memorisation and a leak risk for any backtest
  that shows the model dates or news.
- A price error far below that of a naive guess before the cutoff means the weights hold price history.
- The desk prompts carry no dates and no prices from before the decision time. The tools return only
  features cut at the decision bar.
