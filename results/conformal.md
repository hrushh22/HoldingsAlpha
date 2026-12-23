# Conformal coverage on walk-forward predictions

Target is the raw next quarter stock return with a zero point forecast and the score is the absolute return
divided by the stock's trailing quarterly volatility. Intervals are the return forecast plus or minus the
score quantile times volatility. The target level is 90% coverage. Split conformal freezes its
calibration after 4 quarters. Adaptive conformal grows its history and moves its level with step
0.05 using each quarter's miss rate. A rank target was also tried and holds coverage trivially because
ranks are uniform in every quarter so it cannot test shift.

| Year | Split coverage | Adaptive coverage | Split width | Adaptive width |
|---|---|---|---|---|
| 2023 | 0.852 | 0.870 | 24.077 | 25.990 |
| 2024 | 0.850 | 0.888 | 24.077 | 27.305 |
| 2025 | 0.848 | 0.882 | 24.077 | 27.551 |
| 2026 | 0.902 | 0.941 | 24.077 | 29.032 |

Years within 2 points of target: split 1 of 4 and adaptive 2 of 4.

Of the 3 years where split conformal missed the 2 point band adaptive conformal restored 2. The preregistered claim needs all of them so it is not supported here.
Widths are in units of trailing daily volatility. Years have few quarters so each coverage figure is noisy.
