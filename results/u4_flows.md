# U4: fund flow pressure and price reversal

Fund flow is inferred as the change in net assets not explained by the return of the prior quarter holdings.
Only funds with at least 80% of net assets in matched common stock are used and flows are
clipped at the 1st and 99th percentiles. Pressure on a stock is the value weighted flow of its holders
in the prior quarter with at least 20 holders. Each quarter the top decile is compared with the
bottom decile. Funds are limited to calendar quarter end reports.

Funds with a usable flow: 36,687 fund quarters. Stock quarters with pressure: 46,805.

## Top minus bottom decile return

Horizon 0 is the quarter of the flow and horizon k is the k-th quarter after it. Newey-West t.

| horizon | mean | t | quarters |
| --- | --- | --- | --- |
| 0 | +0.0375 | 3.28 | 27 |
| 1 | -0.0157 | -1.75 | 27 |
| 2 | -0.0077 | -0.75 | 27 |
| 3 | -0.0114 | -1.00 | 26 |
| 4 | -0.0116 | -1.18 | 25 |

Sum of the next four quarters has mean -0.0441 with t -2.51. Share of the first
quarter move that reverses within a year is 148%.

## Reading

- U4 claims the flow move reverses by at least half within 12 months.
- The inferred flow is noisy and the horizon 0 return overlaps the period in which the flow is measured.
  The ratio above is therefore a descriptive number and not a causal estimate.
- Prices come from the free per ticker files so delisted names are missing.
