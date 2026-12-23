# Pilot study on the open N-PORT mirror

Exploratory only. It is not one of the preregistered tests and carries no claim about them.
Prices are implied by fund filings and split days are dropped. The universe is stocks held by at least
5 funds. Features at quarter t pair with the return of quarter t+1.

Stock quarters 153,418 over 25 quarter ends from 2019-12-31 to 2025-12-31.

| Signal | Universe | Periods | Mean rank IC | NW t | Hit rate | Top minus bottom fifth | NW t |
|---|---|---|---|---|---|---|---|
| breadth_change | all | 25 | -0.0118 | -0.87 | 0.56 | -0.0050 | -0.66 |
| breadth_change | larger half | 25 | 0.0031 | 0.19 | 0.60 | 0.0020 | 0.23 |
| conviction_net_buying | all | 25 | 0.0083 | 0.77 | 0.60 | 0.0054 | 1.03 |
| conviction_net_buying | larger half | 25 | 0.0161 | 1.14 | 0.64 | 0.0086 | 1.41 |
| n_holders | all | 25 | 0.0298 | 1.91 | 0.60 | 0.0199 | 3.65 |
| n_holders | larger half | 25 | 0.0386 | 2.06 | 0.72 | 0.0165 | 2.83 |
| hhi | all | 25 | -0.0375 | -2.31 | 0.32 | -0.0227 | -3.33 |
| hhi | larger half | 25 | -0.0392 | -2.03 | 0.32 | -0.0177 | -2.72 |

## Reading

- The two change signals from the literature show no reliable relation with next quarter returns.
- The two ownership level signals look stronger but eight signal and universe pairs were tried.
  A multiple testing bar is about 2.7 and the level signals do not clear it on rank IC.
- Ownership level is close to a size and popularity measure and no controls are applied in this pilot.
- 25 quarters is a short sample and prices implied by filings are noisy. Nothing here is a finding.
- The preregistered H1 test uses factor controls and real prices and has not been run.
