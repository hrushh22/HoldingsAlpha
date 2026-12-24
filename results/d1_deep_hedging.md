# D1: deep hedging a 30 day BTC call in a calibrated Heston world

Preregistered in Amendment 1. Everything here is simulated. The only market input is the stored Deribit
SVI snapshot in docs/surface.json. PnL and expected shortfall are in percent of the initial spot for one
short at the money call hedged once a day with the underlying.

## Calibration

Target: SVI implied vols for the 4 expiries between 14 and 100 days on grid strikes within two
at the money standard deviations (168 points). Heston prices come from the Lewis integral with
the little trap characteristic function. Vols are inverted from model prices and fitted by bounded least
squares.

| kappa | theta | xi | rho | v0 | Feller ratio |
|---|---|---|---|---|---|
| 11.342 | 0.4958 | 6.156 | -0.365 | 0.4180 | 0.297 |

RMSE 1.04 vol points overall. By expiry in days: 15d 1.18 36d 1.29 64d 0.97 92d 0.85.
Heston 30 day at the money vol 57.87 against 58.59 interpolated from the SVI
slices. The fitted vol of variance is large and the Feller ratio is 0.30 so the variance
often reaches zero. The 8 day and shorter smiles were left out because one Heston parameter set cannot fit
them together with the longer slices.

## Simulation and methods

Andersen QE scheme with 4 steps a day and hedges once a day for 30 days. Train 200,000
paths, validation 50,000, held out test 100,000, seeds 11 12 13. The
premium is the Heston price 6.6117. Monte Carlo on the test paths gives 6.5701 with
standard error 0.0339. Costs are proportional to the traded notional and include the opening trade
and the unwind at expiry.

BS delta: Black-Scholes delta at the Heston 30 day at the money vol 57.87. No-trade band:
Whalley-Wilmott width scale (cost S Gamma^2)^(1/3) around that delta with the scale picked on the
validation paths by expected shortfall. Deep hedge: an MLP with three hidden layers of 64 shared across
dates.
Inputs are log moneyness, time to expiry, the current position, an EWMA realised vol and the BS delta. The
variance state is not an input. The output is added to the BS delta and starts at zero. The loss is the
Rockafellar-Uryasev CVaR at 95 percent with a learned threshold. Adam with a one cycle schedule for
60 epochs and the epoch with the lowest validation expected shortfall is kept. One network per cost.

## Test results

| Cost bps | Method | Mean PnL | Std | ES 95 | Turnover | Cost paid | Band scale | Best epoch |
|---|---|---|---|---|---|---|---|---|
| 0 | BS delta | 0.001 | 3.930 | 11.473 | 2.508 | 0.0000 |  |  |
| 0 | No-trade band | 0.001 | 3.930 | 11.473 | 2.508 | 0.0000 | 0.00 |  |
| 0 | Deep hedge | 0.014 | 4.102 | 9.304 | 1.746 | 0.0000 |  | 48 |
| 2 | BS delta | -0.050 | 3.940 | 11.560 | 2.508 | 0.0513 |  |  |
| 2 | No-trade band | -0.035 | 3.959 | 11.437 | 1.891 | 0.0390 | 2.00 |  |
| 2 | Deep hedge | -0.022 | 4.113 | 9.361 | 1.737 | 0.0356 |  | 48 |
| 5 | BS delta | -0.127 | 3.955 | 11.689 | 2.508 | 0.1282 |  |  |
| 5 | No-trade band | -0.094 | 3.973 | 11.538 | 1.885 | 0.0972 | 1.50 |  |
| 5 | Deep hedge | -0.074 | 4.129 | 9.447 | 1.723 | 0.0882 |  | 48 |
| 10 | BS delta | -0.255 | 3.980 | 11.906 | 2.508 | 0.2563 |  |  |
| 10 | No-trade band | -0.170 | 4.029 | 11.674 | 1.699 | 0.1759 | 2.00 |  |
| 10 | Deep hedge | -0.161 | 4.151 | 9.588 | 1.710 | 0.1750 |  | 48 |

Expected shortfall differences with paired bootstrap 95 percent intervals over test paths (2000 draws).
A positive value means the deep hedge has the smaller tail loss.

| Cost bps | BS delta minus deep | Band minus deep |
|---|---|---|
| 0 | 2.169 [2.074, 2.260] | 2.169 [2.074, 2.260] |
| 2 | 2.199 [2.103, 2.290] | 2.076 [1.985, 2.164] |
| 5 | 2.242 [2.145, 2.334] | 2.091 [1.999, 2.179] |
| 10 | 2.318 [2.218, 2.411] | 2.085 [1.993, 2.177] |

Advantage over BS delta from 2 to 5 bps: 0.044 [0.041, 0.046]. From 5 to 10 bps: 0.075 [0.072, 0.078]. From 2 to 10 bps:
0.119 [0.113, 0.124].

## Verdicts

Reading fixed before the run: D1-a holds if the interval of BS delta minus deep is above zero at 2 5 and 10
bps. D1-b holds if the intervals of both increments of that advantage (2 to 5 and 5 to 10 bps) are above
zero.

D1-a: supported.
D1-b: supported.

The zero cost run is a sanity check and not a claim. The deep hedge also beats BS delta there. That gap is model risk of the BS delta in a stochastic volatility world and not a cost effect.
Most of the advantage is present without costs: 2.17 of the 2.32 at 10 bps.
The part that grows with cost is small next to the stochastic volatility part. The deep hedge also has a
higher standard deviation than BS delta at every cost. It gives up variance for a thinner left tail as the
CVaR objective asks.
The comparison with the no-trade band is exploratory.

## Limits

These results hold inside one simulated Heston world fitted to one snapshot. Real BTC paths have jumps,
regime shifts and a variance process that Heston does not capture. The large fitted vol of variance makes
the world far from Black-Scholes so the BS benchmark is weak by construction. The policy is trained and
tested on paths from the same model. The bootstrap intervals cover test path noise only and not training
seed variation or calibration error. No real fills or funding are modelled.
