# V1 volatility forecasting

Study V1 of Amendment 1 in results/preregistration.md. The claims and tests are as written there.

Data: one minute klines of USD-M perpetuals from data.binance.vision verified by sha256 checksum for ADAUSDT BNBUSDT BTCUSDT DOGEUSDT ETHUSDT LTCUSDT SOLUSDT XRPUSDT. Hourly realised variance is the sum of squared one minute log returns. Hours with fewer than 50 minutes are dropped.

Test sample: 2024-01-01 to 2026-11-30 on the rows every model covers. Models are refit each 1 January on all earlier data. The first fit uses data to 2023-12-31. Loss is QLIKE on variance. Pooled numbers average the loss across symbols each hour first.

HAR form: fitted by OLS on log rv with a lognormal mean correction and on rv in levels. The form with the lower QLIKE on 2023 (fit on earlier data) is kept per symbol and horizon. The log form won for 7 of 8 symbols at 1 hour and 7 of 8 at 24 hours.

EWMA is RiskMetrics smoothing of hourly rv with the decay chosen by QLIKE on the fitting data. Its 24 hour forecast is 24 times the one hour forecast. GARCH(1,1) is fitted by Gaussian maximum likelihood on hourly log returns with zero mean.

## Horizon 1 hour

Hours in the pooled sample: 25558.

| model | QLIKE | ratio to HAR | DM t vs HAR | MCS p | in 10% MCS |
|---|---|---|---|---|---|
| ewma | 0.3517 | 0.751 | -3.33 | 0.000 | no |
| garch | 0.3919 | 0.837 | -1.86 | 0.000 | no |
| har | 0.4681 | 1.000 | nan | 0.000 | no |
| lstm | 0.2464 | 0.526 | -4.76 | 0.199 | yes |
| patchtst | 0.2574 | 0.550 | -4.87 | 0.006 | no |
| s4d | 0.2432 | 0.520 | -4.68 | 1.000 | yes |
| tcn | 0.2450 | 0.524 | -4.72 | 0.199 | yes |

DM uses Newey-West errors with 13 lags. A negative t means the model has lower loss than HAR. The MCS uses the Tmax statistic with 1000 moving block bootstrap draws of length 24 hours.

Per symbol QLIKE:

| symbol | ewma | garch | har | lstm | patchtst | s4d | tcn |
|---|---|---|---|---|---|---|---|
| ADAUSDT | 0.3137 | 0.3263 | 0.4515 | 0.2108 | 0.2220 | 0.2079 | 0.2068 |
| BNBUSDT | 0.3279 | 0.3757 | 0.4013 | 0.2495 | 0.2545 | 0.2432 | 0.2490 |
| BTCUSDT | 0.3805 | 0.4349 | 0.4803 | 0.2593 | 0.2656 | 0.2546 | 0.2654 |
| DOGEUSDT | 0.3950 | 0.4033 | 0.5393 | 0.2613 | 0.2786 | 0.2607 | 0.2592 |
| ETHUSDT | 0.3890 | 0.4343 | 0.4712 | 0.2774 | 0.2813 | 0.2768 | 0.2743 |
| LTCUSDT | 0.3236 | 0.3861 | 0.4359 | 0.2394 | 0.2471 | 0.2308 | 0.2371 |
| SOLUSDT | 0.2929 | 0.3485 | 0.3659 | 0.2076 | 0.2112 | 0.2037 | 0.2015 |
| XRPUSDT | 0.3913 | 0.4259 | 0.5991 | 0.2663 | 0.2988 | 0.2682 | 0.2669 |

## Horizon 24 hours

Hours in the pooled sample: 25535.

| model | QLIKE | ratio to HAR | DM t vs HAR | MCS p | in 10% MCS |
|---|---|---|---|---|---|
| ewma | 0.4501 | 1.430 | 4.26 | 0.000 | no |
| garch | 0.3271 | 1.039 | 0.45 | 0.128 | yes |
| har | 0.3147 | 1.000 | nan | 0.002 | no |
| lstm | 0.2797 | 0.889 | -4.61 | 0.128 | yes |
| patchtst | 0.2907 | 0.924 | -1.47 | 0.207 | yes |
| s4d | 0.2709 | 0.861 | -6.97 | 0.557 | yes |
| tcn | 0.2659 | 0.845 | -5.15 | 1.000 | yes |

DM uses Newey-West errors with 48 lags. A negative t means the model has lower loss than HAR. The MCS uses the Tmax statistic with 1000 moving block bootstrap draws of length 120 hours.

Per symbol QLIKE:

| symbol | ewma | garch | har | lstm | patchtst | s4d | tcn |
|---|---|---|---|---|---|---|---|
| ADAUSDT | 0.5635 | 0.3611 | 0.4077 | 0.4032 | 0.4274 | 0.3739 | 0.3494 |
| BNBUSDT | 0.3264 | 0.3016 | 0.2355 | 0.2174 | 0.2242 | 0.2114 | 0.2160 |
| BTCUSDT | 0.4255 | 0.2994 | 0.2376 | 0.1848 | 0.1821 | 0.1789 | 0.1883 |
| DOGEUSDT | 0.5328 | 0.3748 | 0.3745 | 0.3366 | 0.3523 | 0.3328 | 0.3291 |
| ETHUSDT | 0.4079 | 0.2649 | 0.2509 | 0.2037 | 0.1975 | 0.2011 | 0.1998 |
| LTCUSDT | 0.3568 | 0.3057 | 0.3229 | 0.2776 | 0.3047 | 0.2776 | 0.2621 |
| SOLUSDT | 0.2982 | 0.2420 | 0.2067 | 0.1887 | 0.1776 | 0.1787 | 0.1749 |
| XRPUSDT | 0.6894 | 0.4671 | 0.4820 | 0.4254 | 0.4601 | 0.4125 | 0.4073 |

## Verdicts

V1-a: supported. lstm s4d tcn beat HAR at 24 hours pooled with a DM t below minus 2.

V1-b: supported. HAR is excluded from the 10 percent MCS at 1 hour with p 0.000. The set is lstm s4d tcn.

Reading note: the preregistered HAR has daily weekly and monthly terms only. It has no last hour term and no time of day effect. At one hour it reacts slowly to a new shock while EWMA and GARCH update every hour. That is why HAR is weak at one hour and strong at 24 hours. V1-b can therefore be met by a classical model alone and says little about the deep models on its own.

V1-c is evaluated in the desk risk layer and is not part of this file.
