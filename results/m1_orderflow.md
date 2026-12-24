# M1 order flow study

Preregistered in results/preregistration.md Amendment 1. Claims and split are as written there. Anything not named in the claims is exploratory.

## Verdicts

- M1-a: supported. The best model on validation (gradient boosting) has test directional accuracy of 78.7 percent on BTCUSDT and 74.7 percent on ETHUSDT at 1 second excluding zero moves.
- M1-b: not supported as written. The transformer beats the linear order flow model on test log loss at 5 and 10 seconds on both symbols (17 or 18 of 18 test days each). The DeepLOB style CNN LSTM beats it on BTCUSDT only and is worse on ETHUSDT on most test days. The claim says the deep models so both had to win.
- M1-c: supported. The taker rule loses money net of 4 bps per side in every symbol and horizon. The maker rule also loses: once the fill condition is applied the filled trades are on the wrong side of the move before any fee.

## Data

- Source: data.binance.vision daily bookTicker and aggTrades for BTCUSDT and ETHUSDT USD-M perpetuals. Every zip was checked against its published sha256 file before use.
- Window: 2023-12-01 to 2024-02-29 (91 days). This is the most recent run of three full calendar months where both file types exist for both symbols. bookTicker files stop at 2024-03-30.
- Size: 182 bookTicker zips (39.8 GB) holding 4.23 billion best level updates and 182 aggTrades zips (2.4 GB). To stay under the disk budget each bookTicker zip was converted and then removed. Its url and sha256 are in data/crypto/m1/removed_zips.csv so it can be refetched and checked.
- Split by whole day as preregistered: train 2023-12-01 to 2024-01-24 (55 days), validation 2024-01-25 to 2024-02-11 (18 days), test 2024-02-12 to 2024-02-29 (18 days).

## Method

Book state at time t is the last update with exchange transaction time at or before t. Features use only data in (t minus w, t]. Targets use the mid at t plus h. Tests in tests/micro check that changing anything after t leaves features at t unchanged.

- Clock features on a 100 ms grid kept every second (86,310 rows per symbol day after a 30 second warm up and a 60 second tail): Cont Kukanov Stoikov order flow imbalance over 0.1 0.5 1 5 10 and 30 seconds, best level queue imbalance, spread in bps, depth, microprice offset, update counts, signed trade volume and trade counts over the same windows, past mid returns and book age.
- Event sequences for the deep models: the last 100 book updates before each 5 second anchor with 9 per event inputs (mid change, mid relative to the anchor, spread, log queue sizes, queue imbalance, event order flow imbalance scaled by depth, log time gap, signed trade volume since the previous update).
- Targets: sign of the mid change over 1 5 10 and 60 seconds with a zero class and the change in bps.
- Models per symbol: OLS of the mid change on order flow imbalance; the linear order flow model (multinomial logit on order flow imbalance windows and queue imbalance); multinomial logit on all features; sklearn HistGradientBoosting with the number of trees chosen on validation log loss; a DeepLOB style CNN LSTM; a 2 layer transformer. The deep models were trained on Apple mps with early stopping on validation loss.
- Tabular models are scored on every second of the test days. Deep models are scored on the 5 second anchors. M1-b compares on the same anchors.

## Directional accuracy on test days excluding zero moves

| symbol | horizon | OFI OLS | OFI logit | logit | boosting | DeepLOB | transformer |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 1 s | 71.3 | 78.4 | 78.4 | 78.7 | 78.3 | 78.3 |
| BTCUSDT | 5 s | 61.7 | 66.7 | 66.7 | 66.5 | 66.7 | 66.6 |
| BTCUSDT | 10 s | 58.4 | 62.1 | 62.2 | 61.3 | 61.9 | 62.2 |
| BTCUSDT | 60 s | 52.9 | 53.9 | 53.9 | 53.9 | 54.0 | 53.0 |
| ETHUSDT | 1 s | 68.3 | 74.1 | 74.2 | 74.7 | 73.0 | 74.0 |
| ETHUSDT | 5 s | 58.2 | 61.7 | 61.8 | 62.0 | 61.5 | 61.3 |
| ETHUSDT | 10 s | 55.6 | 58.0 | 58.1 | 58.2 | 57.9 | 57.8 |
| ETHUSDT | 60 s | 52.0 | 52.6 | 52.6 | 51.4 | 52.5 | 52.0 |

Percent. Test rows with a nonzero move at 1 second: 566,385 for BTCUSDT and 665,479 for ETHUSDT on the 1 second grid. Validation accuracy at 1 second was higher (81 to 82 percent) than test.

## Log loss on test days (3 classes, 5 second anchors)

| symbol | horizon | OFI logit | logit | boosting | DeepLOB | transformer |
|---|---|---|---|---|---|---|
| BTCUSDT | 1 s | 0.808 | 0.698 | 0.661 | 0.719 | 0.708 |
| BTCUSDT | 5 s | 1.039 | 0.936 | 0.910 | 1.002 | 0.951 |
| BTCUSDT | 10 s | 0.991 | 0.921 | 0.913 | 0.983 | 0.935 |
| BTCUSDT | 60 s | 0.752 | 0.741 | 0.739 | 0.757 | 0.750 |
| ETHUSDT | 1 s | 0.899 | 0.795 | 0.769 | 1.147 | 0.825 |
| ETHUSDT | 5 s | 1.031 | 0.949 | 0.934 | 1.196 | 0.982 |
| ETHUSDT | 10 s | 0.932 | 0.886 | 0.874 | 1.007 | 0.908 |
| ETHUSDT | 60 s | 0.733 | 0.726 | 0.730 | 0.738 | 0.735 |

Paired by test day against the linear order flow model (mean log loss difference per day, days the deep model was better out of 18, t statistic over days):

| symbol | horizon | DeepLOB | transformer |
|---|---|---|---|
| BTCUSDT | 5 s | minus 0.037, 12 days, t minus 2.8 | minus 0.088, 18 days, t minus 10.2 |
| BTCUSDT | 10 s | minus 0.008, 11 days, t minus 0.7 | minus 0.055, 17 days, t minus 7.5 |
| ETHUSDT | 5 s | plus 0.165, 2 days, t 4.5 | minus 0.050, 17 days, t minus 8.2 |
| ETHUSDT | 10 s | plus 0.074, 3 days, t 3.5 | minus 0.024, 17 days, t minus 3.8 |

Gradient boosting on hand built features has the lowest log loss in 7 of 8 cells. The DeepLOB style model on ETHUSDT had its best validation loss at the fourth epoch with a noisy curve and is badly calibrated on test. Neither deep model adds anything over the logit at 60 seconds.

## Tradability on test days

Signal: the tabular model with the best validation log loss at that horizon (boosting except BTCUSDT 60 s where it was the logit). Signal strength is P(up) minus P(down). One position at a time on the 1 second grid held for h seconds. The threshold is chosen on validation days from 0 to 0.7 by net PnL per day with at least 20 trades and then applied once to test days. PnL is in bps of the traded notional.

- Taker: buy at the ask or sell at the bid at t and close by crossing the spread at t plus h. Fee 4 bps per side (8 bps round trip).
- Maker: post on the predicted side at the best bid or ask at t. Fill assumption: filled only if a later aggregated trade in (t, t plus h] prints strictly through the posted price. A filled position is closed as a taker at t plus h. Fees 2 bps maker on entry and 4 bps taker on exit. Unfilled orders cost nothing.

| symbol | horizon | rule | trades | gross bps per trade | net bps per trade | net bps per day | fill rate |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 1 s | taker | 33,557 | 0.48 | minus 7.52 | minus 14,026 | |
| BTCUSDT | 5 s | taker | 2,195 | 0.56 | minus 7.44 | minus 908 | |
| BTCUSDT | 5 s | maker | 78 | minus 1.00 | minus 7.00 | minus 30 | 3.6 percent |
| BTCUSDT | 10 s | taker | 47 | 0.86 | minus 7.14 | minus 19 | |
| BTCUSDT | 10 s | maker | 135 | minus 0.91 | minus 6.91 | minus 52 | 7.7 percent |
| BTCUSDT | 60 s | taker | 57 | minus 7.58 | minus 15.58 | minus 49 | |
| BTCUSDT | 60 s | maker | 55 | minus 7.48 | minus 13.48 | minus 41 | 96.5 percent |
| ETHUSDT | 1 s | taker | 19,726 | 0.59 | minus 7.41 | minus 8,121 | |
| ETHUSDT | 5 s | taker | 54 | 0.78 | minus 7.22 | minus 22 | |
| ETHUSDT | 5 s | maker | 321 | minus 1.03 | minus 7.03 | minus 125 | 11.7 percent |
| ETHUSDT | 10 s | taker | 90 | 0.55 | minus 7.45 | minus 37 | |
| ETHUSDT | 10 s | maker | 493 | minus 1.13 | minus 7.13 | minus 195 | 18.4 percent |
| ETHUSDT | 60 s | taker | 923 | minus 0.21 | minus 8.21 | minus 421 | |
| ETHUSDT | 60 s | maker | 707 | minus 1.92 | minus 7.92 | minus 311 | 76.6 percent |

The signal is real but small. Taker trades earn 0.5 to 0.9 bps per trade before fees after crossing a spread that is only about 0.02 to 0.05 bps wide. That is a tenth of the 8 bps round trip fee. Even picking the threshold on test days with hindsight the best gross edge was about 3.5 bps on 50 trades. The maker rule avoids the spread and most of the fee but the fill condition selects exactly the cases where the price moved through the order. Filled maker trades lose about 1 to 2 bps before fees. This is adverse selection and it is the reason a fill model matters more than the classifier for passive execution.

## What this shows

Short horizon direction in BTC and ETH perpetuals is highly predictable from the top of the book: queue imbalance and order flow imbalance alone give 74 to 78 percent at 1 second. Accuracy decays fast with the horizon and is near 53 percent at 60 seconds. Learned sequence models match but do not beat gradient boosting on hand built features in this setting. None of it is tradable at retail taker fees. A maker strategy would need queue position and a better fill model than the trade through rule to say more.

## Limits

- Three months of one regime (a strong BTC uptrend in February 2024). Test accuracy was 3 to 7 points below validation at 1 second.
- Only the best bid and ask are public in this archive. DeepLOB was designed for 10 levels so the CNN LSTM here sees less than in the original paper.
- Deep models are scored every 5 seconds and tabular models every second. M1-b uses the shared 5 second anchors.
- Latency is ignored. Every rule acts on the book at t with no delay which favours the strategies.
- One seed per deep model. Each deep model was trained once per symbol with early stopping on the preregistered validation days.

## Reproduce

    python scripts/m1_download.py     # checksummed download, waits for the builder
    python scripts/m1_build.py        # features, sequences, removes raw book zips
    python scripts/m1_tabular.py
    python scripts/m1_deep.py deeplob
    python scripts/m1_deep.py transformer
    python scripts/m1_eval.py         # writes data/crypto/m1/eval.json

Code: src/holdingsalpha/crypto/micro/orderflow.py and src/holdingsalpha/crypto/micro/deep_lob.py. Tests: tests/micro.
