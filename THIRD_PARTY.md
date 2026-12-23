# Third-party data

Raw data from these sources is not redistributed in this repository. Code downloads it from the original source. Terms for each source are reviewed before any derived data is published.

| Source | Used for | Access | Terms reviewed |
|---|---|---|---|
| Deribit public API | Option chains, perpetuals, DVOL | Free, no key | Pending |
| OKX public API | Perpetual funding, open interest, mark prices | Free, no key | Pending |
| Hyperliquid info API | Perpetual funding, open interest, prices | Free, no key | Pending |
| Hugging Face dataset trader298/sec-nport | Parquet mirror of the SEC N-PORT data sets, used for the demo build | Free, no login, CC0 as stated on the dataset page. A third-party copy of public SEC data that is not checked against the originals | Pending |
| Hugging Face dataset AYUSHKHAIRE/all-stock-market-data-daily-updates | Daily adjusted prices per ticker for the exploratory study | Free, no login, CC0 as stated on the dataset page. Original source is not documented and delisted names are missing. Raw files are not committed | Pending |
| SEC EDGAR, Form N-PORT and Form 13F data sets | Fund holdings and filing times | Public domain. The site asks for a contact string in the user agent so it is not used here | Pending |
| Kenneth R. French Data Library | Factor returns | Free | Pending |
| Open Source Asset Pricing (Chen and Zimmermann) | Stock predictors | Free | Pending |
| FRED | Macro series | Free key | Pending |
| Binance public data (data.binance.vision) | Trades, klines, funding history | Free | Pending |
| Tardis.dev free samples | Historical order books and option chains | Free sample days | Pending |
| Google BigQuery public crypto datasets | Ethereum logs | BigQuery sandbox | Pending |

## Constants to verify before use in results

| Constant | File | Check against |
|---|---|---|
| USDT and USDC Ethereum contract addresses | src/holdingsalpha/crypto/flows/stablecoins.py | Tether and Circle official contract address pages |
| Uniswap v3 and ERC-20 event topic hashes | src/holdingsalpha/crypto/defi/events.py | Recomputed by a keccak test in tests/crypto/defi |
| BigQuery bytes scanned per day | src/holdingsalpha/crypto/defi/queries.py | A BigQuery dry run |
