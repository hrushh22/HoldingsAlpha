# Third-party data, models and tools

Raw data from these sources is not redistributed in this repository. Code downloads it from the original source. No source here needs a paid plan or a card, and no key or token is stored in the repository.

## Used in the results

| Source | Used for | Access and terms |
|---|---|---|
| Binance public data (data.binance.vision) | One minute and eight hour klines, trades, best bid and ask updates, funding history | Free public files. Every zip is checked against its published sha256 file |
| OKX public API | Live paper desk bars and funding, funding forecasts | Free, no key |
| Deribit public API | Option chain snapshot for the volatility surface and the Heston calibration | Free, no key |
| Ethereum public RPC (ethereum-rpc.publicnode.com) | Uniswap v3 swap logs for the DeFi run | Free, no key, recent blocks only |
| Hugging Face dataset trader298/sec-nport | Parquet mirror of the SEC N-PORT data sets for the equity track | Free, no login, CC0 as stated on the dataset page. A third-party copy of public SEC data that is not checked against the originals |
| Hugging Face dataset AYUSHKHAIRE/all-stock-market-data-daily-updates | Daily prices per ticker for the equity track | Free, no login, CC0 as stated on the dataset page. Original source is not documented and delisted names are missing |
| Kenneth R. French Data Library | Factor returns | Free download |
| Qwen2.5 7B through Ollama | Agent model and the look-ahead audit | Apache 2.0 open weights |
| Ollama v0.40.25 | Runs the local model | MIT, official GitHub release checked against its published sha256 |
| Kronos-small and Kronos-Tokenizer-base (NeoQuasar on Hugging Face, code at github.com/shiyu-coder/Kronos) | Foundation model test | MIT. Code pinned to one commit |
| Kaggle notebooks | GPU training | Free tier with a weekly GPU quota |
| GitHub Actions and Pages | CI, optional live jobs, results site | Free for public repositories |

## Supported in code but not used in any result

| Source | Why not used |
|---|---|
| SEC EDGAR | The site asks for a contact string in the user agent |
| FRED | Needs a free account key |
| Google BigQuery public crypto data | Needs a Google account |
| Hyperliquid info API | Collector only |
| Tardis.dev free samples | Not needed after the Binance files |
| Open Source Asset Pricing | Not needed for the reported studies |

## Constants checked

| Constant | File | Check |
|---|---|---|
| Uniswap v3 and ERC-20 event topic hashes | src/holdingsalpha/crypto/defi/events.py | Recomputed by a keccak test in tests/crypto/defi |
| USDT and USDC Ethereum contract addresses | src/holdingsalpha/crypto/flows/stablecoins.py | Match the issuers' published addresses. Not used in any result |
