# C4: Uniswap v3 USDC/WETH 0.05 percent pool on 2026-12-22

Swap logs from a free public Ethereum RPC for the pool 0x88e6...5640. The reference price is the last
Binance ETHUSDT spot trade before each block. The window is 18:00 to 24:00 UTC.

## Results

- Swaps in the window: 2,146 in 922 blocks. Volume $16.2 million.
- Swaps that trade toward the Binance price from outside the fee band: 42.6% of swaps and 62.7% of volume.
- Gross profit of those swaps at the Binance price: $7,969. This is a proxy for LVR on the part of the flow that looks like arbitrage.
- Fee income on all volume at 0.05 percent: $8,087. Fees paid by the flagged swaps: $5,073.
- Gross arbitrage profit as a share of fees on all volume: 98.5%.

## Limits

- One pool and one six hour window. Not a result about DeFi in general.
- The Binance price is a spot trade and the fee band uses the pool fee only. Gas and the time between
  the exchange trade and the block are ignored so the flag misses some arbitrage and includes some noise.
- Profit is measured against the Binance price at the block time and is before gas. Swap amounts include the
  fee the swapper pays so the profit is already net of the pool fee.
- Public nodes serve logs only for roughly the last day or two so the window cannot be moved far back.
