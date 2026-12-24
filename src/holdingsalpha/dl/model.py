"""A set transformer that scores every stock in a period using the whole cross-section.

Tokens are stocks. Attention mixes information across stocks of the same period. The
no-attention variant swaps each attention block for a per-stock MLP block so the two
differ only in whether stocks can see each other.
"""

from __future__ import annotations

import torch
from torch import nn


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d_model, d_model)
        )
        self.attn_free = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_free(x)
        return x + self.ff(self.norm(x))


class CrossSectionNet(nn.Module):
    """Input is a batch of periods with N stocks each. Output is one score per stock."""

    def __init__(
        self,
        d_price: int,
        d_hold: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        attention: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_hold = d_hold
        self.price_in = nn.Linear(d_price, d_model)
        self.hold_in = nn.Linear(max(d_hold, 1), d_model)
        nn.init.zeros_(self.hold_in.weight)  # a pretrained model starts unchanged when holdings are added
        nn.init.zeros_(self.hold_in.bias)
        blocks: list[nn.Module] = []
        for _ in range(n_layers):
            if attention:
                blocks.append(
                    nn.TransformerEncoderLayer(
                        d_model, n_heads, 4 * d_model, dropout, activation="gelu", batch_first=True, norm_first=True
                    )
                )
            else:
                blocks.append(MLPBlock(d_model, dropout))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, price: torch.Tensor, hold: torch.Tensor | None = None) -> torch.Tensor:
        x = self.price_in(price)
        if hold is not None and self.d_hold > 0:
            x = x + self.hold_in(hold)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
