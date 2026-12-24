"""Sequence models over the last events of best level book features (study M1).

DeepLOBNet follows the conv, inception and LSTM layout of Zhang, Zohren and Roberts (2019) at a
smaller size. EventTransformer is a small encoder. Both output 3 class logits per horizon.
"""

from __future__ import annotations

import torch
from torch import nn


class _Inception(nn.Module):
    def __init__(self, ch: int, out: int) -> None:
        super().__init__()
        self.a = nn.Sequential(nn.Conv1d(ch, out, 1), nn.LeakyReLU(0.01), nn.Conv1d(out, out, 3, padding=1))
        self.b = nn.Sequential(nn.Conv1d(ch, out, 1), nn.LeakyReLU(0.01), nn.Conv1d(out, out, 5, padding=2))
        self.c = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(ch, out, 1))
        self.act = nn.LeakyReLU(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(torch.cat([self.a(x), self.b(x), self.c(x)], dim=1))


class DeepLOBNet(nn.Module):
    """Input (batch, events, features). Output (batch, horizons, 3)."""

    def __init__(self, n_features: int, n_horizons: int, width: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.n_horizons = n_horizons
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, width, 1), nn.LeakyReLU(0.01), nn.BatchNorm1d(width),
            nn.Conv1d(width, width, 5, padding=2), nn.LeakyReLU(0.01), nn.BatchNorm1d(width),
            nn.Conv1d(width, width, 5, padding=2), nn.LeakyReLU(0.01), nn.BatchNorm1d(width),
        )  # fmt: skip
        self.inception = _Inception(width, width)
        self.lstm = nn.LSTM(3 * width, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_horizons * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.inception(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.head(out[:, -1]).view(-1, self.n_horizons, 3)


class EventTransformer(nn.Module):
    """Small pre norm encoder with learned positions and the last token as summary."""

    def __init__(
        self, n_features: int, n_horizons: int, length: int = 100, d_model: int = 64, layers: int = 2, heads: int = 4
    ) -> None:
        super().__init__()
        self.n_horizons = n_horizons
        self.embed = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, length, d_model))
        block = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_horizons * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.embed(x) + self.pos[:, : x.shape[1]])
        return self.head(self.norm(z[:, -1])).view(-1, self.n_horizons, 3)


def labels(y: torch.Tensor) -> torch.Tensor:
    """Map signs -1, 0, 1 to classes 0, 1, 2."""
    return (y + 1).long()


def multi_horizon_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean cross entropy over horizons; y holds signs with shape (batch, horizons)."""
    return nn.functional.cross_entropy(logits.reshape(-1, 3), labels(y).reshape(-1))
