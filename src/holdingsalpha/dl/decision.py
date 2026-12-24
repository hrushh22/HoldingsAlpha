"""Decision-focused learning: a differentiable dollar-neutral mean-variance layer.

With a diagonal covariance the constrained problem  min gamma w'S w - mu'w  s.t. sum(w) = 0
has the closed form  w_i = (mu_i - nu) / (2 gamma s_i^2)  with  nu = sum(mu / s^2) / sum(1 / s^2).
Weights are rescaled to unit gross exposure so portfolios of different models are comparable.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def mv_weights(mu: torch.Tensor, var: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Dollar neutral mean-variance weights over the last axis, scaled to unit gross."""
    inv = 1.0 / var
    nu = (mu * inv).sum(-1, keepdim=True) / inv.sum(-1, keepdim=True)
    w = (mu - nu) * inv / (2.0 * gamma)
    return w / w.abs().sum(-1, keepdim=True).clamp_min(1e-12)


def sharpe_loss(returns: torch.Tensor) -> torch.Tensor:
    """Negative Sharpe ratio of a vector of per period portfolio returns."""
    return -returns.mean() / (returns.std() + 1e-6)


class StockMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


PeriodData = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # features, rank target, raw return, variance


def fit(
    periods: list[PeriodData], mode: str, steps: int = 300, lr: float = 3e-3, batch: int = 8, seed: int = 0
) -> StockMLP:
    """mode is 'two_stage' (squared error to the rank target) or 'end_to_end' (negative Sharpe of the book)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = StockMLP(periods[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        pick = rng.choice(len(periods), min(batch, len(periods)), replace=False)
        if mode == "two_stage":
            loss = torch.stack(
                [nn.functional.mse_loss(net(torch.tensor(periods[i][0])), torch.tensor(periods[i][1])) for i in pick]
            ).mean()
        else:
            rets = []
            for i in pick:
                x, _, r, var = periods[i]
                mu = net(torch.tensor(x))
                w = mv_weights(mu, torch.tensor(var))
                rets.append((w * torch.tensor(r)).sum())
            loss = sharpe_loss(torch.stack(rets))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net
