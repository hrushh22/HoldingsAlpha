"""Pretraining and fine-tuning loops for the cross-sectional network."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch import nn

from holdingsalpha.dl.model import CrossSectionNet

Period = tuple[np.ndarray, np.ndarray | None, np.ndarray]  # price features, holdings features, rank target


def rank_target(y: np.ndarray) -> np.ndarray:
    """Within period rank of y in [-0.5, 0.5]."""
    order = y.argsort().argsort().astype(np.float64)
    return (order + 0.5) / len(y) - 0.5


def zscore(x: np.ndarray) -> np.ndarray:
    """Winsorise at the 1 and 99 percent points then standardise each column."""
    lo, hi = np.nanpercentile(x, [1, 99], axis=0)
    w = np.clip(x, lo, hi)
    sd = w.std(axis=0)
    sd[sd == 0] = 1.0
    return np.nan_to_num((w - w.mean(axis=0)) / sd).astype(np.float32)


def make_periods(
    df: pl.DataFrame, price_cols: list[str], hold_cols: list[str], target: str, time_col: str
) -> dict[object, Period]:
    out: dict[object, Period] = {}
    for key, g in df.group_by(time_col, maintain_order=True):
        y = g[target].to_numpy().astype(np.float64)
        keep = np.isfinite(y)
        if keep.sum() < 50:
            continue
        price = zscore(g[price_cols].to_numpy().astype(np.float64)[keep])
        hold = zscore(g[hold_cols].to_numpy().astype(np.float64)[keep]) if hold_cols else None
        out[key[0]] = (price, hold, rank_target(y[keep]).astype(np.float32))
    return out


def _batch(
    periods: list[Period], n_stocks: int, rng: np.random.Generator, device: str
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    ps, hs, ys = [], [], []
    for price, hold, y in periods:
        idx = rng.choice(len(y), min(n_stocks, len(y)), replace=False)
        n = min(n_stocks, len(y))
        ps.append(price[idx][:n])
        ys.append(y[idx][:n])
        if hold is not None:
            hs.append(hold[idx][:n])
    n_min = min(len(y) for y in ys)
    price_t = torch.tensor(np.stack([p[:n_min] for p in ps]), device=device)
    hold_t = torch.tensor(np.stack([h[:n_min] for h in hs]), device=device) if hs else None
    y_t = torch.tensor(np.stack([y[:n_min] for y in ys]), device=device)
    return price_t, hold_t, y_t


def train(
    model: CrossSectionNet,
    periods: list[Period],
    steps: int,
    lr: float,
    batch_periods: int = 8,
    n_stocks: int = 1024,
    seed: int = 0,
    device: str = "cpu",
) -> list[float]:
    """Minimise squared error to the rank target. Returns the loss every 25 steps."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 2), pct_start=0.1)
    history: list[float] = []
    for step in range(steps):
        pick = rng.choice(len(periods), min(batch_periods, len(periods)), replace=len(periods) < batch_periods)
        price, hold, y = _batch([periods[i] for i in pick], n_stocks, rng, device)
        loss = nn.functional.mse_loss(model(price, hold), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            history.append(float(loss.item()))
    return history


def predict(
    model: CrossSectionNet, period: Period, n_stocks: int = 1024, repeats: int = 2, seed: int = 0, device: str = "cpu"
) -> np.ndarray:
    """Score every stock by chunks of shuffled stocks and average over repeats."""
    model.to(device).eval()
    price, hold, _ = period
    n = len(price)
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    with torch.no_grad():
        for _ in range(repeats):
            order = rng.permutation(n)
            chunks = np.array_split(order, max(1, int(np.ceil(n / n_stocks))))
            for c in chunks:
                p = torch.tensor(price[c][None], device=device)
                h = torch.tensor(hold[c][None], device=device) if hold is not None else None
                total[c] += model(p, h)[0].cpu().numpy()
    return total / repeats


def rank_ic(pred: np.ndarray, y: np.ndarray) -> float:
    a = pred.argsort().argsort().astype(np.float64)
    b = y.argsort().argsort().astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1])
