"""Deep hedging in the spirit of Buehler et al. (2019) with a CVaR objective.

One MLP is shared over hedge dates. It sees only observable inputs: log moneyness, time to expiry,
the current holding, an EWMA realised vol and the Black-Scholes delta at a fixed vol (itself a
function of the first two). It outputs a correction to that delta, so with a zero last layer it starts
as the delta hedge. The loss is the Rockafellar-Uryasev form of CVaR with a learned threshold w.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

Array = NDArray[np.float64]


def ewma_realised_var(S: Array, dt: float, start_var: float, halflife_steps: float = 5.0) -> Array:
    """Annualised EWMA variance of past log returns known at each hedge date. Shape (n_paths, n_steps)."""
    lam = 0.5 ** (1.0 / halflife_steps)
    r2 = np.diff(np.log(S), axis=1) ** 2 / dt
    n = S.shape[1] - 1
    out = np.empty((S.shape[0], n))
    out[:, 0] = start_var
    for t in range(1, n):
        out[:, t] = lam * out[:, t - 1] + (1.0 - lam) * r2[:, t - 1]
    return out


class Policy(nn.Module):
    def __init__(self, n_in: int = 5, width: int = 64, depth: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass(frozen=True)
class Market:
    """Contract and pricing constants shared by the rollout."""

    K: float
    sigma: float
    dt: float
    premium: float
    cost: float


def _bs_delta(S: torch.Tensor, K: float, sigma: float, tau: float) -> torch.Tensor:
    v = sigma * math.sqrt(tau)
    return torch.special.ndtr((torch.log(S / K) + 0.5 * v * v) / v)


def rollout(policy: Policy, S: torch.Tensor, rv: torch.Tensor, m: Market) -> tuple[torch.Tensor, torch.Tensor]:
    """Return terminal PnL and positions of a short call hedged by the policy."""
    n = S.shape[1] - 1
    T = n * m.dt
    pos = torch.zeros(S.shape[0], device=S.device, dtype=S.dtype)
    pnl = torch.full_like(pos, m.premium)
    held = []
    for t in range(n):
        tau = (n - t) * m.dt
        s = S[:, t]
        d = _bs_delta(s, m.K, m.sigma, tau)
        x = torch.stack(
            [
                torch.log(s / m.K) / (m.sigma * math.sqrt(T)),
                torch.full_like(s, tau / T),
                pos,
                torch.sqrt(rv[:, t]) / m.sigma - 1.0,
                d,
            ],
            dim=1,
        )
        new = d + policy(x)
        pnl = pnl - m.cost * torch.abs(new - pos) * s + new * (S[:, t + 1] - s)
        pos = new
        held.append(new)
    sT = S[:, n]
    pnl = pnl - m.cost * torch.abs(pos) * sT - torch.clamp(sT - m.K, min=0.0)
    return pnl, torch.stack(held, dim=1)


def cvar_loss(pnl: torch.Tensor, w: torch.Tensor, alpha: float) -> torch.Tensor:
    return w + torch.mean(torch.clamp(-pnl - w, min=0.0)) / (1.0 - alpha)


def empirical_es(pnl: torch.Tensor, alpha: float) -> float:
    loss = -pnl
    k = max(int(math.ceil((1.0 - alpha) * loss.numel() - 1e-9)), 1)
    return float(torch.topk(loss, k).values.mean())


@dataclass
class TrainConfig:
    alpha: float = 0.95
    epochs: int = 40
    batch: int = 8192
    lr: float = 1e-3
    width: int = 64
    depth: int = 3
    seed: int = 0
    device: str = "cpu"


@dataclass
class TrainResult:
    policy: Policy
    w: float
    best_epoch: int
    history: list[tuple[float, float]] = field(default_factory=list)


def train(S_tr: Array, rv_tr: Array, S_va: Array, rv_va: Array, m: Market, cfg: TrainConfig) -> TrainResult:
    """Minimise the CVaR objective with Adam. Keep the epoch with the lowest validation expected shortfall."""
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    f32 = torch.float32
    s_tr, r_tr = torch.tensor(S_tr, dtype=f32, device=dev), torch.tensor(rv_tr, dtype=f32, device=dev)
    s_va, r_va = torch.tensor(S_va, dtype=f32, device=dev), torch.tensor(rv_va, dtype=f32, device=dev)
    policy = Policy(width=cfg.width, depth=cfg.depth).to(dev)
    w = torch.zeros((), device=dev, requires_grad=True)
    with torch.no_grad():
        pnl0, _ = rollout(policy, s_tr[:50000], r_tr[:50000], m)
        w.fill_(float(torch.quantile(-pnl0, cfg.alpha)))
    opt = torch.optim.Adam([{"params": policy.parameters()}, {"params": [w], "lr": cfg.lr * 10}], lr=cfg.lr)
    steps = cfg.epochs * math.ceil(s_tr.shape[0] / cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.lr, cfg.lr * 10], total_steps=steps)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    best = (math.inf, -1, copy.deepcopy(policy.state_dict()), float(w.detach()))
    hist: list[tuple[float, float]] = []
    for ep in range(cfg.epochs):
        perm = torch.randperm(s_tr.shape[0], generator=gen).to(dev)
        tot = 0.0
        for i in range(0, s_tr.shape[0], cfg.batch):
            idx = perm[i : i + cfg.batch]
            pnl, _ = rollout(policy, s_tr[idx], r_tr[idx], m)
            loss = cvar_loss(pnl, w, cfg.alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * idx.numel()
        with torch.no_grad():
            pv, _ = rollout(policy, s_va, r_va, m)
            es = empirical_es(pv, cfg.alpha)
        hist.append((tot / s_tr.shape[0], es))
        if es < best[0]:
            best = (es, ep, copy.deepcopy(policy.state_dict()), float(w.detach()))
    policy.load_state_dict(best[2])
    return TrainResult(policy.cpu(), best[3], best[1], hist)


def positions(policy: Policy, S: Array, rv: Array, m: Market) -> Array:
    """Hedge positions on new paths, on the CPU in float64 for evaluation."""
    p = copy.deepcopy(policy).double().cpu()
    with torch.no_grad():
        _, pos = rollout(p, torch.tensor(S, dtype=torch.float64), torch.tensor(rv, dtype=torch.float64), m)
    return np.asarray(pos.numpy(), dtype=np.float64)
