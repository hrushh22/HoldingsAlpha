"""Walk forward return forecaster. A GRU when torch is installed and ridge regression otherwise."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import Ridge

FloatArray = npt.NDArray[Any]
WINDOW = 24


def windows(feat: FloatArray, t_idx: np.ndarray) -> FloatArray:
    """Stack the previous WINDOW bars ending at each t for every symbol. Output is samples by WINDOW by features."""
    n_sym = feat.shape[1]
    out = np.stack([feat[t - WINDOW + 1 : t + 1, s, :] for t in t_idx for s in range(n_sym)])
    return out.astype(np.float32)


def targets(ret: FloatArray, t_idx: np.ndarray) -> FloatArray:
    """Next bar return cross sectionally demeaned. Row per time and symbol in the same order as windows."""
    nxt = np.nan_to_num(ret[t_idx + 1])
    return np.asarray((nxt - nxt.mean(axis=1, keepdims=True)).reshape(-1), dtype=np.float32)


def fit_ridge(x: FloatArray, y: FloatArray) -> Ridge:
    flat = x[:, -3:, :].reshape(len(x), -1)
    return Ridge(alpha=50.0).fit(flat, y * 100)


def predict_ridge(m: Ridge, x: FloatArray) -> FloatArray:
    return np.asarray(m.predict(x[:, -3:, :].reshape(len(x), -1)))


def fit_gru(x: FloatArray, y: FloatArray, epochs: int = 3, seed: int = 0) -> object:
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class Net(nn.Module):  # type: ignore[misc]
        def __init__(self, d: int) -> None:
            super().__init__()
            self.gru = nn.GRU(d, 32, batch_first=True)
            self.head = nn.Linear(32, 1)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h, _ = self.gru(z)
            return self.head(h[:, -1]).squeeze(-1)

    net = Net(x.shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y * 100)
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 2048):
            b = perm[i : i + 2048]
            opt.zero_grad()
            loss = nn.functional.huber_loss(net(xt[b]), yt[b])
            loss.backward()
            opt.step()
    return net


def predict_gru(net: object, x: FloatArray) -> FloatArray:
    import torch

    with torch.no_grad():
        return np.asarray(net(torch.from_numpy(x)).numpy())  # type: ignore[operator]


def walk_forward(
    feat: FloatArray, ret: FloatArray, test_starts: list[int], model: str = "gru", embargo: int = 1, seed: int = 0
) -> FloatArray:
    """Predictions for every bar from the first test start on. The model is refit at each start on earlier bars.

    test_starts is a sorted list of bar indices. Bars between starts are predicted by the model fit at the latest start.
    """
    n, m = feat.shape[0], feat.shape[1]
    pred = np.zeros((n, m))
    edges = [*test_starts, n - 1]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        train_t = np.arange(WINDOW, a - embargo)
        x, y = windows(feat, train_t), targets(ret, train_t)
        test_t = np.arange(a, b)
        xt = windows(feat, test_t)
        if model == "gru":
            net = fit_gru(x, y, seed=seed)
            p = predict_gru(net, xt)
        else:
            p = predict_ridge(fit_ridge(x, y), xt)
        pred[a:b] = p.reshape(len(test_t), m)
    return pred
