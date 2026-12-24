"""Train the M1 sequence models per symbol on 5 second anchors and store validation and test probabilities.

python scripts/m1_deep.py deeplob|transformer [--epochs 8] [--device mps] [--data DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from holdingsalpha.crypto.micro import orderflow as of
from holdingsalpha.crypto.micro.deep_lob import DeepLOBNet, EventTransformer, multi_horizon_loss

SYMBOLS = ("BTCUSDT", "ETHUSDT")
H = of.HORIZONS_S


def load(root: Path, sym: str, ds: list[str]) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    xs, ys, keys = [], [], []
    for d in ds:
        z = np.load(root / "seq" / sym / f"{d}.npz")
        f = pl.read_parquet(root / "features" / sym / f"{d}.parquet", columns=["ts"] + [f"y_{h}" for h in H])
        lab = pl.DataFrame({"ts": z["ts"]}).join(f, on="ts", how="left")
        xs.append(z["x"])
        ys.append(lab.select([f"y_{h}" for h in H]).to_numpy().astype(np.int64))
        keys.append(lab.select("ts").with_columns(pl.lit(d).alias("day")))
    return np.concatenate(xs), np.concatenate(ys), pl.concat(keys)


def batches(n: int, size: int, shuffle: bool, rng: np.random.Generator) -> list[np.ndarray]:
    idx = rng.permutation(n) if shuffle else np.arange(n)
    return [idx[i : i + size] for i in range(0, n, size)]


def predict(net: torch.nn.Module, x: np.ndarray, mu: torch.Tensor, sd: torch.Tensor, dev: str) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        for b in batches(len(x), 4096, False, np.random.default_rng(0)):
            xb = (torch.from_numpy(x[b].astype(np.float32)).to(dev) - mu) / sd
            out.append(torch.softmax(net(xb), -1).float().cpu().numpy())
    return np.concatenate(out)


def run(kind: str, sym: str, root: Path, out: Path, epochs: int, dev: str) -> None:
    ds = sorted(p.stem for p in (root / "seq" / sym).glob("*.npz"))
    tr, va, te = of.split_days(ds)
    xtr, ytr, _ = load(root, sym, tr)
    xva, yva, kva = load(root, sym, va)
    xte, _, kte = load(root, sym, te)
    sub = xtr[:: max(1, len(xtr) // 50_000)].astype(np.float32)
    mu = torch.tensor(sub.mean((0, 1)), device=dev)
    sd = torch.tensor(sub.std((0, 1)) + 1e-6, device=dev)
    torch.manual_seed(0)
    net = (DeepLOBNet(xtr.shape[2], len(H)) if kind == "deeplob" else EventTransformer(xtr.shape[2], len(H))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        for b in batches(len(xtr), 512, True, rng):
            xb = (torch.from_numpy(xtr[b].astype(np.float32)).to(dev) - mu) / sd
            loss = multi_horizon_loss(net(xb), torch.from_numpy(ytr[b]).to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        p = predict(net, xva, mu, sd, dev)
        vl = float(-np.log(np.take_along_axis(p, (yva + 1)[..., None], -1) + 1e-12).mean())
        print(kind, sym, "epoch", ep, f"val {vl:.4f}", f"{time.time() - t0:.0f}s", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    out.mkdir(parents=True, exist_ok=True)
    for split, x, k in (("val", xva, kva), ("test", xte, kte)):
        p = predict(net, x, mu, sd, dev)
        cols = {}
        for j, h in enumerate(H):
            cols[f"pd_{h}"], cols[f"pz_{h}"], cols[f"pu_{h}"] = p[:, j, 0], p[:, j, 1], p[:, j, 2]
        k.with_columns(**{c: pl.Series(v) for c, v in cols.items()}).write_parquet(
            out / f"{kind}_{sym}_{split}.parquet"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["deeplob", "transformer"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "crypto" / "m1")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--symbols", nargs="*", default=list(SYMBOLS))
    a = ap.parse_args()
    for sym in a.symbols:
        run(a.kind, sym, a.data, a.out or a.data / "preds", a.epochs, a.device)


if __name__ == "__main__":
    main()
