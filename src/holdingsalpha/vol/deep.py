"""Deep realised variance forecasters for study V1.

Global models pooled over symbols. Each sample is the last 720 hours of
log rv, return, log quote volume and a valid flag, z-scored with train
statistics, plus hour-of-day, day-of-week and symbol embeddings. Two heads
give log variance of the next hour and of the sum of the next 24 hours.

Loss (fixed a priori): exp-link QLIKE on variance, rv * exp(-h) + h, which
is minimised in expectation at h = log E[rv | info] and matches the study
metric. Seeds are averaged in variance space.

This file imports only numpy, pyarrow and torch so it runs standalone.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import torch
from torch import nn

HOUR_MS = 3_600_000
WINDOW = 720
N_FEAT = 4  # log rv, ret, log qv, valid
HORIZONS = (1, 24)
MODELS = ("lstm", "tcn", "patchtst", "s4d")
LOSS_NOTE = "exp-link QLIKE on variance: rv*exp(-h) + h per head, heads summed"


# ---------------------------------------------------------------- data


@dataclass
class Panel:
    symbols: list[str]
    ts: np.ndarray  # (T,) hourly grid, ms
    feats: np.ndarray  # (S, T, 4) raw features, NaN where missing
    rv: np.ndarray  # (S, T) NaN where missing

    @property
    def hod(self) -> np.ndarray:
        return ((self.ts // HOUR_MS) % 24).astype(np.int64)

    @property
    def dow(self) -> np.ndarray:
        # 1970-01-01 was a Thursday; Monday = 0
        return ((self.ts // (24 * HOUR_MS) + 3) % 7).astype(np.int64)


def panel_from_columns(ts: np.ndarray, symbol: np.ndarray, rv: np.ndarray, ret: np.ndarray, qv: np.ndarray) -> Panel:
    syms = sorted({str(s) for s in symbol})
    t0, t1 = int(ts.min()), int(ts.max())
    grid = np.arange(t0, t1 + HOUR_MS, HOUR_MS, dtype=np.int64)
    s_idx = np.searchsorted(np.array(syms), symbol.astype(str))
    t_idx = ((ts - t0) // HOUR_MS).astype(np.int64)
    S, T = len(syms), len(grid)
    rvm = np.full((S, T), np.nan)
    retm = np.full((S, T), np.nan)
    qvm = np.full((S, T), np.nan)
    rvm[s_idx, t_idx] = rv
    retm[s_idx, t_idx] = ret
    qvm[s_idx, t_idx] = qv
    bad = ~np.isfinite(rvm) | (rvm <= 0)
    rvm[bad] = np.nan
    feats = np.stack(
        [np.log(np.maximum(rvm, 1e-12)), retm, np.log1p(np.maximum(qvm, 0.0)), (~bad).astype(float)], axis=-1
    )
    feats[bad, :3] = np.nan
    return Panel(syms, grid, feats, rvm)


def load_panel(path: Path) -> Panel:
    t = pq.read_table(path, columns=["ts", "symbol", "rv", "ret", "qv"])
    col = {n: t.column(n).to_numpy(zero_copy_only=False) for n in t.column_names}
    return panel_from_columns(
        col["ts"].astype(np.int64),
        col["symbol"].astype(str),
        col["rv"].astype(float),
        col["ret"].astype(float),
        col["qv"].astype(float),
    )


def targets(rv: np.ndarray) -> np.ndarray:
    """(S, T, 2): rv of hour t+1 and sum of rv over t+1..t+24, NaN if any hour is missing."""
    S, T = rv.shape
    out = np.full((S, T, 2), np.nan)
    out[:, :-1, 0] = rv[:, 1:]
    filled = np.nan_to_num(rv)
    miss = np.isnan(rv).astype(float)
    c = np.concatenate([np.zeros((S, 1)), np.cumsum(filled, axis=1)], axis=1)
    m = np.concatenate([np.zeros((S, 1)), np.cumsum(miss, axis=1)], axis=1)
    h = 24
    n = T - h
    s = c[:, 1 + h : 1 + h + n] - c[:, 1 : 1 + n]
    k = m[:, 1 + h : 1 + h + n] - m[:, 1 : 1 + n]
    out[:, :n, 1] = np.where(k == 0, s, np.nan)
    return out


def simulate(
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    start: str = "2020-01-01",
    end: str = "2025-06-30",
    seed: int = 0,
) -> Panel:
    """Synthetic hourly panel: log-HAR variance with intraday seasonality and GARCH-like shocks."""
    rng = np.random.default_rng(seed)
    t0 = int(dt.datetime.fromisoformat(start).replace(tzinfo=dt.UTC).timestamp() * 1000)
    t1 = int(dt.datetime.fromisoformat(end).replace(tzinfo=dt.UTC).timestamp() * 1000)
    grid = np.arange(t0, t1, HOUR_MS, dtype=np.int64)
    T = len(grid)
    hod = (grid // HOUR_MS) % 24
    season = 0.4 * np.cos(2 * np.pi * (hod - 15) / 24)
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("ts", "symbol", "rv", "ret", "qv")}
    for j, s in enumerate(symbols):
        mu = -11.0 + 0.3 * j
        lv = np.full(T, mu)
        eps = rng.standard_normal(T)
        for t in range(24 * 30, T):
            d = lv[t - 24 : t].mean()
            w = lv[t - 168 : t].mean()
            mth = lv[t - 720 : t].mean()
            lv[t] = mu + 0.35 * (lv[t - 1] - mu) + 0.3 * (d - mu) + 0.2 * (w - mu) + 0.1 * (mth - mu) + 0.35 * eps[t]
        lv = lv + season
        rv = np.exp(lv) * rng.chisquare(30, T) / 30
        ret = np.sqrt(rv) * rng.standard_normal(T)
        qv = np.exp(18 + 0.5 * (lv - mu) + 0.2 * rng.standard_normal(T))
        keep = np.ones(T, bool)
        keep[: 24 * 60 * j] = False  # staggered listings
        keep[rng.random(T) < 0.002] = False  # random gaps
        cols["ts"].append(grid[keep])
        cols["symbol"].append(np.array([s] * int(keep.sum())))
        cols["rv"].append(rv[keep])
        cols["ret"].append(ret[keep])
        cols["qv"].append(qv[keep])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    return panel_from_columns(c["ts"], c["symbol"], c["rv"], c["ret"], c["qv"])


# ---------------------------------------------------------------- models


class Embed(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.x = nn.Linear(N_FEAT, d)
        self.hod = nn.Embedding(24, d)
        self.dow = nn.Embedding(7, d)

    def forward(self, x: torch.Tensor, hod: torch.Tensor, dow: torch.Tensor) -> torch.Tensor:
        return self.x(x) + self.hod(hod) + self.dow(dow)


class LSTMBody(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.rnn = nn.LSTM(d, 64, num_layers=2, batch_first=True)
        self.out_dim = 64

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        y, _ = self.rnn(z)
        return y[:, -1]


class CausalConv(nn.Module):
    def __init__(self, c: int, k: int, dil: int, p: float) -> None:
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(c, c, k, dilation=dil)
        self.c2 = nn.Conv1d(c, c, k, dilation=dil)
        self.drop = nn.Dropout(p)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(self.act(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.drop(self.act(self.c2(nn.functional.pad(y, (self.pad, 0)))))
        return x + y


class TCNBody(nn.Module):
    """Dilated causal conv, kernel 3, dilations 1..256: receptive field above 720."""

    def __init__(self, d: int = 64, p: float = 0.1) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*[CausalConv(d, 3, 2**i, p) for i in range(9)])
        self.out_dim = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.blocks(z.transpose(1, 2))[:, :, -1]


class PatchTSTBody(nn.Module):
    """Patches of 24 steps, stride 24, 3 encoder layers. Every patch is in the past so full attention is causal."""

    def __init__(self, d: int = 64, d_step: int = 16, patch: int = 24, layers: int = 3, p: float = 0.1) -> None:
        super().__init__()
        self.patch = patch
        self.n = WINDOW // patch
        self.step = nn.Linear(d, d_step)
        self.proj = nn.Linear(patch * d_step, d)
        self.pos = nn.Parameter(torch.randn(1, self.n, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.flat = nn.Linear(self.n * d, d)
        self.out_dim = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, L, _ = z.shape
        u = self.step(z)[:, L - self.n * self.patch :].reshape(B, self.n, -1)
        h = self.norm(self.enc(self.proj(u) + self.pos))
        return self.flat(h.reshape(B, -1))


class S4DKernel(nn.Module):
    """Diagonal state space kernel, ZOH discretisation, S4D-Lin initialisation."""

    def __init__(self, h: int, n: int = 32, dt_min: float = 1e-3, dt_max: float = 1e-1) -> None:
        super().__init__()
        n2 = n // 2
        log_dt = torch.rand(h) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        self.log_a_re = nn.Parameter(torch.log(0.5 * torch.ones(h, n2)))
        self.a_im = nn.Parameter(math.pi * torch.arange(n2).float().repeat(h, 1))
        self.c_re = nn.Parameter(torch.randn(h, n2) * 0.5**0.5)
        self.c_im = nn.Parameter(torch.randn(h, n2) * 0.5**0.5)

    def forward(self, length: int) -> torch.Tensor:
        dt_ = torch.exp(self.log_dt)[:, None]
        a = torch.complex(-torch.exp(self.log_a_re), self.a_im)
        dta = a * dt_
        c = torch.complex(self.c_re, self.c_im) * (torch.exp(dta) - 1.0) / a
        steps = torch.arange(length, device=a.device, dtype=torch.float32)
        k = c[:, :, None] * torch.exp(dta[:, :, None] * steps)
        return 2.0 * k.sum(1).real  # (H, L)


class S4DLayer(nn.Module):
    def __init__(self, h: int, p: float) -> None:
        super().__init__()
        self.kernel = S4DKernel(h)
        self.d = nn.Parameter(torch.randn(h))
        self.norm = nn.LayerNorm(h)
        self.out = nn.Linear(h, 2 * h)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, H)
        L = x.shape[1]
        u = self.norm(x).transpose(1, 2)
        k = self.kernel(L)
        n = 2 * L  # zero padding makes the FFT convolution causal
        y = torch.fft.irfft(torch.fft.rfft(u, n=n) * torch.fft.rfft(k, n=n), n=n)[..., :L]
        y = y + u * self.d[:, None]
        y = self.drop(nn.functional.gelu(y)).transpose(1, 2)
        return x + self.drop(nn.functional.glu(self.out(y), dim=-1))


class S4DBody(nn.Module):
    def __init__(self, d: int = 64, layers: int = 3, p: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([S4DLayer(d, p) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out_dim = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            z = layer(z)
        return self.norm(z[:, -1])


BODIES = {"lstm": LSTMBody, "tcn": TCNBody, "patchtst": PatchTSTBody, "s4d": S4DBody}


class VolNet(nn.Module):
    """Embed, body, then a head on the last state plus a symbol embedding. Outputs log variance per horizon."""

    def __init__(self, kind: str, n_symbols: int, d: int = 64) -> None:
        super().__init__()
        self.embed = Embed(d)
        self.body = BODIES[kind](d)
        self.sym = nn.Embedding(max(n_symbols, 1), 8)
        k = self.body.out_dim + 8
        self.head = nn.Sequential(nn.Linear(k, d), nn.GELU(), nn.Linear(d, len(HORIZONS)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor, hod: torch.Tensor, dow: torch.Tensor, sym: torch.Tensor) -> torch.Tensor:
        z = self.body(self.embed(x, hod, dow))
        return self.head(torch.cat([z, self.sym(sym)], dim=-1))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def qlike_loss(h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Exp-link QLIKE: mean of r*exp(-h) + h - log r - 1 over finite targets; zero at h = log r."""
    ok = torch.isfinite(r) & (r > 0)
    hh = h.clamp(-12.0, 12.0)
    rr = torch.where(ok, r, torch.ones_like(r))
    v = rr * torch.exp(-hh) + hh - torch.log(rr) - 1.0
    return torch.where(ok, v, torch.zeros_like(v)).sum() / ok.sum().clamp(min=1)


# ---------------------------------------------------------------- training


@dataclass
class Config:
    batch: int = 256
    steps_per_epoch: int = 250
    max_epochs: int = 40
    patience: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_max: int = 16384
    warmup_hours: int = 168
    test_start_year: int = 2024
    seeds: tuple[int, ...] = (0, 1, 2)
    models: tuple[str, ...] = MODELS
    extra: dict[str, float] = field(default_factory=dict)


def year_ms(y: int) -> int:
    return int(dt.datetime(y, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FoldData:
    """Device tensors for one refit: features normalised with stats from hours before the cutoff."""

    def __init__(self, panel: Panel, cutoff_ms: int, device: torch.device) -> None:
        self.device = device
        T = len(panel.ts)
        self.cut = int(np.searchsorted(panel.ts, cutoff_ms))
        tr = panel.feats[:, : self.cut, :3].reshape(-1, 3)
        self.mean = np.nanmean(tr, axis=0)
        self.std = np.nanstd(tr, axis=0) + 1e-8
        f = panel.feats.copy()
        f[..., :3] = (f[..., :3] - self.mean) / self.std
        f = np.nan_to_num(f, nan=0.0)
        pad = np.zeros((f.shape[0], WINDOW, N_FEAT))
        self.x = torch.tensor(np.concatenate([pad, f], axis=1), dtype=torch.float32, device=device)
        hp = np.concatenate([np.zeros(WINDOW, np.int64), panel.hod])
        dp = np.concatenate([np.zeros(WINDOW, np.int64), panel.dow])
        self.hod = torch.tensor(hp, device=device)
        self.dow = torch.tensor(dp, device=device)
        y = targets(panel.rv)
        ytr = y[:, : max(self.cut - 24, 1)]
        self.log_scale = np.array([np.nanmean(np.log(np.maximum(ytr[..., k], 1e-300))) for k in range(2)])
        self.y = torch.tensor(y / np.exp(self.log_scale), dtype=torch.float32, device=device)
        self.ar = torch.arange(-WINDOW + 1, 1, device=device)
        self.T = T
        self.valid = ~np.isnan(panel.rv)
        self.y_np = y

    def batch(self, s: np.ndarray, t: np.ndarray) -> tuple[torch.Tensor, ...]:
        st = torch.as_tensor(s, device=self.device)
        tt = torch.as_tensor(t, device=self.device)
        idx = tt[:, None] + WINDOW + self.ar[None, :]
        return self.x[st[:, None], idx], self.hod[idx], self.dow[idx], st, self.y[st, tt]


def train_points(fd: FoldData, panel: Panel, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """(sym, t) pairs: current hour valid, both targets finite and ending before the cutoff. Train then val by time."""
    last = fd.cut - 24  # t + 24 < cut
    ok = fd.valid[:, :last] & np.isfinite(fd.y_np[:, :last]).all(-1)
    # need some history: at least `warmup` valid hours before t
    hist = np.cumsum(fd.valid, axis=1)[:, :last]
    ok &= hist >= warmup
    s, t = np.nonzero(ok)
    t0 = t.min()
    split = int(t0 + 0.9 * (fd.cut - t0))
    tr = t <= split - 24  # purge target overlap
    va = t >= split
    return np.stack([s[tr], t[tr]], 1), np.stack([s[va], t[va]], 1)


def predict(model: VolNet, fd: FoldData, pts: np.ndarray, bs: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pts), bs):
            x, hod, dow, s, _ = fd.batch(pts[i : i + bs, 0], pts[i : i + bs, 1])
            out.append(model(x, hod, dow, s).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def val_loss(model: VolNet, fd: FoldData, pts: np.ndarray) -> float:
    h = torch.tensor(predict(model, fd, pts))
    r = fd.y[torch.as_tensor(pts[:, 0], device=fd.device), torch.as_tensor(pts[:, 1], device=fd.device)].cpu()
    return float(qlike_loss(h[:, 0], r[:, 0]) + qlike_loss(h[:, 1], r[:, 1]))


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_one(
    kind: str, panel: Panel, fd: FoldData, seed: int, cfg: Config, log: bool = True
) -> tuple[VolNet, dict[str, Any]]:
    seed_all(seed)
    rng = np.random.default_rng(seed)
    tr, va = train_points(fd, panel, cfg.warmup_hours)
    if len(va) > cfg.val_max:
        va = va[np.linspace(0, len(va) - 1, cfg.val_max).astype(int)]
    model = VolNet(kind, len(panel.symbols)).to(fd.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.max_epochs * cfg.steps_per_epoch)
    best, best_state, bad, ep = math.inf, None, 0, 0
    t_start = time.time()
    for ep in range(1, cfg.max_epochs + 1):
        model.train()
        for _ in range(cfg.steps_per_epoch):
            b = tr[rng.integers(0, len(tr), cfg.batch)]
            x, hod, dow, s, r = fd.batch(b[:, 0], b[:, 1])
            h = model(x, hod, dow, s)
            loss = qlike_loss(h[:, 0], r[:, 0]) + qlike_loss(h[:, 1], r[:, 1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        v = val_loss(model, fd, va)
        if log:
            print(f"  {kind} seed {seed} epoch {ep} val {v:.4f} {time.time() - t_start:.0f}s", flush=True)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "seed": seed,
        "epochs": ep,
        "best_val_qlike": best,
        "seconds": time.time() - t_start,
        "n_train": len(tr),
        "n_val": len(va),
    }
    return model, info


def test_points(fd: FoldData, end_idx: int) -> np.ndarray:
    s, t = np.nonzero(fd.valid[:, fd.cut : end_idx])
    return np.stack([s, t + fd.cut], 1)


def run(
    panel: Panel,
    out_dir: Path,
    meta_path: Path,
    cfg: Config,
    device: torch.device,
    max_folds: int | None = None,
) -> dict[str, Any]:
    """Walk forward with yearly refits; writes {model}.parquet and meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    last_year = dt.datetime.fromtimestamp(int(panel.ts[-1]) / 1000, dt.UTC).year
    years = list(range(cfg.test_start_year, last_year + 1))[:max_folds]
    meta: dict[str, Any] = {
        "loss": LOSS_NOTE,
        "seed_average": "mean of exp(h) over seeds",
        "device": str(device),
        "torch": torch.__version__,
        "config": asdict(cfg),
        "years": years,
        "models": {},
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        meta["models"] = old.get("models", {})
    for kind in cfg.models:
        rows_ts, rows_sym, rows_h, rows_f = [], [], [], []
        fits = []
        params = n_params(VolNet(kind, len(panel.symbols)))
        print(f"{kind}: {params} parameters", flush=True)
        for y in years:
            fd = FoldData(panel, year_ms(y), device)
            end_idx = int(np.searchsorted(panel.ts, year_ms(y + 1)))
            pts = test_points(fd, end_idx)
            if len(pts) == 0:
                continue
            acc = np.zeros((len(pts), 2))
            for seed in cfg.seeds:
                model, info = fit_one(kind, panel, fd, seed, cfg)
                acc += np.exp(predict(model, fd, pts).astype(np.float64) + fd.log_scale)
                info["year"] = y
                fits.append(info)
                print(f"{kind} {y} seed {seed}: {info['epochs']} epochs {info['seconds']:.0f}s", flush=True)
            acc /= len(cfg.seeds)
            for k, hz in enumerate(HORIZONS):
                rows_ts.append(panel.ts[pts[:, 1]])
                rows_sym.append(np.array(panel.symbols)[pts[:, 0]])
                rows_h.append(np.full(len(pts), hz, np.int64))
                rows_f.append(acc[:, k])
        table = pa.table(
            {
                "ts": pa.array(np.concatenate(rows_ts), pa.int64()),
                "symbol": pa.array(np.concatenate(rows_sym), pa.string()),
                "horizon": pa.array(np.concatenate(rows_h), pa.int64()),
                "forecast": pa.array(np.concatenate(rows_f), pa.float64()),
            }
        )
        pq.write_table(
            table.sort_by([("horizon", "ascending"), ("symbol", "ascending"), ("ts", "ascending")]),
            out_dir / f"{kind}.parquet",
        )
        meta["models"][kind] = {
            "params": params,
            "train_seconds": sum(f["seconds"] for f in fits),
            "fits": fits,
            "rows": table.num_rows,
        }
        meta_path.write_text(json.dumps(meta, indent=1))
    return meta
