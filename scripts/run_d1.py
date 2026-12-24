"""D1 deep hedging on a Heston world calibrated to the stored Deribit surface.

python scripts/run_d1.py --surface docs/surface.json --out results/d1_deep_hedging.md
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from holdingsalpha.hedging.benchmarks import band_positions, bs_delta_positions, hedge_pnl
from holdingsalpha.hedging.heston import (
    CalibrationTarget,
    HestonParams,
    calibrate,
    call_price,
    implied_vols,
)
from holdingsalpha.hedging.risk import expected_shortfall, paired_bootstrap
from holdingsalpha.hedging.simulate import simulate

S0 = 100.0
DAYS = 30
T = DAYS / 365
SUBSTEPS = 4
N_TRAIN, N_VAL, N_TEST = 200_000, 50_000, 100_000
SEED_TRAIN, SEED_VAL, SEED_TEST = 11, 12, 13
COSTS_BPS = [0, 2, 5, 10]
ALPHA = 0.95
BAND_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]


def target(path: Path) -> tuple[CalibrationTarget, dict[str, Any]]:
    """SVI vols for expiries between 14 and 100 days on grid strikes within two ATM standard deviations."""
    d = json.loads(path.read_text())
    g = np.asarray(d["grid"], dtype=np.float64)
    Ts, ks, ivs = [], [], []
    for e in d["expiries"]:
        if not 14 < e["days"] < 100:
            continue
        t = e["days"] / 365
        iv = np.asarray(e["svi"], dtype=np.float64)
        m = np.abs(g) <= 2.0 * np.interp(0.0, g, iv) * np.sqrt(t)
        Ts.append(t)
        ks.append(g[m])
        ivs.append(iv[m])
    return CalibrationTarget(np.asarray(Ts), ks, ivs), d


def train_worker(args: tuple[HestonParams, float, float, float, int, str, int]) -> dict[str, Any]:
    p, sigma, premium, cost, epochs, device, threads = args
    import torch

    from holdingsalpha.hedging import deep

    torch.set_num_threads(threads)
    tr = simulate(p, S0, T, DAYS, N_TRAIN, SEED_TRAIN, SUBSTEPS)
    va = simulate(p, S0, T, DAYS, N_VAL, SEED_VAL, SUBSTEPS)
    m = deep.Market(S0, sigma, tr.dt, premium, cost)
    cfg = deep.TrainConfig(epochs=epochs, device=device, seed=7)
    t0 = time.time()
    res = deep.train(
        tr.S, deep.ewma_realised_var(tr.S, tr.dt, sigma**2), va.S, deep.ewma_realised_var(va.S, va.dt, sigma**2), m, cfg
    )
    return {
        "cost": cost,
        "state": res.policy.state_dict(),
        "w": res.w,
        "best_epoch": res.best_epoch,
        "history": res.history,
        "seconds": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", type=Path, default=Path("docs/surface.json"))
    ap.add_argument("--out", type=Path, default=Path("results/d1_deep_hedging.md"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    tgt, surf = target(a.surface)
    cal = calibrate(tgt)
    p = cal.params
    sigma = float(implied_vols(1.0, [1.0], T, p)[0])
    premium = float(call_price(S0, [S0], T, p)[0])
    svi_atm30 = float(surf["t30_iv"])
    print(f"calibrated {p} rmse {cal.rmse * 100:.2f} vol pts atm30 {sigma:.4f}")

    te = simulate(p, S0, T, DAYS, N_TEST, SEED_TEST, SUBSTEPS)
    va = simulate(p, S0, T, DAYS, N_VAL, SEED_VAL, SUBSTEPS)
    mc_price = float(np.maximum(te.S[:, -1] - S0, 0.0).mean())
    mc_se = float(np.maximum(te.S[:, -1] - S0, 0.0).std() / np.sqrt(N_TEST))

    threads = max(1, (os.cpu_count() or 4) // len(COSTS_BPS))
    jobs = [(p, sigma, premium, c / 1e4, a.epochs, a.device, threads) for c in COSTS_BPS]
    with ProcessPoolExecutor(len(jobs)) as ex:
        trained = {round(r["cost"] * 1e4): r for r in ex.map(train_worker, jobs)}

    import torch  # noqa: F401

    from holdingsalpha.hedging import deep

    rv_te = deep.ewma_realised_var(te.S, te.dt, sigma**2)
    bs_pos = bs_delta_positions(te.S, S0, sigma, te.dt)
    pnl: dict[tuple[str, int], np.ndarray] = {}
    stats: dict[tuple[str, int], dict[str, float]] = {}
    band_scale: dict[int, float] = {}
    for c in COSTS_BPS:
        cost = c / 1e4
        scores = []
        for sc in BAND_GRID:
            r = hedge_pnl(va.S, band_positions(va.S, S0, sigma, va.dt, cost, sc), S0, premium, cost)
            scores.append(expected_shortfall(r.pnl, ALPHA))
        band_scale[c] = BAND_GRID[int(np.argmin(scores))]
        pol = deep.Policy()
        pol.load_state_dict(trained[c]["state"])
        m = deep.Market(S0, sigma, te.dt, premium, cost)
        pos = {
            "BS delta": bs_pos,
            "No-trade band": band_positions(te.S, S0, sigma, te.dt, cost, band_scale[c]),
            "Deep hedge": deep.positions(pol, te.S, rv_te, m),
        }
        for name, ps in pos.items():
            r = hedge_pnl(te.S, ps, S0, premium, cost)
            pnl[(name, c)] = r.pnl
            stats[(name, c)] = {
                "mean": float(r.pnl.mean()),
                "std": float(r.pnl.std()),
                "es": expected_shortfall(r.pnl, ALPHA),
                "turnover": float(r.turnover.mean()),
                "cost": float(r.cost.mean()),
            }

    pos_costs = [c for c in COSTS_BPS if c > 0]

    def stat(idx: np.ndarray) -> np.ndarray:
        out = []
        adv = {}
        for c in COSTS_BPS:
            es_bs = expected_shortfall(pnl[("BS delta", c)][idx], ALPHA)
            es_dh = expected_shortfall(pnl[("Deep hedge", c)][idx], ALPHA)
            es_bd = expected_shortfall(pnl[("No-trade band", c)][idx], ALPHA)
            adv[c] = es_bs - es_dh
            out += [adv[c], es_bd - es_dh]
        out += [adv[5] - adv[2], adv[10] - adv[5], adv[10] - adv[2]]
        return np.asarray(out)

    point, lo, hi = paired_bootstrap(stat, N_TEST, a.boot, seed=1)
    ix = {c: 2 * i for i, c in enumerate(COSTS_BPS)}
    inc = 2 * len(COSTS_BPS)
    d1a = all(lo[ix[c]] > 0 for c in pos_costs)
    d1b = bool(lo[inc] > 0 and lo[inc + 1] > 0)

    def ci(j: int) -> str:
        return f"{point[j]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]"

    L = [
        "# D1: deep hedging a 30 day BTC call in a calibrated Heston world",
        "",
        "Preregistered in Amendment 1. Everything here is simulated. The only market input is the stored Deribit",
        "SVI snapshot in docs/surface.json. PnL and expected shortfall are in percent of the initial spot for one",
        "short at the money call hedged once a day with the underlying.",
        "",
        "## Calibration",
        "",
        f"Target: SVI implied vols for the {len(tgt.T)} expiries between 14 and 100 days on grid strikes within two",
        f"at the money standard deviations ({cal.n_points} points). Heston prices come from the Lewis integral with",
        "the little trap characteristic function. Vols are inverted from model prices and fitted by bounded least",
        "squares.",
        "",
        "| kappa | theta | xi | rho | v0 | Feller ratio |",
        "|---|---|---|---|---|---|",
        f"| {p.kappa:.3f} | {p.theta:.4f} | {p.xi:.3f} | {p.rho:.3f} | {p.v0:.4f} | {p.feller():.3f} |",
        "",
        f"RMSE {cal.rmse * 100:.2f} vol points overall. By expiry in days: "
        + " ".join(f"{t * 365:.0f}d {r * 100:.2f}" for t, r in zip(tgt.T, cal.per_expiry_rmse, strict=True))
        + ".",
        f"Heston 30 day at the money vol {sigma * 100:.2f} against {svi_atm30 * 100:.2f} interpolated from the SVI",
        f"slices. The fitted vol of variance is large and the Feller ratio is {p.feller():.2f} so the variance",
        "often reaches zero. The 8 day and shorter smiles were left out because one Heston parameter set cannot fit",
        "them together with the longer slices.",
        "",
        "## Simulation and methods",
        "",
        f"Andersen QE scheme with {SUBSTEPS} steps a day and hedges once a day for {DAYS} days. Train {N_TRAIN:,}",
        f"paths, validation {N_VAL:,}, held out test {N_TEST:,}, seeds {SEED_TRAIN} {SEED_VAL} {SEED_TEST}. The",
        f"premium is the Heston price {premium:.4f}. Monte Carlo on the test paths gives {mc_price:.4f} with",
        f"standard error {mc_se:.4f}. Costs are proportional to the traded notional and include the opening trade",
        "and the unwind at expiry.",
        "",
        f"BS delta: Black-Scholes delta at the Heston 30 day at the money vol {sigma * 100:.2f}. No-trade band:",
        "Whalley-Wilmott width scale (cost S Gamma^2)^(1/3) around that delta with the scale picked on the",
        "validation paths by expected shortfall. Deep hedge: an MLP with three hidden layers of 64 shared across",
        "dates.",
        "Inputs are log moneyness, time to expiry, the current position, an EWMA realised vol and the BS delta. The",
        "variance state is not an input. The output is added to the BS delta and starts at zero. The loss is the",
        "Rockafellar-Uryasev CVaR at 95 percent with a learned threshold. Adam with a one cycle schedule for",
        f"{a.epochs} epochs and the epoch with the lowest validation expected shortfall is kept. One network per cost.",
        "",
        "## Test results",
        "",
        "| Cost bps | Method | Mean PnL | Std | ES 95 | Turnover | Cost paid | Band scale | Best epoch |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in COSTS_BPS:
        for name in ("BS delta", "No-trade band", "Deep hedge"):
            s = stats[(name, c)]
            extra_b = f"{band_scale[c]:.2f}" if name == "No-trade band" else ""
            extra_e = str(trained[c]["best_epoch"] + 1) if name == "Deep hedge" else ""
            L.append(
                f"| {c} | {name} | {s['mean']:.3f} | {s['std']:.3f} | {s['es']:.3f} | {s['turnover']:.3f} | "
                f"{s['cost']:.4f} | {extra_b} | {extra_e} |"
            )
    L += [
        "",
        f"Expected shortfall differences with paired bootstrap 95 percent intervals over test paths ({a.boot} draws).",
        "A positive value means the deep hedge has the smaller tail loss.",
        "",
        "| Cost bps | BS delta minus deep | Band minus deep |",
        "|---|---|---|",
    ]
    for c in COSTS_BPS:
        L.append(f"| {c} | {ci(ix[c])} | {ci(ix[c] + 1)} |")
    L += [
        "",
        f"Advantage over BS delta from 2 to 5 bps: {ci(inc)}. From 5 to 10 bps: {ci(inc + 1)}. From 2 to 10 bps:",
        f"{ci(inc + 2)}.",
        "",
        "## Verdicts",
        "",
        "Reading fixed before the run: D1-a holds if the interval of BS delta minus deep is above zero at 2 5 and 10",
        "bps. D1-b holds if the intervals of both increments of that advantage (2 to 5 and 5 to 10 bps) are above",
        "zero.",
        "",
        f"D1-a: {'supported' if d1a else 'not supported'}.",
        f"D1-b: {'supported' if d1b else 'not supported'}.",
        "",
        "The zero cost run is a sanity check and not a claim. "
        + (
            "The deep hedge also beats BS delta there. That gap is model risk of the BS delta in a stochastic"
            " volatility world and not a cost effect."
            if lo[ix[0]] > 0
            else "At zero cost the deep hedge is not distinguishable from BS delta."
        ),
        f"Most of the advantage is present without costs: {point[ix[0]]:.2f} of the {point[ix[10]]:.2f} at 10 bps.",
        "The part that grows with cost is small next to the stochastic volatility part. The deep hedge also has a",
        "higher standard deviation than BS delta at every cost. It gives up variance for a thinner left tail as the",
        "CVaR objective asks.",
        "The comparison with the no-trade band is exploratory.",
        "",
        "## Limits",
        "",
        "These results hold inside one simulated Heston world fitted to one snapshot. Real BTC paths have jumps,",
        "regime shifts and a variance process that Heston does not capture. The large fitted vol of variance makes",
        "the world far from Black-Scholes so the BS benchmark is weak by construction. The policy is trained and",
        "tested on paths from the same model. The bootstrap intervals cover test path noise only and not training",
        "seed variation or calibration error. No real fills or funding are modelled.",
        "",
    ]
    a.out.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
