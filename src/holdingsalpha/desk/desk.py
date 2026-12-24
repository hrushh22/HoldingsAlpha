"""Event loop that runs research then risk then execution at every bar."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from holdingsalpha.desk import agents, risk
from holdingsalpha.desk.broker import Broker
from holdingsalpha.desk.data import Panel
from holdingsalpha.desk.llm import LLM
from holdingsalpha.desk.tools import DeskState

FloatArray = np.ndarray


def views_to_weights(views: dict[str, Any], symbols: list[str], vol: FloatArray, gross: float = 1.0) -> FloatArray:
    """Inverse volatility weights from agent views. Unknown or non numeric entries are ignored."""
    v = np.zeros(len(symbols))
    for i, s in enumerate(symbols):
        x = views.get(s, 0.0)
        if isinstance(x, int | float) and np.isfinite(x):
            v[i] = float(np.clip(x, -1.0, 1.0))
    raw = v / np.maximum(vol, 1e-4)
    tot = np.abs(raw).sum()
    return np.asarray(raw / tot * gross if tot > 0 else raw, dtype=np.float64)


@dataclass
class Result:
    equity: FloatArray
    ts: FloatArray
    turnover: FloatArray
    costs: float
    trace: agents.Trace
    fallbacks: int


def run(
    panel: Panel,
    feat: FloatArray,
    pred: FloatArray,
    vol: FloatArray,
    start: int,
    end: int,
    llm: LLM | None,
    limits: risk.Limits | None = None,
    use_risk: bool = True,
    every: int = 1,
) -> Result:
    """Run bars start to end. With llm None the desk skips agents and trades the forecast directly."""
    lim = limits or risk.Limits()
    broker = Broker()
    state = DeskState(panel, feat, pred, vol, broker, lim)
    trace = agents.Trace()
    eq, ts, turn = [], [], []
    fallbacks = 0
    n_sym = len(panel.symbols)
    prev = np.zeros(n_sym)
    for t in range(start, end):
        state.t = t
        state.equity_curve.append(broker.equity)
        if (t - start) % every == 0:
            views: dict[str, Any] = {}
            if llm is None:
                z = (pred[t] - pred[t].mean()) / (pred[t].std() + 1e-9)
                views = {s: float(np.clip(z[i] / 2, -1, 1)) for i, s in enumerate(panel.symbols)}
                proposal = views_to_weights(views, panel.symbols, vol[t])
                target = risk.enforce(proposal, vol[t], state.drawdown(), lim)[0] if use_risk else proposal
                slices = 1
            else:
                task = {"symbols": panel.symbols, "bar": int(panel.ts[t])}
                r = agents.run_agent(llm, "research", state, task, trace)
                if r is None or "views" not in r or not isinstance(r["views"], dict):
                    fallbacks += 1
                    r = {"views": {}}
                proposal = views_to_weights(r["views"], panel.symbols, vol[t])
                state.proposal = proposal
                rk = agents.run_agent(llm, "risk", state, {"proposal": [float(x) for x in proposal]}, trace)
                scale = 1.0
                if rk is None:
                    fallbacks += 1
                elif rk.get("decision") == "veto":
                    scale = 0.0
                elif isinstance(rk.get("scale"), int | float):
                    scale = float(np.clip(rk["scale"], 0.0, 1.0))
                target = risk.enforce(proposal * scale, vol[t], state.drawdown(), lim)[0]
                ex = agents.run_agent(llm, "execution", state, {"turnover": float(np.abs(target - prev).sum())}, trace)
                slices = 4 if ex and ex.get("style") == "twap4" else 1
                if ex is None:
                    fallbacks += 1
            cost = broker.rebalance(target, panel.qv[t], slices)
            trace.add(
                t,
                "desk",
                "order",
                {"target": [round(float(x), 4) for x in target], "slices": slices, "cost": round(cost, 2)},
            )
            turn.append(float(np.abs(target - prev).sum()))
            expo_scale = (slices + 1) / (2 * slices)
            held = prev + (target - prev) * expo_scale
            prev = target.copy()
        else:
            held = broker.weights
        w_after = broker.weights.copy()
        broker.weights = held
        # funding settles at the end of the holding window as in live scoring
        fund = panel.funding[t + 2] if t + 2 < len(panel.ts) else np.zeros(n_sym)
        broker.step(panel.ret[t + 1], fund)
        broker.weights = w_after
        eq.append(broker.equity)
        ts.append(float(panel.ts[t + 1]))
    return Result(np.array(eq), np.array(ts), np.array(turn), broker.cost_paid, trace, fallbacks)
