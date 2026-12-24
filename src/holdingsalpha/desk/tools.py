"""Tools the agents may call. All of them read state as of the current bar so they cannot see the future."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from holdingsalpha.desk import risk
from holdingsalpha.desk.broker import Broker
from holdingsalpha.desk.data import Panel
from holdingsalpha.desk.features import NAMES

FloatArray = np.ndarray


@dataclass
class DeskState:
    panel: Panel
    feat: FloatArray
    pred: FloatArray
    vol: FloatArray
    broker: Broker
    limits: risk.Limits
    equity_curve: list[float] = field(default_factory=list)
    t: int = 0
    proposal: FloatArray = field(default_factory=lambda: np.zeros(0))

    def sym_index(self, symbol: str) -> int:
        if symbol not in self.panel.symbols:
            raise ValueError(f"unknown symbol {symbol}")
        return self.panel.symbols.index(symbol)

    def drawdown(self) -> float:
        return risk.drawdown(self.equity_curve)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[[DeskState, dict[str, Any]], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _forecast(s: DeskState, a: dict[str, Any]) -> dict[str, Any]:
    j = s.sym_index(str(a.get("symbol")))
    row = s.pred[s.t]
    z = float((row[j] - row.mean()) / (row.std() + 1e-9))
    return {"symbol": s.panel.symbols[j], "forecast_bps": float(row[j] * 100), "z": z}


def _snapshot(s: DeskState, a: dict[str, Any]) -> dict[str, Any]:
    j = s.sym_index(str(a.get("symbol")))
    f = s.feat[s.t, j]
    out: dict[str, Any] = {n: round(float(v), 5) for n, v in zip(NAMES, f, strict=True)}
    out["symbol"] = s.panel.symbols[j]
    out["funding_annual"] = round(float(s.panel.funding[s.t, j] * 3 * 365), 4)
    return out


def _portfolio(s: DeskState, a: dict[str, Any]) -> dict[str, Any]:
    w = s.broker.weights if s.broker.weights.size else np.zeros(len(s.panel.symbols))
    return {
        "equity": round(s.broker.equity, 2),
        "drawdown": round(s.drawdown(), 4),
        "weights": {sym: round(float(x), 4) for sym, x in zip(s.panel.symbols, w, strict=True)},
    }


def _check_risk(s: DeskState, a: dict[str, Any]) -> dict[str, Any]:
    w = s.proposal
    adj, notes = risk.enforce(w, s.vol[s.t], s.drawdown(), s.limits)
    return {
        "proposal_gross": round(float(np.abs(w).sum()), 3),
        "adjusted_gross": round(float(np.abs(adj).sum()), 3),
        "notes": notes,
    }


def _estimate_cost(s: DeskState, a: dict[str, Any]) -> dict[str, Any]:
    cur = s.broker.weights if s.broker.weights.size else np.zeros_like(s.proposal)
    adj, _ = risk.enforce(s.proposal, s.vol[s.t], s.drawdown(), s.limits)
    notional = (adj - cur) * s.broker.equity
    vol = np.nan_to_num(s.panel.qv[s.t], nan=1e12)
    now = s.broker.trade_cost(notional, vol)
    return {
        "turnover": round(float(np.abs(adj - cur).sum()), 4),
        "immediate_bps": round(now / s.broker.equity * 1e4, 3),
    }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "get_forecast",
            "Model forecast for the next eight hour bar for one symbol as basis points and a cross sectional z score.",
            {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
            _forecast,
        ),
        Tool(
            "get_market_snapshot",
            "Latest returns volatility funding and liquidity features for one symbol.",
            {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
            _snapshot,
        ),
        Tool("get_portfolio", "Current equity drawdown and weights.", {"type": "object", "properties": {}}, _portfolio),
        Tool(
            "check_risk",
            "Run the proposed weights through the hard risk limits and report what changes.",
            {"type": "object", "properties": {}},
            _check_risk,
        ),
        Tool(
            "estimate_cost",
            "Estimated cost in basis points of equity of trading to the risk adjusted proposal right now.",
            {"type": "object", "properties": {}},
            _estimate_cost,
        ),
    ]
}


def call(state: DeskState, name: str, args: dict[str, Any], allowed: list[str]) -> str:
    """Run a tool and return JSON. Errors come back as text so the agent can recover."""
    if name not in allowed or name not in TOOLS:
        return json.dumps({"error": f"tool {name} not available"})
    try:
        return json.dumps(TOOLS[name].fn(state, args))
    except (ValueError, KeyError, TypeError) as exc:
        return json.dumps({"error": str(exc)})
