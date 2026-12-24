"""Hard risk limits enforced in code. Agents may argue but the final weights always pass through here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FloatArray = np.ndarray


@dataclass(frozen=True)
class Limits:
    max_weight: float = 0.25
    max_gross: float = 1.5
    target_vol: float = 0.20
    bars_per_year: float = 3 * 365
    dd_halve: float = 0.10
    dd_flat: float = 0.20


def drawdown(equity_curve: list[float]) -> float:
    if not equity_curve:
        return 0.0
    peak = max(equity_curve)
    return 1.0 - equity_curve[-1] / peak


def enforce(weights: FloatArray, vol: FloatArray, dd: float, limits: Limits) -> tuple[FloatArray, list[str]]:
    """Clip names then scale to the volatility target then cut risk after drawdowns. Returns weights and reasons."""
    notes: list[str] = []
    w = np.nan_to_num(weights.copy())
    w = np.clip(w, -limits.max_weight, limits.max_weight)
    if not np.allclose(w, weights):
        notes.append("name cap applied")
    port_vol = float(np.sqrt(np.sum((w * vol) ** 2)) * np.sqrt(limits.bars_per_year))
    if port_vol > limits.target_vol > 0:
        w *= limits.target_vol / port_vol
        notes.append(f"scaled to vol target from {port_vol:.2f}")
    gross = float(np.abs(w).sum())
    if gross > limits.max_gross:
        w *= limits.max_gross / gross
        notes.append("gross cap applied")
    if dd >= limits.dd_flat:
        w *= 0.0
        notes.append("flat after drawdown breaker")
    elif dd >= limits.dd_halve:
        w *= 0.5
        notes.append("half risk after drawdown")
    return w, notes
