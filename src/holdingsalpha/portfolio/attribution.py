"""Return attribution into factor, specific and cost components."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Attribution:
    factor_by_name: Array  # T by K contribution of each factor
    factor: Array
    specific: Array
    costs: Array
    net: Array


def attribute_returns(
    weights: Array,
    returns: Array,
    exposures: Array,
    factor_returns: Array,
    costs: Array,
) -> Attribution:
    """Split portfolio return into factor, specific and cost parts.

    Weights and returns are T by N and exposures are N by K. Factor contribution is
    (B'w) times the factor return and specific contribution is the rest of the gross return.
    """
    gross = np.sum(weights * returns, axis=1)
    port_expo = weights @ exposures
    by_factor = port_expo * factor_returns
    factor = by_factor.sum(axis=1)
    specific = gross - factor
    return Attribution(by_factor, factor, specific, costs, gross - costs)
