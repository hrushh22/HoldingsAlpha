import numpy as np
import pytest

from holdingsalpha.desk import features, risk
from holdingsalpha.desk.broker import Broker
from holdingsalpha.desk.data import BAR_MS, Panel
from holdingsalpha.desk.tools import DeskState

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]


def make_panel(n: int = 160, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    p = object.__new__(Panel)
    p.symbols = list(SYMS)
    p.ts = (10_000 + np.arange(n, dtype=np.int64)) * BAR_MS
    p.close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, len(SYMS))), axis=0))
    p.funding = rng.normal(0.0001, 0.00005, (n, len(SYMS)))
    p.qv = rng.uniform(5e7, 2e8, (n, len(SYMS)))
    p.ret = np.vstack([np.full((1, len(SYMS)), np.nan), p.close[1:] / p.close[:-1] - 1])
    return p


@pytest.fixture
def panel() -> Panel:
    return make_panel()


@pytest.fixture
def state(panel: Panel) -> DeskState:
    feat = features.build(panel)
    rng = np.random.default_rng(1)
    pred = rng.normal(0, 0.1, (len(panel), len(SYMS)))
    vol = features.vol_forecast(panel)
    st = DeskState(panel, feat, pred, vol, Broker(), risk.Limits())
    st.t = 80
    st.proposal = np.array([0.3, -0.2, 0.1, 0.0])
    return st
