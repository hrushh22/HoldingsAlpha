import copy
import json
from typing import Any

import numpy as np
import pytest

from holdingsalpha.desk import agents, features, risk, tools
from holdingsalpha.desk import desk as dk
from holdingsalpha.desk.broker import Broker
from holdingsalpha.desk.llm import LLM, PolicyLLM, Reply, ToolCall
from holdingsalpha.desk.tools import DeskState

from .conftest import SYMS, make_panel

ALL = list(tools.TOOLS)


def _outputs(st: DeskState) -> dict[str, str]:
    out = {}
    for name in ALL:
        for s in SYMS:
            out[f"{name}:{s}"] = tools.call(st, name, {"symbol": s}, ALL)
    return out


def test_leak_tools_only_read_bar_t(state: DeskState) -> None:
    base = _outputs(state)
    t = state.t
    other = copy.copy(state)
    other.panel = make_panel()
    other.panel.close[t + 1 :] = 1e9
    other.panel.funding[t + 1 :] = 9.9
    other.panel.qv[t + 1 :] = np.nan
    other.panel.ret[t + 1 :] = 123.0
    other.feat = state.feat.copy()
    other.feat[t + 1 :] = 777.0
    other.pred = state.pred.copy()
    other.pred[t + 1 :] = -555.0
    other.vol = state.vol.copy()
    other.vol[t + 1 :] = 42.0
    assert _outputs(other) == base
    other.feat[t + 1 :] = np.nan
    other.pred[t + 1 :] = np.nan
    assert _outputs(other) == base


def test_unknown_tool_and_bad_symbol(state: DeskState) -> None:
    assert "error" in json.loads(tools.call(state, "nope", {}, ALL))
    assert "error" in json.loads(tools.call(state, "get_forecast", {"symbol": "FOO"}, ALL))
    assert "error" in json.loads(tools.call(state, "get_forecast", {}, ALL))
    assert "error" in json.loads(tools.call(state, "get_forecast", {"symbol": "BTCUSDT"}, ["get_portfolio"]))
    assert "z" in json.loads(tools.call(state, "get_forecast", {"symbol": "BTCUSDT"}, ALL))


def test_tool_schemas(state: DeskState) -> None:
    for t in tools.TOOLS.values():
        assert {"name", "description", "parameters"} == set(t.schema())


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ('{"a": 1}', True),
        ('Sure! ```json\n{"a": 1}\n```', True),
        ("no json here", False),
        ('{"a": }', False),
        ("[1, 2]", False),
        ("", False),
        ('{"a": {"b": 2}} trailing', True),
    ],
)
def test_parse_json(text: str, ok: bool) -> None:
    assert (agents.parse_json(text) is not None) is ok


def _setup(n: int = 160) -> tuple[Any, Any, Any, Any]:
    p = make_panel(n)
    feat = features.build(p)
    vol = features.vol_forecast(p)
    pred = np.random.default_rng(2).normal(0, 0.1, (n, len(SYMS)))
    return p, feat, pred, vol


def test_policy_llm_end_to_end() -> None:
    p, feat, pred, vol = _setup()
    res = dk.run(p, feat, pred, vol, 40, 120, PolicyLLM())
    assert len(res.equity) == 80 and np.isfinite(res.equity).all()
    assert res.fallbacks == 0
    assert {e["agent"] for e in res.trace.entries} == {"research", "risk", "execution", "desk"}
    orders = [e for e in res.trace.entries if e["kind"] == "order"]
    assert len(orders) == 80
    assert all(abs(w) <= 0.25 + 1e-9 for o in orders for w in o["payload"]["target"])


def test_no_llm_baseline_runs() -> None:
    p, feat, pred, vol = _setup()
    res = dk.run(p, feat, pred, vol, 40, 100, None)
    assert len(res.equity) == 60 and res.costs > 0


class Stub:
    name = "stub"

    def __init__(self, views: dict[str, Any], scale: Any, style: str = "immediate") -> None:
        self.views, self.scale, self.style = views, scale, style
        self.seen: list[Any] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        role = messages[0]["content"].split("ROLE:")[1].split()[0]
        if role == "research":
            return Reply(json.dumps({"views": self.views}))
        if role == "risk":
            return Reply(json.dumps({"decision": "scale", "scale": self.scale}))
        return Reply(json.dumps({"style": self.style}))


def _targets(res: dk.Result) -> np.ndarray:
    return np.array([e["payload"]["target"] for e in res.trace.entries if e["kind"] == "order"])


def test_agents_cannot_raise_risk() -> None:
    p, feat, pred, vol = _setup()
    views = {s: 5.0 for s in SYMS}
    wide = risk.Limits(max_weight=10.0, max_gross=10.0, target_vol=100.0)
    big = dk.run(p, feat, pred, vol, 40, 60, Stub(views, 5.0), wide)
    one = dk.run(p, feat, pred, vol, 40, 60, Stub(views, 1.0), wide)
    assert np.allclose(_targets(big), _targets(one))
    clipped = dk.run(p, feat, pred, vol, 40, 60, Stub({s: 1.0 for s in SYMS}, 1.0), wide)
    assert np.allclose(_targets(big), _targets(clipped))
    assert np.abs(_targets(big)).sum(axis=1).max() <= 1.0 + 1e-3
    neg = dk.run(p, feat, pred, vol, 40, 60, Stub({s: 1.0 for s in SYMS}, -3.0), wide)
    assert np.abs(_targets(neg)).sum() == 0


def test_views_clipped_and_bad_entries_ignored() -> None:
    vol = np.full(3, 0.01)
    w = dk.views_to_weights({"A": 9.0, "B": -9.0, "C": "x", "Z": 1.0}, ["A", "B", "C"], vol)
    assert np.allclose(w, [0.5, -0.5, 0.0])
    assert np.allclose(dk.views_to_weights({}, ["A"], vol[:1]), [0.0])
    assert np.allclose(dk.views_to_weights({"A": float("nan")}, ["A"], vol[:1]), [0.0])


def test_garbage_llm_falls_back_flat() -> None:
    class Junk:
        name = "junk"

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
            return Reply("I refuse")

    p, feat, pred, vol = _setup()
    res = dk.run(p, feat, pred, vol, 40, 50, Junk())
    assert res.fallbacks == 30
    assert np.abs(_targets(res)).sum() == 0


def test_step_budget_exhausted() -> None:
    class Loop:
        name = "loop"

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
            return Reply("", [ToolCall("get_portfolio", {})])

    p, feat, pred, vol = _setup()
    st = DeskState(p, feat, pred, vol, Broker(), risk.Limits())
    tr = agents.Trace()
    llm: LLM = Loop()
    assert agents.run_agent(llm, "risk", st, {}, tr, max_steps=3) is None
    assert tr.entries[-1]["payload"] == {"error": "step budget exhausted"}
