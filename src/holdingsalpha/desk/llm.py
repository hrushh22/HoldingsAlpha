"""Language model backends. Ollama runs an open model locally and PolicyLLM is a deterministic stand in for tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply: ...


class OllamaLLM:
    """Chat with a local model through the Ollama HTTP API. Needs no key and no network beyond localhost."""

    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://127.0.0.1:11434", timeout: float = 300.0) -> None:
        self.name = f"ollama:{model}"
        self.model, self.host, self.timeout = model, host, timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        body = {
            "model": self.model,
            "messages": [{k: v for k, v in m.items() if k != "name"} for m in messages],
            "tools": [{"type": "function", "function": t} for t in tools],
            "stream": False,
            "options": {"temperature": 0.0, "seed": 0, "num_ctx": 4096, "num_predict": 400},
        }
        try:
            r = httpx.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
        except httpx.HTTPError:
            # the agent loop treats an empty reply as a failed step and falls back
            return Reply("")
        msg = r.json()["message"]
        calls = [
            ToolCall(c["function"]["name"], _args(c["function"].get("arguments", {})))
            for c in msg.get("tool_calls") or []
        ]
        return Reply(msg.get("content") or "", calls)


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


class PolicyLLM:
    """Deterministic agent policies that still go through the same tool calls and message format."""

    name = "policy"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        role = messages[0]["content"].split("ROLE:")[1].split()[0]
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        results = {m["name"]: json.loads(m["content"]) for m in tool_msgs}
        if role == "research":
            return self._research(messages, results)
        if role == "risk":
            return self._risk(results)
        return self._execution(results)

    @staticmethod
    def _symbols(messages: list[dict[str, Any]]) -> list[str]:
        user = json.loads(messages[1]["content"])
        return list(user["symbols"])

    def _research(self, messages: list[dict[str, Any]], results: dict[str, Any]) -> Reply:
        syms = self._symbols(messages)
        if "get_forecast" not in results:
            return Reply("", [ToolCall("get_forecast", {"symbol": s}) for s in syms])
        if "get_market_snapshot" not in results:
            return Reply("", [ToolCall("get_market_snapshot", {"symbol": s}) for s in syms])
        views = {}
        for m in messages:
            if m["role"] == "tool" and m["name"] == "get_forecast":
                d = json.loads(m["content"])
                views[d["symbol"]] = max(-1.0, min(1.0, d["z"] / 2.0))
        return Reply(json.dumps({"views": views, "rationale": "forecast z score scaled and clipped"}))

    def _risk(self, results: dict[str, Any]) -> Reply:
        if "get_portfolio" not in results:
            return Reply("", [ToolCall("get_portfolio", {})])
        port = results["get_portfolio"]
        scale = 0.5 if port["drawdown"] > 0.05 else 1.0
        return Reply(
            json.dumps(
                {
                    "decision": "scale" if scale < 1 else "approve",
                    "scale": scale,
                    "reason": f"drawdown {port['drawdown']:.3f}",
                }
            )
        )

    def _execution(self, results: dict[str, Any]) -> Reply:
        if "estimate_cost" not in results:
            return Reply("", [ToolCall("estimate_cost", {})])
        c = results["estimate_cost"]
        style = "twap4" if c["immediate_bps"] > 2.0 else "immediate"
        return Reply(json.dumps({"style": style, "reason": f"immediate cost {c['immediate_bps']:.1f} bps"}))
