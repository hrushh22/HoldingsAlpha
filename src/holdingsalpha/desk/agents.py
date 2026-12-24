"""Agent loop and the three desk roles."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from holdingsalpha.desk import tools as tl
from holdingsalpha.desk.llm import LLM

ROLES: dict[str, dict[str, Any]] = {
    "research": {
        "tools": ["get_forecast", "get_market_snapshot"],
        "prompt": (
            "ROLE:research You are the research analyst of a crypto perpetual futures desk. Use the tools to read the "
            "forecast and market snapshot for every symbol in the task. Reply with only JSON of the form "
            '{"views": {"SYMBOL": number between -1 and 1}, "rationale": "short text"}. '
            "Positive means long. Use only tool results."
        ),
    },
    "risk": {
        "tools": ["get_portfolio", "check_risk"],
        "prompt": (
            "ROLE:risk You are the risk manager. Read the portfolio and run check_risk on the proposal. You may only "
            "reduce risk. Reply with only JSON of the form "
            '{"decision": "approve" or "scale" or "veto", "scale": number between 0 and 1, "reason": "short text"}.'
        ),
    },
    "execution": {
        "tools": ["estimate_cost"],
        "prompt": (
            "ROLE:execution You are the execution trader. Read the cost estimate then choose to trade "
            "immediately or work the order over four slices which halves market impact but reaches the target "
            "later in the bar. Reply with only JSON of the form "
            '{"style": "immediate" or "twap4", "reason": "short text"}.'
        ),
    },
}


@dataclass
class Trace:
    entries: list[dict[str, Any]] = field(default_factory=list)

    def add(self, t: int, agent: str, kind: str, payload: Any) -> None:
        self.entries.append({"t": t, "agent": agent, "kind": kind, "payload": payload})


def parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def run_agent(
    llm: LLM, role: str, state: tl.DeskState, task: dict[str, Any], trace: Trace, max_steps: int = 5
) -> dict[str, Any] | None:
    """Loop until the agent answers with JSON or the step budget runs out."""
    spec = ROLES[role]
    allowed = spec["tools"]
    schemas = [tl.TOOLS[n].schema() for n in allowed]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": spec["prompt"]},
        {"role": "user", "content": json.dumps(task)},
    ]
    for _ in range(max_steps):
        reply = llm.chat(messages, schemas)
        if reply.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content,
                    "tool_calls": [{"function": {"name": c.name, "arguments": c.args}} for c in reply.tool_calls],
                }
            )
            for c in reply.tool_calls:
                out = tl.call(state, c.name, c.args, allowed)
                trace.add(state.t, role, "tool", {"name": c.name, "args": c.args, "result": json.loads(out)})
                messages.append({"role": "tool", "name": c.name, "content": out})
            continue
        parsed = parse_json(reply.content)
        trace.add(state.t, role, "answer", parsed if parsed is not None else {"unparsed": reply.content[:200]})
        return parsed
    trace.add(state.t, role, "answer", {"error": "step budget exhausted"})
    return None
