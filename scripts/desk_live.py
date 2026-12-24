"""Live paper forward test of the agentic desk on public data.

python scripts/desk_live.py decide
python scripts/desk_live.py score
"""

from __future__ import annotations

import argparse
from pathlib import Path

from holdingsalpha.crypto.collectors.http import now_ms
from holdingsalpha.desk import live
from holdingsalpha.desk.llm import LLM, OllamaLLM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["decide", "score"])
    ap.add_argument("--root", type=Path, default=Path("forward/desk"))
    ap.add_argument("--llm", default="", help="ollama model name instead of the policy backend")
    a = ap.parse_args()
    now = now_ms()
    panel = live.fetch_panel(live.make_fetch(), now)
    if a.mode == "decide":
        llm: LLM | None = OllamaLLM(a.llm) if a.llm else None
        path = live.decide(a.root, panel, now, llm)
        print(f"wrote {path}" if path else "bar already decided")
    else:
        print(f"scored {live.score(a.root, panel, now)} decisions")


if __name__ == "__main__":
    main()
