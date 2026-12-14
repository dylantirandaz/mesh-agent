"""Measure the document text returned to a scripted responder after local edits.

Use a fresh process per checkout. This counts result bytes, not model tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile


class Responder:
    def __init__(self, calls):
        self.calls = calls
        self.results = []

    async def complete(self, history):
        if history[-1]["role"] == "user":
            return {"tool_calls": self.calls}
        self.results = history[-1]["results"]
        return {"text": "Finished."}


async def measure(agent_type, root, count, spacing):
    def row(i, price):
        return f"Item-{i:06d}\tHandmade ceramic cup\t{price}.00"

    # Start away from either boundary so all context windows are full.
    file = root / "catalog.tsv"
    selected = range(3, 3 + count * spacing, spacing)
    before = [row(i, 20) for i in range(4096)]
    after = [row(i, 30 if i in selected else 20) for i in range(4096)]
    file.write_bytes("\n".join(before).encode())
    calls = [
        {"id": f"e{i}", "name": "edit",
         "arguments": {"path": str(file), "old_text": before[i], "new_text": after[i]}}
        for i in selected
    ]
    responder = Responder(calls)
    agent = agent_type(llm=responder, emit=lambda _: None, session_dir=root / "session",
                       max_subagents=0, allowed_tools={"edit"})
    ok = await agent.run("Update the product catalog.", asyncio.Event(), max_turns=2)
    actual = file.read_bytes()
    correct = actual == "\n".join(after).encode()
    rows = actual.split(b"\n")
    applied = sum(i < len(rows) and rows[i] == after[i].encode() for i in selected)
    reported = sum(not r["is_error"] for r in responder.results)
    in_order = [r["id"] for r in responder.results] == [c["id"] for c in calls]

    # Unique item IDs let us distinguish lines showing an obsolete price
    # from other, correctly unchanged lines displaying the same price.
    snippets = [r["content"].replace(str(file), file.name) for r in responder.results]
    return {
        "updates": count,
        "completed": ok,
        "reported_successes": reported,
        "applied_updates": applied,
        "all_checks_pass": ok and correct and in_order and reported == count,
        "changed_lines_shown": sum(any(after[i] in s for s in snippets) for i in selected),
        "stale_lines_shown": sum(any(before[i] in s for s in snippets) for i in selected),
        "result_bytes": sum(len(s.encode("utf-8")) for s in snippets),
    }


async def run(checkout):
    source = (checkout / "src").resolve(strict=True)
    sys.path.insert(0, str(source))
    from mesh_agent import agent

    if not Path(agent.__file__).resolve().is_relative_to(source):
        raise RuntimeError("wrong source tree")
    with tempfile.TemporaryDirectory() as root:
        return {
            f"{count} {layout}": await measure(agent.MeshAgent, Path(root), count, spacing)
            for count in (1, 4, 8, 16)
            for layout, spacing in (("adjacent", 1), ("separated", 128))
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.checkout)), indent=2))
