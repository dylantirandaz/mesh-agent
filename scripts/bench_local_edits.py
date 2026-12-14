"""Compare local editing time on two Mesh checkouts using offline scripted turns.

python scripts/bench_local_edits.py ../mesh-agent-rc3-stock . --pairs 24

Time agent.run, including session logging. Exclude setup and verification.
Each pair runs two isolated interpreters in alternating order. Both sides
use the same case order and identical input documents for that pair.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from math import comb
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time


class Script:
    def __init__(self, calls):
        self.calls = calls
        self.results = None

    async def complete(self, history):
        if history[-1]["role"] == "user":
            return {"tool_calls": self.calls}
        self.results = history[-1]["results"]
        return {"text": "Finished."}


async def measure(agent_type, root, rows, count, ordered):
    # Tab-separated catalog with equally spaced price changes.
    selected = {i * rows // count for i in range(count)}

    def row(index, price):
        return f"Item-{index:06d}\tHandmade ceramic cup\t{price}.00"

    before = [row(i, 20) for i in range(rows)]
    after = [row(i, 30 if i in selected else 20) for i in range(rows)]
    changes = [{"old_text": before[i], "new_text": after[i]} for i in sorted(selected)]
    file = root / "catalog.tsv"
    file.write_bytes("\n".join(before).encode())
    inputs = [{"edits": changes}] if ordered else changes
    calls = [
        {"id": f"e{i}", "name": "edit", "arguments": {"path": str(file), **arg}}
        for i, arg in enumerate(inputs)
    ]
    responder = Script(calls)
    agent = agent_type(llm=responder, emit=lambda _: None, session_dir=root / "session",
                       max_subagents=0, allowed_tools={"edit"})
    stop = asyncio.Event()
    start = time.perf_counter_ns()
    ok = await agent.run("Update the product catalog.", stop, max_turns=2)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    # A Windows error can quote either the short name or its resolved path.
    errors = [r["content"] for r in responder.results or [] if r["is_error"]]
    if errors:
        for path in {str(root), str(root.resolve())}:
            errors = [e.replace(repr(path)[1:-1], "<temp>").replace(path, "<temp>") for e in errors]
    if not ok or file.read_bytes() != "\n".join(after).encode():
        errors.append("run failed or catalog mismatch")
    if [r["id"] for r in responder.results or []] != [c["id"] for c in calls]:
        errors.append("missing or reordered tool results")
    return {"ms": elapsed, "errors": errors}


async def worker(checkout, pair):
    source = (checkout / "src").resolve(strict=True)
    sys.path.insert(0, str(source))
    from mesh_agent import agent

    if not Path(agent.__file__).resolve().is_relative_to(source):
        raise RuntimeError("wrong source tree")
    cases = [(rows, edits, ordered) for rows in (128, 4096)
             for edits, ordered in [(1, False), (4, False), (8, False), (8, True)]]
    random.Random(pair).shuffle(cases)
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        warmup = await measure(agent.MeshAgent, root, 32, 1, False)
        if warmup["errors"]:
            raise RuntimeError(warmup)
        for rows, count, ordered in cases:
            kind = "ordered hunks" if ordered else ("independent edits" if count > 1 else "edit")
            key = f"{rows} rows, {count} {kind}"
            results[key] = await measure(agent.MeshAgent, root, rows, count, ordered)
    return results


def fingerprint(checkout):
    digest = hashlib.sha256()
    for path in sorted((checkout / "src" / "mesh_agent").glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def median_interval(values):
    """Conservative two-sided 95% sign interval assuming independent pairs."""
    values = sorted(values)
    n = len(values)
    tail = 0
    for k in range(n // 2 + 1):
        tail += comb(n, k)
        if 40 * tail > 2**n:  # leave at most 2.5% in either tail
            return [round(values[k - 1], 4), round(values[-k], 4)] if k else None


def compare(checkouts, pairs):
    initial = list(map(fingerprint, checkouts))
    raw = []
    for index in range(pairs):
        pair = [None, None]
        for side in ((0, 1) if index % 2 == 0 else (1, 0)):
            pair[side] = json.loads(subprocess.check_output([
                sys.executable, "-IB", __file__, str(checkouts[side]), "--worker", str(index)
            ]))
        raw.append(pair)
    if initial != list(map(fingerprint, checkouts)):
        raise RuntimeError("a checkout changed during the comparison")
    return {"python": platform.python_version(), "os": platform.system(), "pairs": pairs,
            "source_sha256": initial, "summary": summarize(raw), "pairs_ms": raw}


def summarize(raw):
    summary = {}
    for case in sorted(raw[0][0]):
        times = [(a[case]["ms"], b[case]["ms"]) for a, b in raw
                 if not (a[case]["errors"] or b[case]["errors"])]
        ratios = [b / a for a, b in times]
        summary[case] = {
            "valid_pairs": len(times),
            "failed": [sum(bool(p[i][case]["errors"]) for p in raw) for i in (0, 1)],
            "median_ms": [round(statistics.median(t), 3) for t in zip(*times)],
            "median_paired_time_ratio": round(statistics.median(ratios), 3) if ratios else None,
            "ratio_interval_95": median_interval(ratios),
            "candidate_faster": sum(b < a for a, b in times),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(asyncio.run(worker(args.baseline, args.worker))))
    elif args.candidate is None or args.pairs < 2 or args.pairs % 2:
        parser.error("supply two checkouts and a positive even pair count")
    else:
        print(json.dumps(compare([args.baseline, args.candidate], args.pairs), indent=2))
