from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import signal
import sys

from . import __version__
from .agent import MeshAgent
from .events import EventEmitter
from .llm import ProxyLLM
from .tools import MESH_TOOL_DEFS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mesh-agent", description="Minimal stateless terminal coding agent")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", required=True, help="Path to JSON model configuration file")
    ap.add_argument("--session-dir", default="", help="Directory for the append-only native session transcript")
    ap.add_argument("--output-cap", type=int, default=0, help="Override inline tool output byte limit")
    ap.add_argument("--timeout-budget", type=float, default=0.0, help="Optional wall-clock budget in seconds (0 disables)")
    return ap


async def amain(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prompt = "" if sys.stdin.isatty() else sys.stdin.read()
    output_cap = int(args.output_cap or cfg.get("outputCap") or 16384)
    default_compact = 50_000 if str(cfg.get("provider") or "") == "tinker" else 180_000
    compact_threshold_tok = int(cfg.get("compactThresholdTok") or default_compact)
    session_dir = Path(args.session_dir) if args.session_dir else None

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    emitter = EventEmitter()
    await emitter.emit({"type": "start"})
    llm = ProxyLLM(cfg, tools=MESH_TOOL_DEFS)
    agent = MeshAgent(
        llm=llm,
        emitter=emitter,
        output_cap=output_cap,
        timeout_budget_sec=args.timeout_budget,
        compact_threshold_tok=compact_threshold_tok,
        session_dir=session_dir,
    )
    await agent.run(prompt, stop_event)
    await emitter.emit({"type": "end", "is_error": stop_event.is_set()})
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
