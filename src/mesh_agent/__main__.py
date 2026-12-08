from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import signal
import sys

from . import __version__
from .agent import MeshAgent, write_ndjson
from .llm import ProxyLLM
from .tools import MESH_TOOL_DEFS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mesh-agent", description="Minimal stateless terminal coding agent")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", required=True, help="Path to JSON model configuration file")
    ap.add_argument("--session-dir", default="", help="Directory for the append-only native session transcript")
    return ap


async def amain(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prompt = "" if sys.stdin.isatty() else sys.stdin.read()
    output_cap = int(cfg.get("outputCap") or 16384)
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

    write_ndjson({"type": "start"})
    agent = MeshAgent(
        llm=ProxyLLM(cfg, tools=MESH_TOOL_DEFS),
        output_cap=output_cap,
        compact_threshold_tok=compact_threshold_tok,
        session_dir=session_dir,
    )
    await agent.run(prompt, stop_event)
    write_ndjson({"type": "end", "is_error": stop_event.is_set()})
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
