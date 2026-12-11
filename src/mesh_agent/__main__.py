from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import signal
import sys

from . import __version__
from .agent import MeshAgent, default_compact_threshold, write_ndjson
from .llm import ProxyLLM
from .tools import MESH_TOOL_DEFS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="mesh-agent", description="Minimal stateless terminal coding agent")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", required=True, help="Path to JSON model configuration file")
    ap.add_argument("--session-dir", default="", help="Directory for the append-only native session transcript")
    return ap


async def amain(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    raw_turns = cfg.get("maxTurns")
    raw_turns = 0 if raw_turns is None else raw_turns
    if isinstance(raw_turns, bool) or not isinstance(raw_turns, int) or raw_turns < 0:
        parser.error(f"maxTurns must be a non-negative integer (0 means unlimited), got {raw_turns!r}")
    max_turns = raw_turns or None
    raw_review = cfg.get("preExitReview", True)
    if not isinstance(raw_review, bool):
        parser.error(f"preExitReview must be a boolean, got {raw_review!r}")
    llm = ProxyLLM(cfg, tools=MESH_TOOL_DEFS)
    prompt = "" if sys.stdin.isatty() else sys.stdin.read()
    output_cap = int(cfg.get("outputCap") or 16384)
    default_compact = default_compact_threshold(str(cfg.get("provider") or ""), str(cfg.get("model") or ""))
    compact_threshold_tok = int(cfg.get("compactThresholdTok") or default_compact)
    session_dir = Path(args.session_dir) if args.session_dir else None

    stop_event = asyncio.Event()

    def _on_stop() -> None:
        stop_event.set()
        llm.cancel()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_stop)
        except NotImplementedError:
            pass

    write_ndjson({"type": "start"})
    agent = MeshAgent(
        llm=llm,
        output_cap=output_cap,
        compact_threshold_tok=compact_threshold_tok,
        session_dir=session_dir,
        pre_exit_review=raw_review,
    )
    ok = False
    try:
        ok = await agent.run(prompt, stop_event, max_turns=max_turns)
    finally:
        write_ndjson({"type": "end", "is_error": not ok})
    return 0 if ok else 1


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
