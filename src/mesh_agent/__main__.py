from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import signal
import sys

from . import __version__
from .agent import (
    SUBAGENT_MAX_CALLS_PER_RUN,
    MeshAgent,
    _resolve_max_resumes,
    default_compact_threshold,
    write_ndjson,
)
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
    raw_subagents = cfg.get("maxSubagents")
    raw_subagents = SUBAGENT_MAX_CALLS_PER_RUN if raw_subagents is None else raw_subagents
    if isinstance(raw_subagents, bool) or not isinstance(raw_subagents, int) or raw_subagents < 0:
        parser.error(f"maxSubagents must be a non-negative integer, got {raw_subagents!r}")
    max_subagents = raw_subagents
    raw_resumes = cfg.get("maxResumes")
    if raw_resumes is not None and (isinstance(raw_resumes, bool) or not isinstance(raw_resumes, int) or raw_resumes < 0):
        parser.error(f"maxResumes must be a non-negative integer, got {raw_resumes!r}")
    raw_resumes_per_worker = cfg.get("maxResumesPerWorker")
    if raw_resumes_per_worker is not None and (
        isinstance(raw_resumes_per_worker, bool)
        or not isinstance(raw_resumes_per_worker, int)
        or raw_resumes_per_worker < 0
    ):
        parser.error(f"maxResumesPerWorker must be a non-negative integer, got {raw_resumes_per_worker!r}")
    raw_time_budget = cfg.get("timeBudgetS")
    if raw_time_budget is not None and (
        isinstance(raw_time_budget, bool)
        or not isinstance(raw_time_budget, (int, float))
        or not math.isfinite(float(raw_time_budget))
        or float(raw_time_budget) <= 0
    ):
        parser.error(f"timeBudgetS must be a positive number, got {raw_time_budget!r}")
    raw_sub_cap = cfg.get("subagentOutputCap")
    if raw_sub_cap is not None and (isinstance(raw_sub_cap, bool) or not isinstance(raw_sub_cap, int) or raw_sub_cap <= 0):
        parser.error(f"subagentOutputCap must be a positive integer, got {raw_sub_cap!r}")
    raw_blind = cfg.get("blindVerify")
    if raw_blind is not None and not isinstance(raw_blind, bool):
        parser.error(f"blindVerify must be a boolean, got {raw_blind!r}")
    raw_cycles = cfg.get("blindMaxCycles")
    if raw_cycles is not None and (isinstance(raw_cycles, bool) or not isinstance(raw_cycles, int) or raw_cycles < 0):
        parser.error(f"blindMaxCycles must be a non-negative integer, got {raw_cycles!r}")
    raw_compact = cfg.get("compactThresholdTok")
    if raw_compact is not None and (
        isinstance(raw_compact, bool) or not isinstance(raw_compact, int) or raw_compact < 10_000
    ):
        parser.error(f"compactThresholdTok must be an integer >= 10000, got {raw_compact!r}")
    effective_resumes = _resolve_max_resumes(raw_resumes) if max_subagents > 0 else 0
    if max_subagents == 0:
        tools = [t for t in MESH_TOOL_DEFS if t["name"] != "subagent"]
    elif effective_resumes == 0:
        tools = []
        for t in MESH_TOOL_DEFS:
            if t["name"] == "subagent":
                props = {k: v for k, v in t["parameters"]["properties"].items() if k != "resume"}
                if "max_turns" in props and isinstance(props["max_turns"].get("description"), str):
                    props["max_turns"] = {
                        **props["max_turns"],
                        "description": props["max_turns"]["description"].replace(", 20 for resume", ""),
                    }
                desc = t["description"].replace(" (or resume a previous one)", "").split(" Pass resume=")[0]
                tools.append({**t, "description": desc, "parameters": {**t["parameters"], "properties": props}})
            else:
                tools.append(t)
    else:
        tools = MESH_TOOL_DEFS
    llm = ProxyLLM(cfg, tools=tools)
    prompt = "" if sys.stdin.isatty() else sys.stdin.read()
    output_cap = int(cfg.get("outputCap") or 16384)
    default_compact = default_compact_threshold(str(cfg.get("provider") or ""), str(cfg.get("model") or ""))
    if raw_compact is not None:
        compact_threshold_tok = raw_compact
    else:
        compact_threshold_tok = default_compact
        raw_env_compact = (os.environ.get("MESH_COMPACT_THRESHOLD_TOK") or "").strip()
        if raw_env_compact:
            try:
                env_compact = int(raw_env_compact)
                if env_compact >= 10_000:
                    compact_threshold_tok = env_compact
            except ValueError:
                pass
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
        max_subagents=max_subagents,
        max_resumes=raw_resumes,
        max_resumes_per_worker=raw_resumes_per_worker,
        time_budget_s=float(raw_time_budget) if raw_time_budget is not None else None,
        subagent_output_cap=raw_sub_cap,
        blind_verify=raw_blind,
        blind_max_cycles=raw_cycles,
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
