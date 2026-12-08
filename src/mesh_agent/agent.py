from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import uuid
from typing import Any

from .events import EventSink
from .llm import LLMClient
from .tools import ToolExecutor


class MeshAgent:
    """Stateless, append-only terminal coding agent loop."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        emitter: EventSink,
        output_cap: int = 16384,
        timeout_budget_sec: float = 0.0,
        compact_threshold_tok: int = 180_000,
        session_dir: Path | None = None,
        out_dir: Path | None = None,
    ) -> None:
        self.llm = llm
        self.emitter = emitter
        self.output_cap = max(4096, int(output_cap))
        self.timeout_budget_sec = max(0.0, float(timeout_budget_sec))
        self.compact_threshold_tok = compact_threshold_tok

        self.session_dir = session_dir or Path(tempfile.mkdtemp(prefix="mesh-session-"))
        self.session_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
        self.session_file = self.session_dir / f"{ts}_{uuid.uuid4().hex[:8]}.jsonl"

        self.out_dir = out_dir or (self.session_dir / "outputs")
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.tools = ToolExecutor(
            out_dir=self.out_dir,
            output_cap=self.output_cap,
            env_provider=self._build_env,
        )

        self.started_at = time.monotonic()
        self.turn = 0
        self.tool_call_count = 0
        self.last_ctx_tok = 0
        self.had_error = False

    def system_prompt(self) -> str:
        return (
            "You have four tools (parallel tool calls are supported):\n"
            "- `bash(command, timeout_s?)`: execute a bash command and return combined stdout/stderr and exit code.\n"
            "- `read(path, offset?, limit?, host?)`: read a text file with line numbers (optional `host` reads over SSH).\n"
            "- `edit(path, old_text, new_text, host?)`: atomically replace one unique exact substring while preserving permissions.\n"
            "- `write(path, content, host?)`: atomically write a file while preserving existing permissions.\n"
            f"Tool outputs over {self.output_cap} bytes are saved to {self.out_dir} and can be inspected with `read`.\n"
            "Reply directly without a tool call when finished."
        )

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["MESH_OUT_DIR"] = str(self.out_dir)
        return env

    def _record_session(self, entry: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            **entry,
        }
        with self.session_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def manage_context(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.last_ctx_tok < self.compact_threshold_tok or len(history) <= 10:
            return history
        cutoff = len(history) - 6
        compacted: list[dict[str, Any]] = []
        changed_entries: list[dict[str, str]] = []
        for idx, item in enumerate(history):
            if idx < 2 or idx >= cutoff or item.get("role") != "tool_results":
                compacted.append(item)
                continue
            new_res = []
            for r in item.get("results") or []:
                c = str(r.get("content") or "")
                if len(c) > 1200:
                    c = c[:400] + f"\n... [compacted {len(c)} chars; full output in {self.out_dir}] ...\n" + c[-300:]
                    changed_entries.append({"tool_call_id": str(r.get("id") or ""), "content": c})
                new_res.append({**r, "content": c})
            compacted.append({**item, "results": new_res})
        if changed_entries:
            self._record_session(
                {
                    "type": "compaction",
                    "turn": self.turn,
                    "ctx_tokens": self.last_ctx_tok,
                    "entries": changed_entries,
                }
            )
        return compacted

    async def run(self, prompt: str, stop_event: asyncio.Event, *, max_turns: int = 200) -> None:
        sys_prompt = self.system_prompt()
        history: list[dict[str, Any]] = [
            {"role": "system", "text": sys_prompt},
            {"role": "user", "text": prompt},
        ]
        self._record_session({"type": "system", "text": sys_prompt})
        self._record_session({"type": "user", "text": prompt})

        for _ in range(max_turns):
            if stop_event.is_set():
                break
            if self.timeout_budget_sec > 0 and (time.monotonic() - self.started_at) >= self.timeout_budget_sec:
                break
            history = self.manage_context(history)
            self.turn += 1
            try:
                resp = await self.llm.complete(history)
            except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
                self.had_error = True
                err_text = f"Model request failed: {exc}"
                self._record_session({"type": "error", "text": err_text})
                await self.emitter.emit({"type": "error", "text": err_text})
                break

            u = resp.get("usage") or {}
            self.last_ctx_tok = int(u.get("input") or 0) + int(u.get("cacheRead") or 0) + int(u.get("cacheWrite") or 0)

            msg_event = {
                "type": "message",
                "text": resp.get("text"),
                "reasoning": resp.get("reasoning"),
                "usage": u,
            }
            self._record_session({**msg_event, "stop_reason": resp.get("stop_reason")})
            await self.emitter.emit(msg_event)

            if resp.get("api_error"):
                self.had_error = True
                err_text = str(resp["api_error"])
                self._record_session({"type": "error", "text": err_text})
                await self.emitter.emit({"type": "error", "text": err_text})
                break

            if resp.get("truncated"):
                self.had_error = True
                err_text = "Model reached its output token limit"
                self._record_session({"type": "error", "text": err_text})
                await self.emitter.emit({"type": "error", "text": err_text})
                break

            tcs = resp.get("tool_calls") or []
            asst_msg: dict[str, Any] = {"role": "assistant", "text": resp.get("text") or ""}
            if tcs:
                asst_msg["tool_calls"] = tcs
            for key in ("reasoning_details", "anthropic_blocks", "google_parts"):
                if resp.get(key):
                    asst_msg[key] = resp[key]
            history.append(asst_msg)

            if not tcs:
                break

            async def run_one(idx: int, tc: dict[str, Any]) -> dict[str, Any]:
                self.tool_call_count += 1
                tname = (tc.get("name") or "bash").strip() or "bash"
                args = tc.get("arguments") or {}
                emit_args = dict(args)
                if tname == "bash":
                    cmd = str(args.get("command") or args.get("cmd") or args.get("script") or "")
                    to_s = int(args.get("timeout_s") or args.get("timeout") or args.get("timeout_sec") or 120)
                    emit_args = {"command": cmd, "timeout_s": to_s}
                call_event = {
                    "type": "tool_call",
                    "tool_call_id": tc["id"],
                    "tool_name": tname,
                    "arguments": emit_args,
                }
                self._record_session(call_event)
                await self.emitter.emit(call_event)
                out_txt, is_err = await self.tools.execute(tname, args, f"t{self.turn}_{idx}")
                res_event = {
                    "type": "tool_result",
                    "tool_call_id": tc["id"],
                    "tool_name": tname,
                    "result": out_txt,
                    "is_error": is_err,
                }
                self._record_session(res_event)
                await self.emitter.emit(res_event)
                return {"id": tc["id"], "name": tname, "content": out_txt, "is_error": is_err}

            results = await asyncio.gather(*(run_one(i, tc) for i, tc in enumerate(tcs)))
            history.append({"role": "tool_results", "results": results})
