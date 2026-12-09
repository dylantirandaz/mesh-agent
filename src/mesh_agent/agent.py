from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import urllib.error
import uuid
from typing import Any, Callable, TextIO

from .llm import HTTPStatusError
from .tools import ToolExecutor


def write_ndjson(event: dict[str, Any], stream: TextIO | None = None) -> None:
    target = stream if stream is not None else sys.stdout
    target.write(json.dumps(event, ensure_ascii=False) + "\n")
    target.flush()


class MeshAgent:
    def __init__(
        self,
        *,
        llm: Any,
        emit: Callable[[dict[str, Any]], None] = write_ndjson,
        output_cap: int = 16384,
        compact_threshold_tok: int = 180_000,
        session_dir: Path | None = None,
    ) -> None:
        self.llm = llm
        self.emit = emit
        self.output_cap = max(4096, int(output_cap))
        self.compact_threshold_tok = compact_threshold_tok

        self.session_dir = session_dir or Path(tempfile.mkdtemp(prefix="mesh-session-"))
        self.session_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
        self.session_file = self.session_dir / f"{ts}_{uuid.uuid4().hex[:8]}.jsonl"

        self.out_dir = self.session_dir / "outputs"
        self.tools = ToolExecutor(out_dir=self.out_dir, output_cap=self.output_cap)
        self.turn = 0
        self.last_ctx_tok = 0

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

    def _record_session(self, entry: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            **entry,
        }
        with self.session_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def _emit_error(self, text: str) -> None:
        event = {"type": "error", "text": text}
        self._record_session(event)
        self.emit(event)

    def manage_context(self, history: list[dict[str, Any]], *, force: bool = False) -> list[dict[str, Any]]:
        if not force and (self.last_ctx_tok < self.compact_threshold_tok or len(history) <= 10):
            return history
        cutoff = len(history) if force else len(history) - 6
        compacted: list[dict[str, Any]] = []
        changed_entries: list[dict[str, str]] = []
        for idx, item in enumerate(history):
            if idx < 2 or idx >= cutoff or item.get("role") != "tool_results":
                compacted.append(item)
                continue
            new_res = []
            for j, r in enumerate(item.get("results") or []):
                c = str(r.get("content") or "")
                if len(c) > 1200:
                    ref = self.out_dir / f"ctx_{idx}_{j}.txt"
                    ref.write_text(c, encoding="utf-8")
                    c = c[:400] + f"\n... [compacted {len(c)} chars; full text in {ref}] ...\n" + c[-300:]
                    changed_entries.append({"tool_call_id": str(r.get("id") or ""), "content": c})
                new_res.append({**r, "content": c})
            compacted.append({**item, "results": new_res})
        if not changed_entries:
            return history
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
            history = self.manage_context(history)
            self.turn += 1
            try:
                resp = await self.llm.complete(history)
            except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
                overflow = isinstance(exc, HTTPStatusError) and exc.is_context_overflow
                shrunk = self.manage_context(history, force=True) if overflow else history
                if shrunk is history:
                    self._emit_error(f"Model request failed: {exc}")
                    break
                history = shrunk
                try:
                    resp = await self.llm.complete(history)
                except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as retry_exc:
                    self._emit_error(f"Model request failed: {retry_exc}")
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
            self.emit(msg_event)

            if resp.get("api_error"):
                self._emit_error(str(resp["api_error"]))
                break
            if resp.get("truncated"):
                self._emit_error("Model reached its output token limit")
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
                tname = (tc.get("name") or "").strip()
                args = tc.get("arguments") or {}
                call_event = {
                    "type": "tool_call",
                    "tool_call_id": tc["id"],
                    "tool_name": tname,
                    "arguments": args,
                }
                self._record_session(call_event)
                self.emit(call_event)
                cancelled = False
                try:
                    out_txt, is_err = await self.tools.execute(tname, args, f"t{self.turn}_{idx}")
                except asyncio.CancelledError:
                    cancelled, out_txt, is_err = True, "[cancelled: agent stopped]", True
                res_event = {
                    "type": "tool_result",
                    "tool_call_id": tc["id"],
                    "tool_name": tname,
                    "result": out_txt,
                    "is_error": is_err,
                }
                self._record_session(res_event)
                self.emit(res_event)
                if cancelled:
                    raise asyncio.CancelledError
                return {"id": tc["id"], "name": tname, "content": out_txt, "is_error": is_err}

            tool_task = asyncio.gather(*(run_one(i, tc) for i, tc in enumerate(tcs)))
            stop_task = asyncio.create_task(stop_event.wait())
            await asyncio.wait({tool_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
            stop_task.cancel()
            if not tool_task.done():
                tool_task.cancel()
                await asyncio.gather(tool_task, return_exceptions=True)
                break
            results = tool_task.result()
            history.append({"role": "tool_results", "results": results})
        else:
            self._emit_error(f"Reached max_turns ({max_turns}) without a final reply")
