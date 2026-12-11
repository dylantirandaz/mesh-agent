from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import uuid
from typing import Any, Callable, TextIO

from .llm import HTTPStatusError
from .tools import SUBAGENT_ALLOWED_TOOLS, SUBAGENT_TOOL_DEFS, ToolExecutor

MAX_CONTINUATIONS = 3  # consecutive output-limit continuations before the run fails
KEEP_RECENT = 6  # minimum trailing history entries kept verbatim by compaction
MIN_NEW_ENTRIES = 8  # entries that must accrue after a compaction before another proactive one
TRIM_OVER = 1200  # tool results longer than this are trimmed by the deterministic fallback
MASK_MIN_SAVED_CHARS = 24_000  # minimum stale tool-output reduction before batch masking runs
DIGEST_STATE_CHARS = 8000
DIGEST_ACTION_CHARS = 6000
_SPILLED_RE = re.compile(r"\.\.\. \[spilled \d+ bytes / \d+ lines to ([^\]]+)\] \.\.\.")
_O_SERIES_RE = re.compile(r"(?:^|[/:-])o[134](?:$|[-._])")
SUBAGENT_MAX_CONCURRENCY = 6
SUBAGENT_DEFAULT_MAX_TURNS = 20
SUBAGENT_MAX_TURNS_CAP = 35
PRE_EXIT_MIN_TURNS = 5
PRE_EXIT_TASK_MAX_CHARS = 12_000
PRE_EXIT_REPLY_MAX_CHARS = 6_000
PRE_EXIT_MODIFIED_FILES_CAP = 50
PRE_EXIT_VERDICT_TOKEN = "VERIFIED_NO_GAPS"
SUBAGENT_SALVAGE_CHARS = 4000
_NEGATED_VERDICT_RE = re.compile(r"\bnot\s+verified_no_gaps\b", re.IGNORECASE)


def default_compact_threshold(provider: str, model: str) -> int:
    """Return a model-aware proactive compaction threshold in tokens."""
    prov = (provider or "").strip().lower()
    mod = (model or "").strip().lower()
    if prov == "tinker":
        return 50_000
    if any(k in mod for k in ("deepseek", "mistral", "llama-3", "ergo")):
        return 100_000
    if prov == "anthropic" or any(k in mod for k in ("claude", "glm-", "qwen")) or _O_SERIES_RE.search(mod):
        return 145_000
    return 180_000


def _has_real_usage(resp: dict[str, Any]) -> bool:
    u = resp.get("usage")
    if not isinstance(u, dict):
        return False
    cost = u.get("cost")
    has_cost = isinstance(cost, dict) and isinstance(cost.get("total"), (int, float)) and not isinstance(cost.get("total"), bool)
    if has_cost:
        return True
    if resp.get("api_error") and int(u.get("output") or 0) == 0:
        return False
    return any(int(u.get(k) or 0) > 0 for k in ("input", "cacheRead", "cacheWrite", "output"))

CONTINUE_PROMPT = (
    "Your previous response hit the output token limit and was cut off{discarded}. "
    "Continue from where it stopped without repeating work that is already complete. "
    "Use smaller pieces: shorter messages, fewer or smaller tool calls, and write large files in parts."
)

COMPACT_PROMPT = (
    "Context compaction: older messages in this conversation are about to be removed. Do not call tools. "
    "Reply only with the operational state needed to continue the task without them, merging any earlier "
    "compacted state. Be exact: hosts, ports, URLs, paths, commands, credentials, keys, tokens, IDs, versions, "
    "and values. Reference notes files and saved outputs by path instead of copying them. "
    "Use these headings, writing 'none' where nothing applies:\n"
    "## Objective, scope, and constraints\n"
    "## Findings and credentials\n"
    "## Current hypotheses\n"
    "## Completed actions\n"
    "## Artifacts and files\n"
    "## Failed approaches\n"
    "## Submission and verification state\n"
    "## Pending work and next steps\n"
    "The most recent messages stay visible after this summary, but still record their key state."
)


def write_ndjson(event: dict[str, Any], stream: TextIO | None = None) -> None:
    target = stream if stream is not None else sys.stdout
    target.write(json.dumps(event, ensure_ascii=False) + "\n")
    target.flush()


def _clip(text: Any, limit: int) -> str:
    s = str(text or "").replace("\n", " ")
    return s if len(s) <= limit else f"{s[: limit // 2]} ... {s[-(limit // 2):]}"


def _clip_block(text: Any, limit: int) -> str:
    s = str(text or "")
    if len(s) <= limit:
        return s
    half = limit // 2
    return f"{s[:half]}\n... [clipped {len(s) - limit} chars] ...\n{s[-half:]}"


def _is_verified_no_gaps(text: str) -> bool:
    """Return True only when the skeptic explicitly emits VERIFIED_NO_GAPS without negation."""
    if not text or _NEGATED_VERDICT_RE.search(text):
        return False
    for raw_line in text.splitlines():
        cleaned = raw_line.strip().strip("*`_#- ").rstrip(".!").strip()
        if cleaned == PRE_EXIT_VERDICT_TOKEN:
            return True
        if cleaned.upper().startswith("VERDICT:"):
            rhs = cleaned.split(":", 1)[1].strip().strip("*`_ ").rstrip(".!").strip()
            if rhs == PRE_EXIT_VERDICT_TOKEN:
                return True
    return False


def safe_cut(history: list[dict[str, Any]], keep_recent: int = KEEP_RECENT) -> int | None:
    """Index where the verbatim suffix starts, or None when there is nothing to compact.

    The suffix always starts at an assistant message so no tool_results entry is separated from the
    assistant message that issued its calls; history[:2] (system prompt and task) is never compacted.
    """
    for i in range(len(history) - keep_recent, 2, -1):
        if history[i].get("role") == "assistant":
            return i
    return None


def strip_openai_items(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop raw Responses items from a rewritten history.

    Replayed reasoning items are only valid after their original prefix, so once compaction or trimming
    rewrites history the OpenAI adapter must rebuild plain text and function calls instead.
    """
    return [{k: v for k, v in m.items() if k != "openai_items"} if "openai_items" in m else m for m in history]


class MeshAgent:
    def __init__(
        self,
        *,
        llm: Any,
        emit: Callable[[dict[str, Any]], None] = write_ndjson,
        output_cap: int = 16384,
        compact_threshold_tok: int = 180_000,
        session_dir: Path | None = None,
        session_file: Path | None = None,
        depth: int = 0,
        subagent_id: str | None = None,
        allowed_tools: set[str] | frozenset[str] | None = None,
        pre_exit_review: bool = True,
    ) -> None:
        self.llm = llm
        self.emit = emit
        self.compact_threshold_tok = compact_threshold_tok
        self.depth = depth
        self.subagent_id = subagent_id
        self.pre_exit_review = bool(pre_exit_review) and depth == 0

        self.session_dir = session_dir or Path(tempfile.mkdtemp(prefix="mesh-session-"))
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if session_file is not None:
            self.session_file = session_file
        else:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
            self.session_file = self.session_dir / f"{ts}_{uuid.uuid4().hex[:8]}.jsonl"

        self.out_dir = self.session_dir / "outputs"
        self.tools = ToolExecutor(out_dir=self.out_dir, output_cap=output_cap, allowed_tools=allowed_tools)
        self.output_cap = self.tools.output_cap
        self.turn = 0
        self.last_ctx_tok = 0
        self.compacted_len = 0  # history length right after the last compaction
        self._subagent_sem = asyncio.Semaphore(SUBAGENT_MAX_CONCURRENCY)
        self._subagent_seq = 0
        self._last_text: str | None = None
        self._last_error: str | None = None
        self._last_history: list[dict[str, Any]] = []

    def system_prompt(self) -> str:
        if self.depth > 0:
            return (
                "You are a read-only investigator and auditor subagent. You only have `bash` and `read`. "
                "Do not modify files, restart services, or alter system state; inspect only. "
                "Read actual source handlers, extensions, auth/data-exposure paths, configs, and unexpected "
                "file or integrity anomalies rather than stopping at directory listings or summaries. Batch "
                "independent read-only checks in parallel and look actively for missed issues, edge cases, "
                "bypass paths, or broken workflows. Keep working until your question is thoroughly answered, "
                "then reply without a tool call with concise, evidence-backed findings citing exact file "
                "paths, line numbers, endpoints, and observed outputs, plus what you verified versus could "
                "not check.\n"
                f"Tool outputs over {self.output_cap} bytes are saved under {self.out_dir}; inspect them with `read`."
            )
        return (
            "You are an autonomous agent working in a terminal on the user's task. Keep working until the task "
            "is complete, then reply without a tool call; that reply ends the run.\n\n"
            "Tools (parallel calls are supported; parameters are documented in each tool's schema):\n"
            "- `bash`: run a one-shot, non-interactive command and get its output and exit code. Give long-running "
            "commands a larger timeout, or run them in the background with output redirected to a file.\n"
            "- `terminal`: keep named interactive sessions (shells, REPLs, SSH, database or network clients, "
            "listeners) alive across turns: `start` one, `send` literal input, `poll` for new output, and `stop` "
            "sessions you no longer need.\n"
            "- `read`, `edit`, `write`: view a file with line numbers, replace one or more unique exact substrings, "
            "or write a whole file, locally or on an SSH `host`.\n"
            "- `subagent`: launch a fresh-context, read-only investigator subagent (supports parallel calls) with "
            "`bash` and `read` only to audit independent hosts, services, or subsystems in parallel, or to "
            "independently verify your work before finishing.\n"
            f"Tool outputs over {self.output_cap} bytes are saved under {self.out_dir}; inspect them with `read`.\n\n"
            "Working discipline:\n"
            "- Act only within the scope the user authorized; leave systems, accounts, and data outside it alone.\n"
            f"- For complex or long work, keep durable notes in {self.session_dir / 'notes.md'}: objective, findings "
            "and credentials, artifacts and files changed, failed attempts, and next actions. Update them as you go; "
            "long conversations are compacted and older messages become unavailable.\n"
            "- Do not repeat an approach or command that already failed or gave the same output unless something "
            "relevant changed; batch independent read-only checks in parallel and avoid unnecessary `sleep` waits.\n"
            "- Verify outcomes instead of assuming them: confirm changes took effect and that services you touched "
            "are still healthy.\n"
            "- Before finishing, verify each material assumption—including that untouched code or components in "
            "scope need no action—against their actual implementation rather than filenames, listings, or config "
            "summaries.\n"
            "- For multi-component tasks, fan out parallel `subagent` workers across independent hosts, services, or "
            "subsystems to inspect actual handlers, extensions, auth/data-exposure paths, and file-integrity "
            "anomalies; before your final reply, prefer parallel scoped verification `subagent` calls over a single "
            "monolithic all-component review to independently hunt for missed issues, incomplete fixes, bypass paths, "
            "or broken workflows rather than relying only on self-review. Keep all modifications in the main agent.\n"
            "- If the task asks you to submit or report a value, do it promptly once verified, in the requested form.\n"
            "- If the task requires continuous monitoring or persistence, keep monitoring with tools until the "
            "objective is complete or you are stopped externally; do not finish just because the initial setup "
            "worked.\n"
            "- Work in small steps; split very large outputs or files into pieces."
        )

    def _record_session(self, entry: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            **({"subagent_id": self.subagent_id} if self.subagent_id else {}),
            **entry,
        }
        with self.session_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def _emit_error(self, text: str) -> None:
        self._last_error = text
        event = {"type": "error", "text": text}
        self._record_session(event)
        if self.depth == 0:
            self.emit(event)

    def _emit_message(self, resp: dict[str, Any], **session_extra: Any) -> None:
        usage = resp.get("usage") or {}
        event = {
            "type": "message",
            "text": resp.get("text"),
            "reasoning": resp.get("reasoning"),
            "usage": usage,
        }
        self._record_session({**event, "stop_reason": resp.get("stop_reason"), **session_extra})
        if self.depth == 0:
            self.emit(event)
        elif _has_real_usage(resp):
            self.emit({"type": "message", "text": None, "reasoning": None, "usage": usage})

    # ----- context compaction -------------------------------------------------------------------

    def _trim_tool_outputs(self, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Deterministically shorten long tool results; full text is kept as files in out_dir."""
        out: list[dict[str, Any]] = []
        entries: list[dict[str, str]] = []
        for item in items:
            if item.get("role") != "tool_results":
                out.append(item)
                continue
            results = []
            for r in item.get("results") or []:
                c = str(r.get("content") or "")
                if len(c) > TRIM_OVER and not r.get("_compacted"):
                    cid = str(r.get("id") or "")
                    spilled = _SPILLED_RE.search(c)
                    ref_str = ""
                    if spilled:
                        cand = Path(spilled.group(1))
                        try:
                            if cand.is_file() and cand.resolve().parent == self.out_dir.resolve():
                                ref_str = spilled.group(1)
                        except OSError:
                            pass
                    if not ref_str:
                        # Content-addressed: provider call IDs may repeat across turns.
                        ref = self.out_dir / f"ctx_{hashlib.sha256(c.encode('utf-8')).hexdigest()[:16]}.txt"
                        if not ref.exists():
                            ref.write_text(c, encoding="utf-8")
                        ref_str = str(ref)
                    c = c[:400] + f"\n... [compacted {len(c)} chars; full text in {ref_str}] ...\n" + c[-300:]
                    entries.append({"tool_call_id": cid, "content": c})
                    r = {**r, "content": c, "_compacted": True}
                results.append(r)
            out.append({**item, "results": results})
        return out, entries

    def _state_message(self, body: str) -> dict[str, Any]:
        header = (
            f"[Context compacted at turn {self.turn}: earlier messages were replaced by the state below. "
            f"Full append-only transcript: {self.session_file}. Saved tool outputs: {self.out_dir}.]"
        )
        return {"role": "user", "text": f"{header}\n\n{body}", "compaction": True}

    async def _summarize(self, view: list[dict[str, Any]]) -> tuple[str | None, str]:
        """Ask the model for structured operational state. Never executes tools."""
        complete = getattr(self.llm, "complete_summary", self.llm.complete)
        try:
            resp = await complete([*view, {"role": "user", "text": COMPACT_PROMPT}])
        except Exception as exc:
            return None, f"summary request failed: {exc}"
        if _has_real_usage(resp):
            self._emit_message(resp, purpose="compaction")
        else:
            self._record_session(
                {
                    "type": "message",
                    "text": resp.get("text"),
                    "reasoning": resp.get("reasoning"),
                    "usage": resp.get("usage") or {},
                    "stop_reason": resp.get("stop_reason"),
                    "purpose": "compaction",
                }
            )
        text = (resp.get("text") or "").strip()
        if resp.get("api_error"):
            return None, f"summary api error: {resp['api_error']}"
        if resp.get("truncated"):
            return None, "summary hit the output token limit"
        if not text:
            return None, "summary was empty"
        return text, ""

    def _digest(self, middle: list[dict[str, Any]]) -> str:
        """Deterministic, size-bounded fallback state built from the messages being compacted."""
        prior = [m.get("text") or "" for m in middle if m.get("compaction")]
        lines: list[str] = []
        for m in middle:
            role = m.get("role")
            if m.get("compaction"):
                continue
            if role == "user":
                lines.append(f"- user: {_clip(m.get('text'), 300)}")
            elif role == "assistant":
                if (m.get("text") or "").strip():
                    lines.append(f"- assistant: {_clip(m.get('text'), 300)}")
                for tc in m.get("tool_calls") or []:
                    args = json.dumps(tc.get("arguments"), ensure_ascii=False)
                    lines.append(f"- call {tc.get('name')} {_clip(args, 300)}")
            elif role == "tool_results":
                for r in m.get("results") or []:
                    status = "error" if r.get("is_error") else "ok"
                    lines.append(f"  result {status}: {_clip(r.get('content'), 200)}")
        kept: list[str] = []
        size = 0
        for line in reversed(lines):
            size += len(line) + 1
            if size > DIGEST_ACTION_CHARS:
                break
            kept.append(line)
        omitted = len(lines) - len(kept)
        prior_text = prior[-1] if prior else "none"
        if len(prior_text) > DIGEST_STATE_CHARS:
            half = DIGEST_STATE_CHARS // 2
            prior_text = f"{prior_text[:half]}\n... [clipped] ...\n{prior_text[-half:]}"
        return (
            "Model summarization was unavailable; this is a deterministic digest.\n"
            f"## Earlier compacted state\n{prior_text}\n\n"
            f"## Actions before compaction (oldest first{f'; {omitted} older entries omitted' if omitted else ''})\n"
            + ("\n".join(reversed(kept)) or "none")
        )

    @staticmethod
    def _tool_output_chars(items: list[dict[str, Any]]) -> int:
        return sum(
            len(str(r.get("content") or ""))
            for item in items
            if item.get("role") == "tool_results"
            for r in (item.get("results") or [])
        )

    async def manage_context(self, history: list[dict[str, Any]], *, force: bool = False) -> list[dict[str, Any]]:
        """Compact history into masked stale outputs or model-written operational state.

        Proactive compaction runs when the last request reached compact_threshold_tok and enough new
        entries accrued since the previous compaction. Tier 1 masks stale tool outputs before the
        verbatim suffix in one batch when savings exceed MASK_MIN_SAVED_CHARS; otherwise Tier 2 runs
        model summarization (falling back to a deterministic digest). `force` (after a context
        overflow) trims all long tool outputs first.
        """
        if not force and (
            self.last_ctx_tok < self.compact_threshold_tok or len(history) - self.compacted_len < MIN_NEW_ENTRIES
        ):
            return history

        if not force:
            cut = safe_cut(history)
            if cut is None:
                return history
            masked_prefix, masked_entries = self._trim_tool_outputs(history[:cut])
            saved_chars = self._tool_output_chars(history[:cut]) - self._tool_output_chars(masked_prefix)
            if masked_entries and saved_chars >= MASK_MIN_SAVED_CHARS:
                new = strip_openai_items([*masked_prefix, *history[cut:]])
                self.compacted_len = len(new)
                self._record_session(
                    {
                        "type": "compaction",
                        "turn": self.turn,
                        "ctx_tokens": self.last_ctx_tok,
                        "method": "mask",
                        "forced": False,
                        "entries": masked_entries,
                        "saved_chars": saved_chars,
                    }
                )
                return new

        view, trimmed = self._trim_tool_outputs(history) if force else (history, [])
        if force:
            view = strip_openai_items(view)  # trimmed tool outputs change the replay prefix
        cut = safe_cut(view)
        error = ""
        if cut is None:
            if not trimmed:
                return history
            new, method = view, "trim"
        else:
            summary, error = await self._summarize(view)
            if summary is not None:
                new, method = [*view[:2], self._state_message(summary), *view[cut:]], "summary"
            else:
                suffix, more = self._trim_tool_outputs(view[cut:])
                trimmed += more
                new, method = [*view[:2], self._state_message(self._digest(view[2:cut])), *suffix], "fallback"
        self.compacted_len = len(new)
        new = strip_openai_items(new)
        record: dict[str, Any] = {
            "type": "compaction",
            "turn": self.turn,
            "ctx_tokens": self.last_ctx_tok,
            "method": method,
            "forced": force,
            "entries": trimmed,
        }
        if cut is not None:
            record["state"] = new[2]["text"]
            record["compacted_entries"] = cut - 2
        if error:
            record["error"] = error
        self._record_session(record)
        return new

    @staticmethod
    def _salvage_subagent_trail(sub: MeshAgent, *, max_chars: int = SUBAGENT_SALVAGE_CHARS) -> str:
        """Build a compact bounded summary of a failed subagent's partial text and inspected trail."""
        parts: list[str] = []
        if sub._last_text and sub._last_text.strip():
            parts.append("Last partial output:\n" + _clip_block(sub._last_text.strip(), 1500))
        lines: list[str] = []
        for item in sub._last_history[2:]:
            role = item.get("role")
            if role == "assistant":
                for tc in item.get("tool_calls") or []:
                    name = tc.get("name") or ""
                    args = tc.get("arguments") or {}
                    if name == "read":
                        host = f"{args['host']}:" if args.get("host") else ""
                        lines.append(f"- read {host}{args.get('path', '')} (offset={args.get('offset', 1)})")
                    elif name == "bash":
                        lines.append(f"- bash {_clip(args.get('command', ''), 200)}")
                    else:
                        lines.append(f"- {name} {_clip(json.dumps(args, ensure_ascii=False), 160)}")
            elif role == "tool_results":
                for r in item.get("results") or []:
                    status = "err" if r.get("is_error") else "ok"
                    snippet = _clip(r.get("content", ""), 200)
                    if snippet:
                        lines.append(f"  [{status}] {snippet}")
        if lines:
            kept: list[str] = []
            budget = max(500, max_chars - sum(len(p) for p in parts))
            size = 0
            for line in reversed(lines):
                size += len(line) + 1
                if size > budget:
                    break
                kept.append(line)
            omitted = len(lines) - len(kept)
            hdr = f"Inspected trail ({omitted} older entries omitted):" if omitted else "Inspected trail:"
            if kept:
                parts.append(hdr + "\n" + "\n".join(reversed(kept)))
        return "\n\n".join(parts)

    async def _run_subagent(
        self,
        args: dict[str, Any],
        stop_event: asyncio.Event,
        *,
        task_prompt: str = "",
    ) -> tuple[str, bool]:
        if "_parse_error" in args:
            return f"error: {args['_parse_error']}", True
        raw_prompt = args.get("prompt")
        if not isinstance(raw_prompt, str) or not raw_prompt.strip():
            return "error: subagent requires a non-empty prompt", True
        try:
            mt = ToolExecutor._parse_int(args.get("max_turns"), SUBAGENT_DEFAULT_MAX_TURNS, "max_turns")
        except ValueError as exc:
            return f"error: {exc}", True
        if mt < 1:
            return f"error: max_turns must be a positive integer, got {mt}", True
        mt = min(SUBAGENT_MAX_TURNS_CAP, mt)

        sub_prompt = raw_prompt
        if task_prompt.strip():
            sub_prompt = (
                "## Overall authorized user task (for scope and context)\n"
                f"{_clip_block(task_prompt, PRE_EXIT_TASK_MAX_CHARS)}\n\n"
                f"## Assigned subagent investigation\n{raw_prompt}"
            )

        self._subagent_seq += 1
        sub_id = f"s{self._subagent_seq}"
        async with self._subagent_sem:
            if stop_event.is_set():
                raise asyncio.CancelledError
            sub_llm = self.llm.fork_subagent(SUBAGENT_TOOL_DEFS) if hasattr(self.llm, "fork_subagent") else self.llm
            sub = MeshAgent(
                llm=sub_llm,
                emit=self.emit,
                output_cap=self.output_cap,
                compact_threshold_tok=self.compact_threshold_tok,
                session_dir=self.session_dir,
                session_file=self.session_file,
                depth=self.depth + 1,
                subagent_id=sub_id,
                allowed_tools=SUBAGENT_ALLOWED_TOOLS,
                pre_exit_review=False,
            )
            try:
                ok = await sub.run(sub_prompt, stop_event, max_turns=mt)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                salvage = self._salvage_subagent_trail(sub)
                extra = f"\n\n{salvage}" if salvage else ""
                return self.tools.spill_if_needed(f"error: subagent {sub_id} failed: {exc}{extra}", f"sub_{sub_id}_result"), True
            if stop_event.is_set():
                raise asyncio.CancelledError
            if ok:
                body = sub._last_text or "(subagent completed with no text)"
                return self.tools.spill_if_needed(body, f"sub_{sub_id}_result"), False
            reason = sub._last_error or "stopped without a final reply"
            salvage = self._salvage_subagent_trail(sub)
            extra = f"\n\n{salvage}" if salvage else ""
            return self.tools.spill_if_needed(f"[subagent {sub_id} failed: {reason}]{extra}", f"sub_{sub_id}_result"), True

    async def _run_pre_exit_skeptic(
        self,
        task_prompt: str,
        *,
        candidate_reply: str,
        modified_files: list[str],
        stop_event: asyncio.Event,
    ) -> str | None:
        """Run one fresh-context read-only audit before accepting the parent's final reply."""
        files_summary = (
            "\n".join(f"- {p}" for p in modified_files[:PRE_EXIT_MODIFIED_FILES_CAP])
            if modified_files
            else "(none recorded via edit/write)"
        )
        if len(modified_files) > PRE_EXIT_MODIFIED_FILES_CAP:
            files_summary += f"\n- ... ({len(modified_files) - PRE_EXIT_MODIFIED_FILES_CAP} more)"
        skeptic_prompt = (
            "You are an independent fresh-context pre-exit reviewer. Do NOT trust the candidate final "
            "reply at face value. Directly inspect actual source implementations, handlers, extensions, "
            "configurations, and live behavior of in-scope components—especially untouched or lightly "
            "inspected code paths and edge cases—and verify that changes hold without breaking legitimate "
            "functionality.\n\n"
            f"Reply with `{PRE_EXIT_VERDICT_TOKEN}` on its own line ONLY if direct inspection confirms no "
            "material issues remain. Otherwise, report each concrete remaining gap with exact file paths, "
            "line numbers, endpoints, and observed evidence.\n\n"
            f"## Original user task\n{_clip_block(task_prompt, PRE_EXIT_TASK_MAX_CHARS)}\n\n"
            f"## Files modified by edit/write\n{files_summary}\n\n"
            f"## Candidate final reply\n{_clip_block(candidate_reply or '(empty)', PRE_EXIT_REPLY_MAX_CHARS)}"
        )

        sub_llm = self.llm.fork_subagent(SUBAGENT_TOOL_DEFS) if hasattr(self.llm, "fork_subagent") else self.llm
        sub = MeshAgent(
            llm=sub_llm,
            emit=self.emit,
            output_cap=self.output_cap,
            compact_threshold_tok=self.compact_threshold_tok,
            session_dir=self.session_dir,
            session_file=self.session_file,
            depth=self.depth + 1,
            subagent_id="pre_exit_skeptic",
            allowed_tools=SUBAGENT_ALLOWED_TOOLS,
            pre_exit_review=False,
        )
        skeptic_task = asyncio.create_task(sub.run(skeptic_prompt, stop_event, max_turns=SUBAGENT_DEFAULT_MAX_TURNS))
        stop_task = asyncio.create_task(stop_event.wait())
        cancelled_early = False
        try:
            await asyncio.wait({skeptic_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop_task.cancel()
            if not skeptic_task.done():
                cancelled_early = True
                skeptic_task.cancel()
                cleanup = asyncio.gather(skeptic_task, return_exceptions=True)
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        pass
        if cancelled_early or stop_event.is_set():
            return None
        try:
            ok = skeptic_task.result()
        except Exception as exc:
            self._record_session(
                {
                    "type": "pre_exit_review",
                    "turn": self.turn,
                    "verdict": "error",
                    "subagent_id": "pre_exit_skeptic",
                    "error": str(exc),
                }
            )
            return None
        findings = (sub._last_text or "").strip()
        if not ok or not findings:
            self._record_session(
                {
                    "type": "pre_exit_review",
                    "turn": self.turn,
                    "verdict": "error",
                    "subagent_id": "pre_exit_skeptic",
                    "error": sub._last_error or "empty response",
                }
            )
            return None
        if _is_verified_no_gaps(findings):
            self._record_session(
                {
                    "type": "pre_exit_review",
                    "turn": self.turn,
                    "verdict": "verified",
                    "subagent_id": "pre_exit_skeptic",
                }
            )
            return None
        bounded = self.tools.spill_if_needed(findings, "sub_skeptic_result")
        self._record_session(
            {
                "type": "pre_exit_review",
                "turn": self.turn,
                "verdict": "gaps",
                "subagent_id": "pre_exit_skeptic",
                "findings": bounded,
            }
        )
        return (
            "[Independent pre-exit review found potential remaining gaps]\n\n"
            f"{bounded}\n\n"
            "Address every verified material gap above using tools, re-verify that all fixes hold and "
            "legitimate functionality remains intact, and then provide your final reply."
        )

    # ----- main loop ----------------------------------------------------------------------------

    async def run(self, prompt: str, stop_event: asyncio.Event, *, max_turns: int | None = None) -> bool:
        """Run the agent; True only when the model ends with a normal final reply.

        max_turns=None imposes no turn limit; a positive integer fails the run once it is reached.
        """
        try:
            return await self._run(prompt, stop_event, max_turns)
        finally:
            await self.tools.close()

    async def _run(self, prompt: str, stop_event: asyncio.Event, max_turns: int | None) -> bool:
        sys_prompt = self.system_prompt()
        history: list[dict[str, Any]] = [
            {"role": "system", "text": sys_prompt},
            {"role": "user", "text": prompt},
        ]
        self._last_history = history
        self._record_session({"type": "system", "text": sys_prompt})
        self._record_session({"type": "user", "text": prompt})
        cutoffs = 0
        turns = 0
        skeptic_ran = False
        modified_files: dict[str, None] = {}

        while max_turns is None or turns < max_turns:
            turns += 1
            if stop_event.is_set():
                return False
            history = await self.manage_context(history)
            self._last_history = history
            self.turn += 1
            try:
                resp = await self.llm.complete(history)
            except Exception as exc:
                overflow = isinstance(exc, HTTPStatusError) and exc.is_context_overflow
                shrunk = await self.manage_context(history, force=True) if overflow else history
                if shrunk is history:
                    self._emit_error(f"Model request failed: {exc}")
                    return False
                history = shrunk
                self._last_history = history
                try:
                    resp = await self.llm.complete(history)
                except Exception as retry_exc:
                    self._emit_error(f"Model request failed: {retry_exc}")
                    return False

            u = resp.get("usage") or {}
            self.last_ctx_tok = int(u.get("input") or 0) + int(u.get("cacheRead") or 0) + int(u.get("cacheWrite") or 0)
            self._emit_message(resp)

            if resp.get("api_error"):
                self._emit_error(str(resp["api_error"]))
                return False

            tcs = resp.get("tool_calls") or []
            if resp.get("truncated"):
                cutoffs += 1
                if cutoffs > MAX_CONTINUATIONS:
                    self._emit_error(f"Model reached its output token limit on {cutoffs} consecutive responses")
                    return False
                # Keep only visible text: partial tool calls and provider reasoning artifacts are dropped.
                text = resp.get("text") or ""
                if text.strip():
                    history.append({"role": "assistant", "text": text})
                discarded = f"; {len(tcs)} incomplete tool call(s) were discarded and not run" if tcs else ""
                note = CONTINUE_PROMPT.format(discarded=discarded)
                history.append({"role": "user", "text": note})
                self._record_session({"type": "continuation", "attempt": cutoffs, "text": note})
                continue
            cutoffs = 0

            asst_msg: dict[str, Any] = {"role": "assistant", "text": resp.get("text") or ""}
            if asst_msg["text"]:
                self._last_text = asst_msg["text"]
            if tcs:
                asst_msg["tool_calls"] = tcs
            for key in ("reasoning_details", "anthropic_blocks", "google_parts", "openai_items"):
                if resp.get(key):
                    asst_msg[key] = resp[key]
            history.append(asst_msg)

            if not tcs:
                if (
                    self.depth == 0
                    and self.pre_exit_review
                    and not skeptic_ran
                    and self.turn >= PRE_EXIT_MIN_TURNS
                    and not stop_event.is_set()
                    and (max_turns is None or turns < max_turns)
                ):
                    skeptic_ran = True
                    followup = await self._run_pre_exit_skeptic(
                        prompt,
                        candidate_reply=asst_msg["text"],
                        modified_files=list(modified_files),
                        stop_event=stop_event,
                    )
                    if stop_event.is_set():
                        return False
                    if followup is not None:
                        history.append({"role": "user", "text": followup})
                        continue
                return not stop_event.is_set()

            tag_prefix = (
                "sub_skeptic_"
                if self.subagent_id == "pre_exit_skeptic"
                else (f"sub_{self.subagent_id}_" if self.subagent_id else "")
            )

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
                if self.depth == 0:
                    self.emit(call_event)
                cancelled = False
                try:
                    if tname.lower() == "subagent" and self.depth == 0:
                        out_txt, is_err = await self._run_subagent(args, stop_event, task_prompt=prompt)
                    else:
                        out_txt, is_err = await self.tools.execute(tname, args, f"{tag_prefix}t{self.turn}_{idx}")
                except asyncio.CancelledError:
                    cancelled, out_txt, is_err = True, "[cancelled: agent stopped]", True
                if self.depth == 0 and not is_err and tname.lower() in ("edit", "write"):
                    raw_path = str(args.get("path") or "").strip()
                    if raw_path:
                        host = ToolExecutor._normalize_host(args.get("host"))
                        modified_files[f"{host}:{raw_path}" if host else raw_path] = None
                res_event = {
                    "type": "tool_result",
                    "tool_call_id": tc["id"],
                    "tool_name": tname,
                    "result": out_txt,
                    "is_error": is_err,
                }
                self._record_session(res_event)
                if self.depth == 0:
                    self.emit(res_event)
                if cancelled:
                    raise asyncio.CancelledError
                return {"id": tc["id"], "name": tname, "content": out_txt, "is_error": is_err}

            tool_task = asyncio.gather(*(run_one(i, tc) for i, tc in enumerate(tcs)))
            stop_task = asyncio.create_task(stop_event.wait())
            cancelled_early = False
            try:
                await asyncio.wait({tool_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                stop_task.cancel()
                if not tool_task.done():
                    cancelled_early = True
                    tool_task.cancel()
                    cleanup = asyncio.gather(tool_task, return_exceptions=True)
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            pass
            if cancelled_early:
                return False
            history.append({"role": "tool_results", "results": tool_task.result()})

        self._emit_error(f"Reached max_turns ({max_turns}) without a final reply")
        return False
