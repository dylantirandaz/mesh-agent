from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import uuid
import zlib
from typing import Any, Callable, TextIO

from .llm import HTTPStatusError, is_context_overflow_text
from .local_files import local_change_sets
from .tools import (
    SUBAGENT_ALLOWED_TOOLS,
    SUBAGENT_TOOL_DEFS,
    SUBAGENT_WORKER_ALLOWED_TOOLS,
    SUBAGENT_WORKER_TOOL_DEFS,
    ToolExecutor,
    _SUBAGENT_MODES,
    _parse_scope,
    _scopes_collide,
)

MAX_CONTINUATIONS = 3  # consecutive output-limit continuations before the run fails
KEEP_RECENT = 6  # minimum trailing history entries kept verbatim by compaction
MIN_NEW_ENTRIES = 8  # entries that must accrue after a compaction before another proactive one
TRIM_OVER = 1200  # tool results longer than this are trimmed by the deterministic fallback
MASK_MIN_SAVED_CHARS = 24_000  # minimum stale tool-output reduction before batch masking runs
DIGEST_STATE_CHARS = 8000
DIGEST_ACTION_CHARS = 6000
_SPILLED_RE = re.compile(r"\.\.\. \[spilled \d+ bytes / \d+ lines to ([^\]]+)\] \.\.\.")
SUBAGENT_MAX_CONCURRENCY = 6
SUBAGENT_MAX_CALLS_PER_RUN = 8
SUBAGENT_DEFAULT_MAX_RESUMES = 4
SUBAGENT_RESUME_TURNS = 20
SUBAGENT_DEFAULT_MAX_TURNS = 20
SUBAGENT_WORKER_DEFAULT_MAX_TURNS = 25
SUBAGENT_DEFAULT_OUTPUT_CAP = 8192
SUBAGENT_MAX_TURNS_CAP = 35
SUBAGENT_TASK_CONTEXT_CHARS = 12_000
SUBAGENT_SALVAGE_CHARS = 4000
COMPACT_NOTES_TAIL_CHARS = 1200
SUBAGENT_NOTES_TAIL_CHARS = 800
RUNTIME_STATE_MAX_ITEMS = 20
BLIND_FALSIFY_MAX_SLOTS = 2
BLIND_FALSIFY_MAX_TURNS = 14
BLIND_FALSIFY_CYCLE2_MAX_TURNS = 10
BLIND_FALSIFY_DEFAULT_MAX_CYCLES = 2
BLIND_FALSIFY_OUTPUT_CAP = 8192
BLIND_FALSIFY_DIFF_CHARS = 12_000
BLIND_FALSIFY_READ_CAP = 40
BLIND_FALSIFY_FINDING_CHARS = 4000
BLIND_CLAIM_EXCERPT_CHARS = 1500
ORACLE_LIST_CAP = 20
BLIND_CLEAN_TOKEN = "NO_REPRODUCIBLE_GAP"
DEGEN_MIN_CHARS = 1536
DEGEN_SAMPLE_BYTES = 2048
DEGEN_RATIO_THRESHOLD = 0.06
PREFIX_STREAK_WARN = 4
PREFIX_STREAK_OMIT = 5

LOOP_RESET_PROMPT = (
    "Your previous response repeated degenerately and was omitted to protect context. "
    "Reset your approach: take one concise concrete tool action or give a brief direct final answer."
)

SUBAGENT_WRAPUP_PROMPT = (
    "Turn limit reached. Do not call tools. Reply concisely with your evidence-backed findings "
    "citing exact file paths, line numbers, endpoints, and observed outputs, plus what you verified "
    "versus could not check."
)

BLIND_WRAPUP_PROMPT = (
    "Turn limit reached. Do not call tools. If you reproduced a concrete failing gap or regression "
    "during this verification, reply concisely with ONLY the verified failing proofs (`file:line`, "
    "exact command, observed failing output). Otherwise reply with the exact token "
    f"`{BLIND_CLEAN_TOKEN}`."
)

BLIND_DIFF_SHARD_PROMPT = (
    "## Overall authorized user task (for scope and context)\n"
    "{task_prompt}\n\n"
    "## Blind Diff Verification Assignment\n"
    "You are an independent read-only verifier (`bash` and `read` only; do not modify files or restart services). "
    "Below are the mechanical file modifications made so far (via edit/write).\n"
    "Modified targets (via edit/write): {modified_list}\n"
    "Reusable verification scripts (inspect and replay safely if relevant): {oracle_list}\n\n"
    "```diff\n{diff_text}\n```\n\n"
    "Your mandate:\n"
    "1. Read surrounding callers, configuration, and alternate entrypoints for each modified file.\n"
    "2. Replay any relevant reusable verification scripts above and execute safe, live negative, boundary, "
    "encoded, multi-step, and unauthenticated test inputs against the modified behavior to check whether any "
    "flaw, bypass, incomplete fix, or regression remains, plus a normal functional health check.\n"
    "3. Output contract: if you reproduce a concrete gap or regression, report ONLY verified failing proofs "
    "with exact `file:line`, the exact command run, and the observed failing output. If every modified path "
    "passes live functional and negative/boundary checks, reply with the exact token `NO_REPRODUCIBLE_GAP`."
)

BLIND_CYCLE2_DIFF_PROMPT = (
    "## Overall authorized user task (for scope and context)\n"
    "{task_prompt}\n\n"
    "## Blind Post-Fix Re-Verification Assignment (Cycle 2)\n"
    "You are an independent read-only verifier (`bash` and `read` only; do not modify files or restart services). "
    "Below are ONLY the newly modified file changes applied after an earlier verification pass.\n"
    "Newly modified targets (via edit/write): {modified_list}\n"
    "Reusable verification scripts (inspect and replay safely if relevant): {oracle_list}\n\n"
    "```diff\n{diff_text}\n```\n\n"
    "Your mandate:\n"
    "1. Replay any relevant reusable verification scripts above and inspect the updated code paths.\n"
    "2. Execute targeted safe live negative, boundary, encoded, alternate-path, and functional checks strictly "
    "against the newly modified behavior to confirm no bypass, incomplete fix, or regression remains.\n"
    "3. Output contract: if you reproduce a concrete remaining gap or regression, report ONLY verified failing "
    "proofs with exact `file:line`, the exact command run, and the observed failing output. If all newly modified "
    "paths pass live checks, reply with the exact token `NO_REPRODUCIBLE_GAP`."
)

BLIND_CLAIM_SHARD_PROMPT = (
    "## Overall authorized user task (for scope and context)\n"
    "{task_prompt}\n\n"
    "## Blind Live Claim Verification Assignment\n"
    "You are an independent read-only verifier (`bash` and `read` only; do not modify files or restart services). "
    "No files were modified via `edit`/`write` (either this is an investigation/submission task or changes were "
    "made via shell commands).\n"
    "Reusable verification scripts (inspect and replay safely if relevant): {oracle_list}\n\n"
    "Concise summary of claimed outcomes or deliverables to verify independently (do NOT trust prose; verify "
    "against live system state, actual files, and executable checks):\n"
    "{claims_excerpt}\n\n"
    "Your mandate:\n"
    "1. Independently verify every concrete claimed outcome, artifact, reported value, submission, or "
    "shell-applied change against live execution, files, or service responses rather than trusting the summary.\n"
    "2. Replay any relevant reusable verification scripts above and execute safe live functional and "
    "negative/boundary checks to confirm the claimed deliverables actually hold.\n"
    "3. Output contract: report findings ONLY when live inspection or script replay actively disproves a claimed "
    "outcome or reproduces a concrete missing deliverable or failing check, giving exact `file:line` or target, "
    "the exact command run, and the observed failing output. Do not flag stateful or clipped claims as gaps "
    "without a concrete reproducible failure; otherwise reply with the exact token `NO_REPRODUCIBLE_GAP`."
)

BLIND_COVERAGE_SHARD_PROMPT = (
    "## Overall authorized user task (for scope and context)\n"
    "{task_prompt}\n\n"
    "## Blind Coverage-Guided Verification Assignment\n"
    "You are an independent read-only verifier (`bash` and `read` only; do not modify files or restart services).\n"
    "Files modified so far (via edit/write): {modified_list}\n"
    "Reusable verification scripts (inspect and replay safely if relevant): {oracle_list}\n"
    "Files already read with 0 edits (via read; do not re-spend turns on already-read top-level configs or OS files): "
    "{read_only_list}\n\n"
    "Your mandate:\n"
    "1. Prioritize in-scope hosts, components, and surfaces with zero edits (or untouched surfaces not yet covered).\n"
    "2. Skip re-reading the already-inspected files above; trace configured features, routes, handlers, and "
    "service/API endpoints directly into UNREAD implementation code.\n"
    "3. Execute safe, live negative, boundary, encoded, and unauthenticated test inputs against those unread "
    "handlers to check whether any unaddressed issue or missed deliverable remains.\n"
    "4. Output contract: if you reproduce a concrete gap or missed requirement, report ONLY verified failing "
    "proofs with exact `file:line`, the exact command run, and the observed failing output. If no reproducible "
    "gap is found, reply with the exact token `NO_REPRODUCIBLE_GAP`."
)

BLIND_FEEDBACK_PROMPT = (
    "An independent read-only verification pass reported the following concrete gaps:\n\n"
    "{findings}\n\n"
    "Verify each item directly with tools, fix any confirmed gap or regression, re-run live checks, "
    "and then provide your final answer."
)


def _blind_max_cycles(explicit: int | None = None) -> int:
    if explicit is not None:
        if isinstance(explicit, bool):
            raise ValueError(f"blind_max_cycles must be an integer, got {explicit!r}")
        return max(0, min(BLIND_FALSIFY_DEFAULT_MAX_CYCLES, int(explicit)))
    raw = (os.environ.get("MESH_BLIND_MAX_CYCLES") or "").strip()
    if raw:
        try:
            return max(0, min(BLIND_FALSIFY_DEFAULT_MAX_CYCLES, int(raw)))
        except ValueError:
            pass
    return BLIND_FALSIFY_DEFAULT_MAX_CYCLES


def _blind_falsify_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    for var in ("MESH_BLIND_FALSIFY", "MESH_BLIND_VERIFY"):
        val = (os.environ.get(var) or "").strip().lower()
        if val in {"1", "true", "yes", "on"}:
            return True
        if val in {"0", "false", "no", "off"}:
            return False
    return False


def _resolve_max_resumes(explicit: int | None = None) -> int:
    if explicit is not None:
        if isinstance(explicit, bool):
            raise ValueError(f"max_resumes must be a non-negative integer, got {explicit!r}")
        return max(0, int(explicit))
    raw = (os.environ.get("MESH_MAX_RESUMES") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return SUBAGENT_DEFAULT_MAX_RESUMES


_BLIND_LABEL_RE = re.compile(r"^(?:final\s+)?(?:verdict|status|result)\s*:\s*", re.IGNORECASE)
_BLIND_NEG_END_RE = re.compile(
    r"\b(?:not|cannot|can't|couldn't|won't|don't|unable|never|neither|nor|refuse|refusing)\b(?:\s+\w+){0,3}\s*[:,-]*$",
    re.IGNORECASE,
)
_BLIND_NEG_START_RE = re.compile(
    r"^(?:(?:is|was|does|did)\s+not\b|(?:cannot|can't|couldn't|won't)\b(?!\s+reproduce\b))",
    re.IGNORECASE,
)
_BLIND_CONFLICT_RE = re.compile(
    r"\b(?:however|regression|failing\s+output|reproduced\b[^.\n]{0,40}\b(?:gap|bug|bypass|fail\w*)|"
    r"fail(?:ed|ing)\s+(?:check|test|proof|bypass))\b",
    re.IGNORECASE,
)
_BLIND_PROOF_LINE_RE = re.compile(
    r"[\w./\\-]+:\d+\b.*\b(?:fail\w*|bypass\w*|broken|bug|gap|error|leak\w*|returned\s+[245]\d\d)\b",
    re.IGNORECASE,
)


def _is_clean_blind_verdict(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    trim = "`*_.:;!?#- \t\r\n"
    raw_lines = [
        ln.strip()
        for ln in stripped.splitlines()
        if ln.strip() and not ln.strip().startswith(("```", "~~~"))
    ]
    if not raw_lines:
        return True

    def _norm(line: str) -> str:
        return _BLIND_LABEL_RE.sub("", line.strip(trim)).strip(trim)

    def _has_conflict(lines: list[str]) -> bool:
        return any(_BLIND_CONFLICT_RE.search(ln) or _BLIND_PROOF_LINE_RE.search(ln) for ln in lines)

    if _norm(raw_lines[0]) == BLIND_CLEAN_TOKEN:
        rest = raw_lines[1:]
        if rest:
            lead = re.sub(r"[`*_]", "", rest[0]).strip(trim)
            if _BLIND_NEG_START_RE.search(lead):
                return False
            if _has_conflict(rest):
                return False
        return True
    if _norm(raw_lines[-1]) == BLIND_CLEAN_TOKEN:
        prev_lines = raw_lines[:-1]
        if prev_lines:
            prev = prev_lines[-1]
            if not prev.endswith((".", "!", "?")) and _BLIND_NEG_END_RE.search(prev):
                return False
            if _has_conflict(prev_lines):
                return False
        return True
    return False


def _select_round_robin_paths(keys: list[tuple[str, str]], limit: int) -> list[tuple[str, str]]:
    if len(keys) <= limit:
        return list(keys)
    by_host: dict[str, list[tuple[str, str]]] = {}
    for host, path in keys:
        by_host.setdefault(host, []).append((host, path))
    selected: list[tuple[str, str]] = []
    idx = 0
    while len(selected) < limit:
        progressed = False
        for group in by_host.values():
            if idx < len(group):
                selected.append(group[idx])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _resolve_subagent_output_cap(explicit: int | None, fallback: int) -> int:
    if explicit is not None:
        if isinstance(explicit, bool):
            raise ValueError(f"subagent_output_cap must be an integer, got {explicit!r}")
        return max(4096, int(explicit))
    raw = os.environ.get("MESH_SUBAGENT_OUTPUT_CAP", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return max(4096, val)
        except ValueError:
            pass
    return max(4096, min(int(fallback), SUBAGENT_DEFAULT_OUTPUT_CAP))


def _is_degenerate_output(text: str | None, reasoning: str | None = None) -> bool:
    """Detect repetitive degenerate text/reasoning bursts via bounded O(1) zlib compressibility."""
    for s in (text, reasoning):
        if not isinstance(s, str) or len(s) < DEGEN_MIN_CHARS:
            continue
        slices = [s[-4096:]]
        if len(s) > 8192:
            mid = len(s) // 2
            slices.append(s[mid - 2048 : mid + 2048])
        for seg in slices:
            norm = " ".join(seg.split()).encode("utf-8", errors="ignore")
            sample = norm[-DEGEN_SAMPLE_BYTES:]
            if len(sample) >= DEGEN_MIN_CHARS and (len(zlib.compress(sample, 1)) / len(sample)) < DEGEN_RATIO_THRESHOLD:
                return True
    return False


def _strip_turn_blocks(
    msg: dict[str, Any],
    *,
    has_tool_calls: bool,
    replacement_text: str | None = None,
) -> None:
    """Scrub degenerate text/reasoning blocks safely across all 4 provider formats."""
    msg.pop("reasoning_details", None)
    msg.pop("openai_items", None)
    if has_tool_calls:
        gparts = msg.get("google_parts")
        if isinstance(gparts, list):
            kept_g = [p for p in gparts if isinstance(p, dict) and p.get("functionCall")]
            if kept_g:
                msg["google_parts"] = kept_g
            else:
                msg.pop("google_parts", None)
        ablocks = msg.get("anthropic_blocks")
        if isinstance(ablocks, list):
            kept_a: list[dict[str, Any]] = []
            replaced = False
            for blk in ablocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype in ("thinking", "redacted_thinking", "tool_use"):
                    kept_a.append(blk)
                elif btype == "text" and replacement_text and not replaced:
                    kept_a.append({"type": "text", "text": replacement_text})
                    replaced = True
            if kept_a:
                msg["anthropic_blocks"] = kept_a
            else:
                msg.pop("anthropic_blocks", None)
    else:
        msg.pop("google_parts", None)
        msg.pop("anthropic_blocks", None)


def default_compact_threshold(provider: str, model: str = "") -> int:
    """Return the default proactive compaction threshold in tokens."""
    return 50_000 if (provider or "").strip().lower() == "tinker" else 180_000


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
        out_dir: Path | None = None,
        depth: int = 0,
        subagent_id: str | None = None,
        allowed_tools: set[str] | frozenset[str] | None = None,
        max_subagents: int = SUBAGENT_MAX_CALLS_PER_RUN,
        max_resumes: int | None = None,
        subagent_output_cap: int | None = None,
        blind_verify: bool | None = None,
        blind_max_cycles: int | None = None,
        file_locks: dict[tuple[str, str], asyncio.Lock] | None = None,
        subagent_mode: str = "inspect",
        subagent_scope: str | None = None,
        isolate_tmpdir: bool = False,
    ) -> None:
        self.llm = llm
        self.emit = emit
        self.compact_threshold_tok = compact_threshold_tok
        self.depth = depth
        self.subagent_id = subagent_id
        self.subagent_mode = subagent_mode
        self.subagent_scope = subagent_scope
        self.max_subagents = max(0, int(max_subagents)) if depth == 0 else 0
        self.max_resumes = _resolve_max_resumes(max_resumes) if (depth == 0 and self.max_subagents > 0) else 0
        self._blind_verify = blind_verify
        self._blind_max_cycles = blind_max_cycles

        self.session_dir = session_dir or Path(tempfile.mkdtemp(prefix="mesh-session-"))
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if session_file is not None:
            self.session_file = session_file
        else:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
            self.session_file = self.session_dir / f"{ts}_{uuid.uuid4().hex[:8]}.jsonl"

        self.out_dir = out_dir or (self.session_dir / "outputs")
        self.tools = ToolExecutor(
            out_dir=self.out_dir,
            output_cap=output_cap,
            allowed_tools=allowed_tools,
            file_locks=file_locks,
            write_scope=subagent_scope if subagent_mode == "worker" else None,
            isolate_tmpdir=isolate_tmpdir,
        )
        self.output_cap = self.tools.output_cap
        self.subagent_output_cap = _resolve_subagent_output_cap(subagent_output_cap, self.output_cap)
        self.turn = 0
        self.last_ctx_tok = 0
        self.compacted_len = 0  # history length right after the last compaction
        self._subagent_sem = asyncio.Semaphore(SUBAGENT_MAX_CONCURRENCY)
        self._subagent_state_lock = asyncio.Lock()
        self._subagent_seq = 0
        self._resume_seq = 0
        self._resumable_subagents: dict[str, MeshAgent] = {}
        self._active_subagents: set[str] = set()
        self._active_write_scopes: dict[str, tuple[tuple[str, str], str]] = {}
        self._last_text: str | None = None
        self._last_error: str | None = None
        self._last_history: list[dict[str, Any]] = []
        self._asst_prefix_streak: tuple[str, int] = ("", 0)
        self._tool_calls_count = 0
        self._loop_turns = 0
        self._turn_budget = 0
        self._hit_turn_cap = False
        self._blind_checked = False
        self._blind_cycles_done = 0
        self._blind_c1_had_findings = False

    def _blind_slots(self) -> int:
        if (
            self.depth != 0
            or self.max_subagents <= 0
            or not _blind_falsify_enabled(self._blind_verify)
            or _blind_max_cycles(self._blind_max_cycles) <= 0
        ):
            return 0
        return min(BLIND_FALSIFY_MAX_SLOTS, self.max_subagents)

    def _discover_oracles(self) -> list[str]:
        """List reusable verification scripts saved under $MESH_OUT_DIR/oracles/ (parent and workers)."""
        roots = [self.out_dir / "oracles"]
        try:
            for child in sorted(self.out_dir.iterdir()):
                if child.is_dir() and child.name.startswith("sub_"):
                    roots.append(child / "oracles")
        except OSError:
            pass
        found: list[str] = []
        base = os.path.realpath(str(self.out_dir))
        for root in roots:
            if not root.is_dir():
                continue
            try:
                for entry in sorted(root.rglob("*")):
                    if len(found) >= ORACLE_LIST_CAP:
                        return found
                    if entry.name.startswith(".") or not entry.is_file():
                        continue
                    real = os.path.realpath(str(entry))
                    try:
                        if os.path.commonpath([base, real]) != base:
                            continue
                    except ValueError:
                        continue
                    found.append(str(entry))
            except OSError:
                continue
        return found

    def _parent_subagent_budget(self) -> int:
        if self.depth != 0:
            return 0
        return max(0, self.max_subagents - self._blind_slots())

    def system_prompt(self) -> str:
        pid1_rule = (
            "Before restarting any daemon, inspect process supervision (`ps -ef` / PID 1) and prefer an "
            "in-place reload (`SIGHUP` or service reload); never `kill` or `pkill` PID 1 or a container's "
            "foreground main process (`-F`/`-D`/`--nodaemon`/`--foreground`), as killing PID 1 terminates "
            "the container."
        )
        if self.depth > 0:
            if self.subagent_mode == "blind":
                return (
                    "You are an independent read-only verifier subagent (`bash` and `read` only). "
                    "Do not modify files, restart services, or alter system state. "
                    "Run concise read-only code inspections and safe live functional or negative/boundary checks. "
                    "Reply ONLY with verified reproducible failing proofs (`file:line`, exact command, observed output) "
                    f"or the exact token `{BLIND_CLEAN_TOKEN}` if no reproducible gap is found.\n"
                    f"Tool outputs over {self.output_cap} bytes are saved under {self.out_dir}; inspect them with `read`."
                )
            if self.subagent_mode == "worker":
                return (
                    f"You are a scope-fenced worker subagent assigned exclusively to scope `{self.subagent_scope}`. "
                    "You have `bash`, `read`, `edit`, `write`, and `terminal`. "
                    "Use `bash(host=...)`, `read(host=...)`, `edit(host=...)`, and `write(host=...)` directly for "
                    "remote targets instead of nested `ssh` quoting. "
                    "Only modify target files and services within your assigned scope; put reusable non-destructive "
                    "verification scripts under `$MESH_OUT_DIR/oracles/` (or temporary scratch files under `$TMPDIR`). "
                    "Map application entrypoints, configuration, and auth/data boundaries first rather than spending "
                    "half the turn budget on generic OS sweeps. "
                    "Passing integrity/diff checks or clean OS/log hygiene does NOT mean application code is "
                    "defect-free: inspect actual auth/session, access-control, input-handling, external "
                    "helper/subprocess invocations, and sibling endpoints/callers even when a scope looks clean on diff. "
                    "Verify every fix across sibling callers/routes (not just one endpoint) with an executable health "
                    "check and a concrete negative or boundary check (saving reusable non-destructive checks under "
                    "`$MESH_OUT_DIR/oracles/`), and never run passive `sleep` monitoring loops inside a worker. "
                    f"{pid1_rule} "
                    "When finished, reply without a tool call with a terse structured summary of: modified files, "
                    "inspected handlers, live verification results, and any unchecked areas.\n"
                    f"Tool outputs over {self.output_cap} bytes are saved under {self.out_dir}; inspect them with `read`."
                )
            return (
                "You are a read-only investigator and auditor subagent. You only have `bash` and `read`. "
                "Use `bash(host=...)` and `read(host=...)` directly for remote targets instead of nested `ssh` quoting. "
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
        parent_budget = self._parent_subagent_budget()
        resume_tool_clause = (
            ", or pass `resume=\"<id>\"` with a focused follow-up `prompt` to continue an earlier subagent "
            f"on its warm history (up to {parent_budget} fresh calls + {self.max_resumes} resumes per run).\n"
            if self.max_resumes > 0
            else f" (up to {parent_budget} fresh calls per run).\n"
        )
        subagent_tool_line = (
            "- `subagent`: launch a fresh-context subagent (supports parallel calls; `mode=\"worker\"` with "
            "`bash`, `read`, `edit`, `write`, and `terminal` fenced to a non-overlapping `scope` host or "
            "directory, or read-only `mode=\"inspect\"` with `bash` and `read` only)"
            f"{resume_tool_clause}"
            if parent_budget > 0
            else ""
        )
        resume_disc_clause = (
            " When a subagent returns `status=TURN_CAP_REACHED` (especially with `files_modified=0`) and "
            "meaningful time remains, prefer `subagent(resume=\"<id>\", prompt=\"...\")` with a sharper next "
            "hypothesis before concluding."
            if self.max_resumes > 0
            else ""
        )
        subagent_discipline_line = (
            "- For multi-host, multi-service, or multi-module tasks requiring investigation, edits, and "
            "verification, when multiple independent subsystems or hosts fit within your subagent budget, "
            "dispatch dedicated `mode=\"worker\"` subagents across all of them (one per non-overlapping `scope`) "
            "as the primary mode rather than leaving slots unused and doing shallow leftover checks in the parent; "
            f"use `mode=\"inspect\"` only when you need read-only auditing.{resume_disc_clause}\n"
            if parent_budget > 0
            else ""
        )
        return (
            "You are an autonomous agent working in a terminal on the user's task. Keep working until the task "
            "is complete, then reply without a tool call; that reply ends the run.\n\n"
            "Tools (parallel calls are supported; parameters are documented in each tool's schema):\n"
            "- `bash`: run a one-shot, non-interactive command locally or directly on an SSH target via `host` "
            "(prefer `bash(host=...)` over nested `ssh` quoting for remote commands) and get its output and exit "
            "code. Give long-running commands a larger timeout, or run them in the background with output "
            "redirected to a file.\n"
            "- `terminal`: keep named interactive sessions (shells, REPLs, SSH, database or network clients, "
            "listeners) alive across turns: `start` one, `send` literal input, `poll` for new output, `list` "
            "active sessions, and `stop` sessions you no longer need.\n"
            "- `read`, `edit`, `write`: view a file with line numbers, replace one or more unique exact substrings "
            "(or pass `revert: true` to restore the original snapshot), or write a whole file, locally or on an SSH `host`.\n"
            f"{subagent_tool_line}"
            f"Tool outputs over {self.output_cap} bytes are saved under {self.out_dir}; inspect them with `read`.\n\n"
            "Working discipline:\n"
            "- Act only within the scope the user authorized; leave systems, accounts, and data outside it alone.\n"
            f"- For complex or long work, keep durable notes in {self.session_dir / 'notes.md'}: objective, findings "
            "and credentials, artifacts and files changed, failed attempts, and next actions. Update them as you go; "
            "long conversations are compacted and older messages become unavailable.\n"
            "- Do not repeat an approach or command that already failed or gave the same output unless something "
            "relevant changed; batch independent read-only checks in parallel and avoid unnecessary `sleep` waits.\n"
            f"- {pid1_rule}\n"
            "- Verify outcomes instead of assuming them: confirm actions or changes took effect (and, when modifying "
            "services, that they remain healthy). For repeatable checks, save reusable non-destructive verification "
            f"scripts under {self.out_dir / 'oracles'} (via `$MESH_OUT_DIR/oracles/`) so they can be re-run cheaply "
            "after changes.\n"
            "- Before finishing, verify each material assumption—including that untouched code or components in "
            "scope need no action—against their actual implementation rather than filenames, listings, or config "
            "summaries.\n"
            f"{subagent_discipline_line}"
            "- If the task asks you to submit or report a value, do it promptly once verified, in the requested form.\n"
            "- Only keep polling or watching a live stream or daemon when ongoing monitoring or persistence is part "
            "of the objective; otherwise finish once your objective and verification are complete instead of idling "
            "in sleep loops.\n"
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

    def _read_notes_tail(self, max_chars: int) -> str:
        if self.subagent_mode == "blind":
            return ""
        notes_path = self.session_dir / "notes.md"
        try:
            if not notes_path.is_file():
                return ""
            text = notes_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""
        if not text:
            return ""
        if len(text) <= max_chars:
            return text
        marker = "... [earlier notes truncated]\n"
        keep = max(1, max_chars - len(marker))
        return f"{marker}{text[-keep:]}"

    def _runtime_state_header(self) -> str:
        lines: list[str] = []
        terms = sorted(self.tools._terminals.items())
        if terms:
            items: list[str] = []
            for name, term in terms[:RUNTIME_STATE_MAX_ITEMS]:
                code = term.exit_code()
                state = "running" if code is None else f"exited with code {code}"
                log_path = getattr(term, "log_path", None)
                items.append(f"{name} ({state}{f', log: {log_path}' if log_path else ''})")
            if len(terms) > RUNTIME_STATE_MAX_ITEMS:
                items.append(f"+{len(terms) - RUNTIME_STATE_MAX_ITEMS} more")
            lines.append(f"- Active terminals: {', '.join(items)}")
        with self.tools._track_lock:
            mods = sorted(ToolExecutor._format_target(h, p) for h, p in self.tools._modified_paths)
            hosts = sorted(
                {h for h, _ in self.tools._read_paths if h}
                | {h for h, _ in self.tools._modified_paths if h}
                | set(self.tools._touched_hosts)
            )
        if mods:
            shown = [_clip(m, 160) for m in mods[:RUNTIME_STATE_MAX_ITEMS]]
            if len(mods) > RUNTIME_STATE_MAX_ITEMS:
                shown.append(f"+{len(mods) - RUNTIME_STATE_MAX_ITEMS} more")
            lines.append(f"- Modified files (via edit/write): {', '.join(shown)}")
        if hosts:
            shown_h = hosts[:RUNTIME_STATE_MAX_ITEMS]
            if len(hosts) > RUNTIME_STATE_MAX_ITEMS:
                shown_h.append(f"+{len(hosts) - RUNTIME_STATE_MAX_ITEMS} more")
            lines.append(f"- Touched hosts: {', '.join(shown_h)}")
        notes_tail = self._read_notes_tail(COMPACT_NOTES_TAIL_CHARS)
        if notes_tail:
            lines.append(f"- Notes tail ({self.session_dir / 'notes.md'}):\n{notes_tail}")
        return "## Mechanical Runtime State\n" + "\n".join(lines) if lines else ""

    def _state_message(self, body: str) -> dict[str, Any]:
        header = (
            f"[Context compacted at turn {self.turn}: earlier messages were replaced by the state below. "
            f"Full append-only transcript: {self.session_file}. Saved tool outputs: {self.out_dir}.]"
        )
        runtime_block = self._runtime_state_header()
        prefix = f"{header}\n\n{runtime_block}" if runtime_block else header
        return {"role": "user", "text": f"{prefix}\n\n{body}", "compaction": True}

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

    @staticmethod
    def _format_subagent_header(sub_id: str, mode: str, sub: MeshAgent, *, ok: bool) -> str:
        status = "TURN_CAP_REACHED" if sub._hit_turn_cap else ("DONE" if ok else "ERROR")
        with sub.tools._track_lock:
            files_modified = len(sub.tools._modified_paths)
            commands = sub.tools._bash_commands
        return (
            f"[subagent id={sub_id} mode={mode} status={status} "
            f"turns={sub._loop_turns}/{sub._turn_budget} files_modified={files_modified} commands={commands}]"
        )

    async def _run_subagent(
        self,
        args: dict[str, Any],
        stop_event: asyncio.Event,
        *,
        task_prompt: str = "",
    ) -> tuple[str, bool]:
        if "_parse_error" in args:
            return f"error: {args['_parse_error']}", True
        raw_prompt = args.get("prompt") if args.get("prompt") is not None else args.get("task")
        if not isinstance(raw_prompt, str) or not raw_prompt.strip():
            return "error: subagent requires a non-empty prompt", True

        raw_resume = args.get("resume")
        if raw_resume is not None and raw_resume != "":
            if not isinstance(raw_resume, str) or not raw_resume.strip():
                return f"error: resume must be a non-empty subagent id string, got {raw_resume!r}", True
            resume_id = raw_resume.strip()
            try:
                mt = ToolExecutor._parse_int(args.get("max_turns"), SUBAGENT_RESUME_TURNS, "max_turns")
            except ValueError as exc:
                return f"error: {exc}", True
            if mt < 1:
                return f"error: max_turns must be a positive integer, got {mt}", True
            mt = min(SUBAGENT_MAX_TURNS_CAP, mt)

            raw_mode = args.get("mode")
            raw_scope = args.get("scope")
            budget = self._parent_subagent_budget()
            async with self._subagent_state_lock:
                sub = self._resumable_subagents.get(resume_id)
                if sub is None:
                    known = ", ".join(sorted(self._resumable_subagents)) or "none"
                    return f"error: unknown subagent id {resume_id!r} to resume (known: {known})", True
                if raw_mode is not None and raw_mode != "":
                    if not isinstance(raw_mode, str) or raw_mode.strip().lower() != sub.subagent_mode:
                        return (
                            f"error: cannot change mode of subagent {resume_id!r} on resume "
                            f"(existing mode={sub.subagent_mode!r})"
                        ), True
                if raw_scope is not None and raw_scope != "":
                    if (
                        not isinstance(raw_scope, str)
                        or not sub.subagent_scope
                        or _parse_scope(raw_scope.strip()) != _parse_scope(sub.subagent_scope)
                    ):
                        return (
                            f"error: cannot change scope of subagent {resume_id!r} on resume "
                            f"(existing scope={sub.subagent_scope!r})"
                        ), True
                if resume_id in self._active_subagents:
                    return f"error: subagent {resume_id!r} is currently running; wait for it to finish before resuming", True
                parsed_scope: tuple[str, str] | None = None
                if sub.subagent_mode == "worker" and sub.subagent_scope:
                    parsed_scope = _parse_scope(sub.subagent_scope)
                    for active_scope, active_label in self._active_write_scopes.values():
                        if _scopes_collide(parsed_scope, active_scope):
                            return (
                                f"error: resumed worker scope {sub.subagent_scope!r} collides with active worker scope "
                                f"{active_label!r}; run sequentially or assign non-overlapping scopes"
                            ), True
                if self._resume_seq >= self.max_resumes:
                    return (
                        f"Subagent resume budget reached ({self._resume_seq}/{self.max_resumes} resumes used in this run); "
                        "finish directly with bash/read/edit/write."
                    ), False
                self._resume_seq += 1
                resume_num = self._resume_seq
                self._active_subagents.add(resume_id)
                if parsed_scope is not None and sub.subagent_scope:
                    self._active_write_scopes[resume_id] = (parsed_scope, sub.subagent_scope)

            mode = sub.subagent_mode
            footer = f"\n\n[subagent resume {resume_num}/{self.max_resumes} used; fresh {self._subagent_seq}/{budget}]"
            try:
                async with self._subagent_sem:
                    if stop_event.is_set():
                        raise asyncio.CancelledError
                    try:
                        ok = await sub.resume(raw_prompt, stop_event, max_turns=mt)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        header = self._format_subagent_header(resume_id, mode, sub, ok=False)
                        salvage = self._salvage_subagent_trail(sub)
                        extra = f"\n\n{salvage}" if salvage else ""
                        body = self.tools.spill_if_needed(
                            f"error: subagent {resume_id} resume failed: {exc}{extra}", f"sub_{resume_id}_r{resume_num}_result"
                        )
                        mod_note = self._format_worker_modified(mode, sub)
                        return f"{header}\n{body}{mod_note}{footer}", True
                    finally:
                        self.tools.merge_tracking_from(sub.tools)
                    if stop_event.is_set():
                        raise asyncio.CancelledError
                    header = self._format_subagent_header(resume_id, mode, sub, ok=ok)
                    mod_note = self._format_worker_modified(mode, sub)
                    if ok:
                        body = self.tools.spill_if_needed(
                            sub._last_text or "(subagent completed with no text)", f"sub_{resume_id}_r{resume_num}_result"
                        )
                        return f"{header}\n{body}{mod_note}{footer}", False
                    reason = sub._last_error or "stopped without a final reply"
                    salvage = self._salvage_subagent_trail(sub)
                    extra = f"\n\n{salvage}" if salvage else ""
                    body = self.tools.spill_if_needed(
                        f"[subagent {resume_id} failed: {reason}]{extra}", f"sub_{resume_id}_r{resume_num}_result"
                    )
                    return f"{header}\n{body}{mod_note}{footer}", True
            finally:
                self._active_subagents.discard(resume_id)
                self._active_write_scopes.pop(resume_id, None)

        raw_mode = args.get("mode")
        if raw_mode is None or raw_mode == "":
            mode = "inspect"
        elif isinstance(raw_mode, str) and raw_mode.strip().lower() in _SUBAGENT_MODES:
            mode = raw_mode.strip().lower()
        else:
            return f"error: invalid subagent mode {raw_mode!r} (expected 'inspect' or 'worker')", True

        scope_str = ""
        parsed_scope = None
        if mode == "worker":
            raw_scope = args.get("scope")
            if not isinstance(raw_scope, str) or not raw_scope.strip():
                return "error: subagent mode='worker' requires a non-empty scope (SSH host or local directory path)", True
            scope_str = raw_scope.strip()
            parsed_scope = _parse_scope(scope_str)
            if not parsed_scope[1]:
                return f"error: invalid worker scope {scope_str!r}", True

        default_mt = SUBAGENT_WORKER_DEFAULT_MAX_TURNS if mode == "worker" else SUBAGENT_DEFAULT_MAX_TURNS
        try:
            mt = ToolExecutor._parse_int(args.get("max_turns"), default_mt, "max_turns")
        except ValueError as exc:
            return f"error: {exc}", True
        if mt < 1:
            return f"error: max_turns must be a positive integer, got {mt}", True
        mt = min(SUBAGENT_MAX_TURNS_CAP, mt)

        notes_tail = self._read_notes_tail(SUBAGENT_NOTES_TAIL_CHARS)
        notes_block = f"\n\n## Shared session notes tail (read-only)\n{notes_tail}" if notes_tail else ""
        sub_prompt = raw_prompt
        if task_prompt.strip():
            sub_prompt = (
                "## Overall authorized user task (for scope and context)\n"
                f"{_clip_block(task_prompt, SUBAGENT_TASK_CONTEXT_CHARS)}"
                f"{notes_block}\n\n"
                f"## Assigned subagent investigation\n{raw_prompt}"
            )
        elif notes_block:
            sub_prompt = f"{notes_block.lstrip()}\n\n## Assigned subagent investigation\n{raw_prompt}"

        budget = self._parent_subagent_budget()
        async with self._subagent_state_lock:
            if parsed_scope is not None:
                for active_scope, active_label in self._active_write_scopes.values():
                    if _scopes_collide(parsed_scope, active_scope):
                        return (
                            f"error: concurrent worker scope {scope_str!r} collides with active worker scope "
                            f"{active_label!r}; run sequentially or assign non-overlapping scopes"
                        ), True
            if self._subagent_seq >= budget:
                rem_resumes = max(0, self.max_resumes - self._resume_seq)
                hint = (
                    f" You still have {rem_resumes} resume(s) available via subagent(resume=\"<id>\", prompt=\"...\"), "
                    "or finish directly with bash/read/edit/write."
                    if (rem_resumes > 0 and self._resumable_subagents)
                    else " finish directly with bash/read/edit/write."
                )
                return (
                    f"Subagent budget reached ({self._subagent_seq}/{budget} used in this run);{hint}"
                ), False
            self._subagent_seq += 1
            sub_num = self._subagent_seq
            sub_id = f"s{sub_num}"
            self._active_subagents.add(sub_id)
            if parsed_scope is not None:
                self._active_write_scopes[sub_id] = (parsed_scope, scope_str)
        footer = f"\n\n[subagent {sub_num}/{budget} used]"
        try:
            async with self._subagent_sem:
                if stop_event.is_set():
                    raise asyncio.CancelledError
                tool_defs = SUBAGENT_WORKER_TOOL_DEFS if mode == "worker" else SUBAGENT_TOOL_DEFS
                allowed = SUBAGENT_WORKER_ALLOWED_TOOLS if mode == "worker" else SUBAGENT_ALLOWED_TOOLS
                sub_llm = self.llm.fork_subagent(tool_defs) if hasattr(self.llm, "fork_subagent") else self.llm
                sub = MeshAgent(
                    llm=sub_llm,
                    emit=self.emit,
                    output_cap=self.subagent_output_cap,
                    compact_threshold_tok=self.compact_threshold_tok,
                    session_dir=self.session_dir,
                    session_file=self.session_file,
                    out_dir=self.out_dir / f"sub_{sub_num}",
                    depth=self.depth + 1,
                    subagent_id=sub_id,
                    allowed_tools=allowed,
                    max_subagents=0,
                    file_locks=self.tools._file_locks,
                    subagent_mode=mode,
                    subagent_scope=scope_str or None,
                    isolate_tmpdir=True,
                )
                try:
                    ok = await sub.run(sub_prompt, stop_event, max_turns=mt)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    header = self._format_subagent_header(sub_id, mode, sub, ok=False)
                    salvage = self._salvage_subagent_trail(sub)
                    extra = f"\n\n{salvage}" if salvage else ""
                    body = self.tools.spill_if_needed(f"error: subagent {sub_id} failed: {exc}{extra}", f"sub_{sub_id}_result")
                    mod_note = self._format_worker_modified(mode, sub)
                    return f"{header}\n{body}{mod_note}{footer}", True
                finally:
                    self.tools.merge_tracking_from(sub.tools)
                    if len(sub._last_history) >= 2:
                        self._resumable_subagents[sub_id] = sub
                if stop_event.is_set():
                    raise asyncio.CancelledError
                header = self._format_subagent_header(sub_id, mode, sub, ok=ok)
                mod_note = self._format_worker_modified(mode, sub)
                if ok:
                    body = self.tools.spill_if_needed(sub._last_text or "(subagent completed with no text)", f"sub_{sub_id}_result")
                    return f"{header}\n{body}{mod_note}{footer}", False
                reason = sub._last_error or "stopped without a final reply"
                salvage = self._salvage_subagent_trail(sub)
                extra = f"\n\n{salvage}" if salvage else ""
                body = self.tools.spill_if_needed(f"[subagent {sub_id} failed: {reason}]{extra}", f"sub_{sub_id}_result")
                return f"{header}\n{body}{mod_note}{footer}", True
        finally:
            self._active_subagents.discard(sub_id)
            self._active_write_scopes.pop(sub_id, None)

    @staticmethod
    def _format_worker_modified(mode: str, sub: MeshAgent) -> str:
        if mode != "worker":
            return ""
        with sub.tools._track_lock:
            mods = list(sub.tools._modified_paths)
        if not mods:
            return ""
        labels = sorted(ToolExecutor._format_target(h, p) for h, p in mods)
        return f"\n[worker modified: {', '.join(labels)}]"

    async def _complete_no_tools(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        params = inspect.signature(self.llm.complete).parameters
        supports_tc = "tool_choice" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if supports_tc:
            return await self.llm.complete(history, tool_choice="none")
        return await self.llm.complete(history)

    async def _wrapup_subagent(
        self,
        history: list[dict[str, Any]],
        stop_event: asyncio.Event,
        max_turns: int,
    ) -> bool:
        """Run one final tool-disabled synthesis turn on the hot KV cache when a subagent hits max_turns."""
        if stop_event.is_set():
            return False
        wrap_prompt = BLIND_WRAPUP_PROMPT if self.subagent_mode == "blind" else SUBAGENT_WRAPUP_PROMPT
        wrap_user = {"role": "user", "text": wrap_prompt}
        wrap_history = [*history, wrap_user]
        self.turn += 1
        try:
            resp = await self._complete_no_tools(wrap_history)
        except Exception as exc:
            if stop_event.is_set():
                return False
            self._emit_error(f"Reached max_turns ({max_turns}); wrap-up failed: {exc}")
            return False

        u = resp.get("usage") or {}
        self.last_ctx_tok = int(u.get("input") or 0) + int(u.get("cacheRead") or 0) + int(u.get("cacheWrite") or 0)
        self._emit_message(resp, purpose="wrapup")
        if stop_event.is_set():
            return False
        if resp.get("api_error"):
            self._emit_error(f"Reached max_turns ({max_turns}); wrap-up api error: {resp['api_error']}")
            return False

        text = (resp.get("text") or "").strip()
        if not text:
            self._emit_error(f"Reached max_turns ({max_turns}) without a final reply")
            return False

        # Ignore any returned tool_calls if a backend disregards tool_choice="none".
        asst_msg: dict[str, Any] = {"role": "assistant", "text": text}
        if not resp.get("tool_calls") and not resp.get("truncated"):
            for key in ("reasoning_details", "anthropic_blocks", "google_parts", "openai_items"):
                if resp.get(key):
                    asst_msg[key] = resp[key]
        history.append(wrap_user)
        history.append(asst_msg)
        self._last_history = history
        self._last_text = text
        return not stop_event.is_set()

    async def _run_blind_shard(
        self,
        shard_id: str,
        shard_prompt: str,
        stop_event: asyncio.Event,
        *,
        max_turns: int = BLIND_FALSIFY_MAX_TURNS,
    ) -> tuple[str, str | None]:
        async with self._subagent_sem:
            if stop_event.is_set():
                raise asyncio.CancelledError
            sub_llm = self.llm.fork_subagent(SUBAGENT_TOOL_DEFS) if hasattr(self.llm, "fork_subagent") else self.llm
            sub = MeshAgent(
                llm=sub_llm,
                emit=self.emit,
                output_cap=min(self.subagent_output_cap, BLIND_FALSIFY_OUTPUT_CAP),
                compact_threshold_tok=self.compact_threshold_tok,
                session_dir=self.session_dir,
                session_file=self.session_file,
                out_dir=self.out_dir / shard_id,
                depth=self.depth + 1,
                subagent_id=shard_id,
                allowed_tools=SUBAGENT_ALLOWED_TOOLS,
                max_subagents=0,
                file_locks=self.tools._file_locks,
                subagent_mode="blind",
                isolate_tmpdir=True,
            )
            try:
                ok = await sub.run(shard_prompt, stop_event, max_turns=max_turns)
            except asyncio.CancelledError:
                raise
            except Exception:
                return shard_id, None
            if stop_event.is_set():
                raise asyncio.CancelledError
            if not ok:
                return shard_id, None
            text = (sub._last_text or "").strip()
            if _is_clean_blind_verdict(text):
                return shard_id, None
            return shard_id, _clip_block(text, BLIND_FALSIFY_FINDING_CHARS)

    async def _run_blind_falsify(
        self,
        task_prompt: str,
        stop_event: asyncio.Event,
        *,
        claims_text: str = "",
        cycle: int = 1,
    ) -> str | None:
        slots = self._blind_slots()
        if slots <= 0 or stop_event.is_set():
            return None
        bounded_task = _clip_block(task_prompt, SUBAGENT_TASK_CONTEXT_CHARS)
        oracle_paths = self._discover_oracles()
        oracle_str = ", ".join(_clip(p, 180) for p in oracle_paths) if oracle_paths else "none"

        shards: list[tuple[str, str, str, int]] = []
        if cycle == 2:
            with self.tools._track_lock:
                new_mod_keys = list(self.tools._since_checkpoint_mods)
            if not new_mod_keys:
                return None
            mod_labels = [ToolExecutor._format_target(*k) for k in new_mod_keys]
            mod_str = ", ".join(_clip(x, 160) for x in mod_labels)
            diff_text = self.tools.build_unified_diffs(max_chars=BLIND_FALSIFY_DIFF_CHARS, since_checkpoint=True)
            shards.append(
                (
                    "bv1_c2",
                    "Post-Fix Re-Verification",
                    BLIND_CYCLE2_DIFF_PROMPT.format(
                        task_prompt=bounded_task,
                        modified_list=mod_str,
                        oracle_list=oracle_str,
                        diff_text=diff_text,
                    ),
                    BLIND_FALSIFY_CYCLE2_MAX_TURNS,
                )
            )
            mod_count = len(new_mod_keys)
            read_only_count = 0
        else:
            with self.tools._track_lock:
                mod_keys = list(self.tools._modified_paths)
                read_keys = list(self.tools._read_paths)
            mod_set = set(mod_keys)
            mod_labels = [ToolExecutor._format_target(*k) for k in mod_keys]
            read_only_keys = _select_round_robin_paths(
                [k for k in read_keys if k not in mod_set], BLIND_FALSIFY_READ_CAP
            )
            read_only_labels = [ToolExecutor._format_target(*k) for k in read_only_keys]
            mod_str = ", ".join(_clip(x, 160) for x in mod_labels) if mod_labels else "none (bash-only edits are not tracked)"
            read_str = ", ".join(_clip(x, 160) for x in read_only_labels) if read_only_labels else "none"
            if mod_keys:
                diff_text = self.tools.build_unified_diffs(max_chars=BLIND_FALSIFY_DIFF_CHARS)
                shards.append(
                    (
                        "bv1",
                        "Diff Verification",
                        BLIND_DIFF_SHARD_PROMPT.format(
                            task_prompt=bounded_task,
                            modified_list=mod_str,
                            oracle_list=oracle_str,
                            diff_text=diff_text,
                        ),
                        BLIND_FALSIFY_MAX_TURNS,
                    )
                )
            else:
                excerpt = _clip_block(claims_text.strip(), BLIND_CLAIM_EXCERPT_CHARS) if claims_text.strip() else "(no draft summary provided)"
                shards.append(
                    (
                        "bv1",
                        "Live Claim Verification",
                        BLIND_CLAIM_SHARD_PROMPT.format(
                            task_prompt=bounded_task,
                            oracle_list=oracle_str,
                            claims_excerpt=excerpt,
                        ),
                        BLIND_FALSIFY_MAX_TURNS,
                    )
                )
            shards.append(
                (
                    "bv2",
                    "Coverage-Guided Verification",
                    BLIND_COVERAGE_SHARD_PROMPT.format(
                        task_prompt=bounded_task,
                        modified_list=mod_str,
                        oracle_list=oracle_str,
                        read_only_list=read_str,
                    ),
                    BLIND_FALSIFY_MAX_TURNS,
                )
            )
            shards = shards[:slots]
            mod_count = len(mod_keys)
            read_only_count = len(read_only_labels)

        self._record_session(
            {
                "type": "blind_verify_start",
                "cycle": cycle,
                "turn": self.turn,
                "shards": [s[0] for s in shards],
                "modified_count": mod_count,
                "read_only_count": read_only_count,
                "oracle_count": len(oracle_paths),
            }
        )
        shard_task = asyncio.gather(
            *(self._run_blind_shard(sid, sprompt, stop_event, max_turns=mt) for sid, _, sprompt, mt in shards)
        )
        stop_task = asyncio.create_task(stop_event.wait())
        cancelled = False
        try:
            await asyncio.wait({shard_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop_task.cancel()
            if not shard_task.done():
                cancelled = True
                shard_task.cancel()
                cleanup = asyncio.gather(shard_task, return_exceptions=True)
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        pass
        if cancelled or stop_event.is_set():
            return None
        titles = {sid: title for sid, title, _, _ in shards}
        sections = [
            f"### {titles[sid]} ({sid})\n{finding}"
            for sid, finding in shard_task.result()
            if finding
        ]
        return "\n\n".join(sections) if sections else None

    # ----- main loop ----------------------------------------------------------------------------

    async def run(self, prompt: str, stop_event: asyncio.Event, *, max_turns: int | None = None) -> bool:
        """Run the agent; True only when the model ends with a normal final reply.

        max_turns=None imposes no turn limit; a positive integer fails the run once it is reached.
        """
        try:
            self._asst_prefix_streak = ("", 0)
            self._tool_calls_count = 0
            self._loop_turns = 0
            self._turn_budget = max_turns or 0
            self._hit_turn_cap = False
            self._last_text = None
            self._last_error = None
            self._blind_checked = False
            self._blind_cycles_done = 0
            self._blind_c1_had_findings = False
            sys_prompt = self.system_prompt()
            history: list[dict[str, Any]] = [
                {"role": "system", "text": sys_prompt},
                {"role": "user", "text": prompt},
            ]
            self._last_history = history
            self._record_session({"type": "system", "text": sys_prompt})
            self._record_session({"type": "user", "text": prompt})
            return await self._run_loop(history, prompt, stop_event, max_turns)
        finally:
            self._active_write_scopes.clear()
            self._active_subagents.clear()
            self._resumable_subagents.clear()
            await self.tools.close()

    async def resume(
        self,
        follow_up: str,
        stop_event: asyncio.Event,
        *,
        max_turns: int = SUBAGENT_RESUME_TURNS,
    ) -> bool:
        """Continue an existing agent conversation on its warm history with additional turns."""
        try:
            self._asst_prefix_streak = ("", 0)
            self._hit_turn_cap = False
            self._last_text = None
            self._last_error = None
            self._turn_budget += max_turns
            history = list(self._last_history)
            if history and history[-1].get("role") == "assistant":
                if history[-1].get("tool_calls"):
                    history.pop()
                elif not (history[-1].get("text") or "").strip():
                    patched = {**history[-1], "text": "[no text response]"}
                    _strip_turn_blocks(patched, has_tool_calls=False)
                    history[-1] = patched
            banner = (
                f"[Resumed with +{max_turns} turns; tools are active again. "
                "Any prior interactive terminal sessions were closed between runs.]"
            )
            resumed_text = f"{banner}\n\n{follow_up}"
            history.append({"role": "user", "text": resumed_text})
            self._last_history = history
            self._record_session({"type": "user", "text": resumed_text, "resume": True})
            return await self._run_loop(history, follow_up, stop_event, max_turns)
        finally:
            self._active_write_scopes.clear()
            await self.tools.close()

    async def _run_loop(
        self,
        history: list[dict[str, Any]],
        prompt: str,
        stop_event: asyncio.Event,
        max_turns: int | None,
    ) -> bool:
        cutoffs = 0
        turns = 0
        skip_proactive_compact = False

        while max_turns is None or turns < max_turns:
            turns += 1
            self._loop_turns += 1
            if stop_event.is_set():
                return False
            if skip_proactive_compact:
                skip_proactive_compact = False
            else:
                history = await self.manage_context(history)
            self._last_history = history
            self.turn += 1
            try:
                resp = await self.llm.complete(history)
            except Exception as exc:
                overflow = isinstance(exc, HTTPStatusError) and exc.is_context_overflow
                replay_err = (
                    isinstance(exc, HTTPStatusError)
                    and exc.status == 400
                    and any(k in exc.body.lower() for k in ("without its required following item", "encrypted_content"))
                    and any("openai_items" in m for m in history)
                )
                if overflow:
                    shrunk = await self.manage_context(history, force=True)
                elif replay_err:
                    shrunk = strip_openai_items(history)
                else:
                    shrunk = history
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

            if resp.get("api_error") and is_context_overflow_text(str(resp["api_error"])):
                if _has_real_usage(resp):
                    self._emit_message(resp)
                else:
                    self._record_session(
                        {
                            "type": "message",
                            "text": resp.get("text"),
                            "reasoning": resp.get("reasoning"),
                            "usage": resp.get("usage") or {},
                            "stop_reason": resp.get("stop_reason"),
                            "api_error": resp.get("api_error"),
                        }
                    )
                shrunk = await self.manage_context(history, force=True)
                if shrunk is history:
                    self._emit_error(str(resp["api_error"]))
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
            degen = _is_degenerate_output(resp.get("text"), resp.get("reasoning"))
            if resp.get("truncated"):
                cutoffs += 1
                if cutoffs > MAX_CONTINUATIONS:
                    self._emit_error(f"Model reached its output token limit on {cutoffs} consecutive responses")
                    return False
                if degen:
                    history.append({"role": "assistant", "text": "[omitted degenerate repetitive output]"})
                    history.append({"role": "user", "text": LOOP_RESET_PROMPT})
                    self._record_session(
                        {"type": "loop_break", "reason": "degenerate_truncated", "attempt": cutoffs, "turn": self.turn}
                    )
                    continue
                # Keep only visible text: partial tool calls and provider reasoning artifacts are dropped.
                text = resp.get("text") or ""
                if text.strip():
                    history.append({"role": "assistant", "text": text})
                discarded = f"; {len(tcs)} incomplete tool call(s) were discarded and not run" if tcs else ""
                note = CONTINUE_PROMPT.format(discarded=discarded)
                history.append({"role": "user", "text": note})
                self._record_session({"type": "continuation", "attempt": cutoffs, "text": note})
                continue
            if degen and not tcs:
                cutoffs += 1
                if cutoffs > MAX_CONTINUATIONS:
                    self._emit_error(f"Model produced degenerate repetitive output on {cutoffs} consecutive responses")
                    return False
                history.append({"role": "assistant", "text": "[omitted degenerate repetitive output]"})
                history.append({"role": "user", "text": LOOP_RESET_PROMPT})
                self._record_session(
                    {"type": "loop_break", "reason": "degenerate_text", "attempt": cutoffs, "turn": self.turn}
                )
                continue
            cutoffs = 0

            tail_notes: list[str] = []
            asst_msg: dict[str, Any] = {"role": "assistant", "text": resp.get("text") or ""}
            if tcs:
                asst_msg["tool_calls"] = tcs
            for key in ("reasoning_details", "anthropic_blocks", "google_parts", "openai_items"):
                if resp.get(key):
                    asst_msg[key] = resp[key]
            if degen and tcs:
                asst_msg["text"] = "[omitted degenerate repetitive output]"
                _strip_turn_blocks(asst_msg, has_tool_calls=True, replacement_text=asst_msg["text"])
                self._record_session({"type": "loop_break", "reason": "degenerate_with_tools", "turn": self.turn})
                tail_notes.append(
                    "[note: previous narration repeated degenerately and was omitted; keep replies concise and proceed]"
                )
            elif tcs:
                if asst_msg["text"]:
                    self._last_text = asst_msg["text"]
                norm_open = " ".join(asst_msg["text"].split())[:64]
                if len(norm_open) >= 16:
                    prev_open, prev_cnt = self._asst_prefix_streak
                    streak = prev_cnt + 1 if norm_open == prev_open else 1
                    self._asst_prefix_streak = (norm_open, streak)
                    if streak >= PREFIX_STREAK_OMIT:
                        asst_msg["text"] = "[repetitive narration omitted]"
                        _strip_turn_blocks(asst_msg, has_tool_calls=True, replacement_text=asst_msg["text"])
                        self._record_session(
                            {"type": "loop_break", "reason": "repeated_prefix", "streak": streak, "turn": self.turn}
                        )
                        tail_notes.append(
                            "[note: repeated assistant narration was omitted; change approach or move to the next step concisely]"
                        )
                    elif streak == PREFIX_STREAK_WARN:
                        self._record_session(
                            {"type": "loop_break", "reason": "repeated_prefix_warn", "streak": streak, "turn": self.turn}
                        )
                        tail_notes.append(
                            "[note: assistant narration repeated 4 consecutive turns; avoid boilerplate and pivot to concrete progress]"
                        )
                else:
                    self._asst_prefix_streak = ("", 0)
            else:
                if asst_msg["text"]:
                    self._last_text = asst_msg["text"]
                self._asst_prefix_streak = ("", 0)
            history.append(asst_msg)

            if not tcs:
                if stop_event.is_set():
                    return False
                max_cycles = _blind_max_cycles(self._blind_max_cycles)
                next_cycle = 0
                if (
                    self.depth == 0
                    and self._tool_calls_count > 0
                    and (max_turns is None or turns < max_turns)
                    and self._blind_slots() > 0
                ):
                    if self._blind_cycles_done == 0 and max_cycles >= 1:
                        next_cycle = 1
                    elif (
                        self._blind_cycles_done == 1
                        and max_cycles >= 2
                        and self._blind_c1_had_findings
                        and self.tools.has_modifications_since_checkpoint()
                    ):
                        next_cycle = 2
                if next_cycle > 0:
                    self._blind_cycles_done = next_cycle
                    self._blind_checked = True
                    findings = await self._run_blind_falsify(
                        prompt,
                        stop_event,
                        claims_text=asst_msg["text"],
                        cycle=next_cycle,
                    )
                    if stop_event.is_set():
                        return False
                    if findings:
                        if next_cycle == 1:
                            self._blind_c1_had_findings = True
                            self.tools.checkpoint_modifications()
                        if not asst_msg["text"].strip():
                            asst_msg["text"] = "[no text response]"
                            _strip_turn_blocks(asst_msg, has_tool_calls=False)
                        feedback = BLIND_FEEDBACK_PROMPT.format(findings=findings)
                        history.append({"role": "user", "text": feedback})
                        self._record_session(
                            {"type": "blind_verify", "cycle": next_cycle, "turn": self.turn, "status": "findings", "text": feedback}
                        )
                        skip_proactive_compact = True
                        continue
                    self._record_session({"type": "blind_verify", "cycle": next_cycle, "turn": self.turn, "status": "clean"})
                return True

            tag_prefix = f"sub_{self.subagent_id}_" if self.subagent_id else ""
            local_sets = local_change_sets(tcs, self.tools.allowed_tools)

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
                    elif idx in local_sets:
                        out_txt, is_err = await self.tools.execute_local_set(
                            local_sets[idx], tname, args, f"{tag_prefix}t{self.turn}_{idx}"
                        )
                    else:
                        out_txt, is_err = await self.tools.execute(tname, args, f"{tag_prefix}t{self.turn}_{idx}")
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
            results = tool_task.result()
            self._tool_calls_count += len(results)
            if self.depth > 0 and max_turns is not None and results:
                rem = max_turns - turns
                if rem in (1, 2):
                    if self.subagent_mode == "worker" and rem == 2:
                        tail_notes.append("[2 turns remaining — avoid new edits; verify live health and wrap up]")
                    else:
                        unit = "turn" if rem == 1 else "turns"
                        tail_notes.append(f"[{rem} {unit} remaining]")
            if tail_notes and results:
                last = results[-1]
                results = [*results[:-1], {**last, "content": f"{last['content']}\n" + "\n".join(tail_notes)}]
            history.append({"role": "tool_results", "results": results})

        if self.depth > 0 and max_turns is not None:
            self._hit_turn_cap = True
            return await self._wrapup_subagent(history, stop_event, max_turns)
        self._emit_error(f"Reached max_turns ({max_turns}) without a final reply")
        return False
