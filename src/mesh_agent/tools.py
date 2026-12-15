from __future__ import annotations

import ast
import asyncio
import base64
import codecs
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
from time import monotonic as _monotonic
from typing import Any, Callable
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname
import warnings

from .local_edits import Hunks, plan_edits
from .local_files import LocalChangeSet, LocalFiles, _Revision


_TERMINAL_ACTIONS = ("start", "send", "poll", "list", "stop")
_TERMINAL_BACKLOG = 256 * 1024  # reader pauses (kernel PTY buffer applies backpressure) beyond this
_TERMINAL_QUIET_S = 0.25  # output-free interval that ends a wait once non-echo output arrived
_TERMINAL_LOG_MAX_BYTES = 4 * 1024 * 1024  # per-session clean scrollback tee cap
_ANSI_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b[PX^_][^\x1b]*\x1b\\"
    r"|\x1b[@-Z\\-_]"
    r"|\x1b[()#%*+\-./][ -~]"
)
_BASH_MAX_BUFFER_BYTES = 16 * 1024 * 1024  # in-memory capture cap; excess is drained to EOF
_BASH_OUTPUT_CAP = 12288  # parent bash ingress cap (depth-1 stays 8KB via subagent_output_cap)
_BASH_DUP_HISTORY = 8
_READ_LINE_CAP = 2000
_EDIT_SNIPPET_CONTEXT = 2
_EDIT_SNIPPET_MAX_LINES = 30
_EDIT_SNIPPET_MAX_CHARS = 2400
_SUBAGENT_MODES = ("inspect", "worker")
_SNAPSHOT_FILE_CAP = 64 * 1024
_SNAPSHOT_TOTAL_CAP = 256 * 1024
_SYNTAX_CHECK_TIMEOUT_S = 0.2
_REMOTE_SYNTAX_MARKER = "__MESH_SYNTAX__:"
_SLEEP_CMD_RE = re.compile(r"(?:^|[\s;|&(])sleep\s+\d", re.IGNORECASE)
_LONG_SLEEP_MAX_S = 90.0
_SLEEP_DUR_RE = re.compile(r"^[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?([smhd])?$", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PID1_SAFE_SIGNALS = frozenset({"0", "1", "HUP", "SIGHUP", "USR1", "SIGUSR1", "USR2", "SIGUSR2"})
_KNOWN_SIGNAL_NAMES = frozenset(
    {
        "HUP", "INT", "QUIT", "ILL", "TRAP", "ABRT", "IOT", "BUS", "FPE", "KILL",
        "USR1", "SEGV", "USR2", "PIPE", "ALRM", "TERM", "STKFLT", "CHLD", "CLD",
        "CONT", "STOP", "TSTP", "TTIN", "TTOU", "URG", "XCPU", "XFSZ", "VTALRM",
        "PROF", "WINCH", "IO", "POLL", "PWR", "SYS",
    }
)
_PID_INT_RE = re.compile(r"^[+-]?\d+$")
_PKILL_DAEMON_OFF_RE = re.compile(r"\bdaemon\s+off\b", re.IGNORECASE)
_PKILL_LONG_FG_RE = re.compile(r"(?:^|[\s'\"\\])--(?:nodaemon|foreground)(?=$|[\s'\"\\=])")
_PKILL_SHORT_FG_RE = re.compile(r"(?:^|[\s'\"\\])-[FD](?=$|[\s'\"\\]|FOREGROUND\b)")
_NON_DAEMON_UTILS = frozenset(
    {"tail", "awk", "gawk", "mawk", "grep", "egrep", "fgrep", "rg", "curl", "ssh", "scp", "sftp", "less"}
)
_SHELL_KEYWORDS = frozenset({"if", "then", "elif", "else", "do", "while", "until", "time", "!", "{"})
_SSH_ARG_OPTS = frozenset({"-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L", "-l", "-m", "-O", "-o", "-p", "-Q", "-R", "-S", "-W", "-w"})
_SUDO_ARG_OPTS = frozenset({"-u", "-g", "-h", "-p", "-r", "-t", "-C", "-T", "-U", "-a", "--user", "--group", "--host", "--prompt", "--role", "--type", "--close-from", "--command-timeout"})
_RUNUSER_ARG_OPTS = frozenset({"-u", "-g", "-G", "-s", "-w", "-l", "--user", "--group", "--supp-group", "--shell", "--whitelist-environment", "--login"})
_PKILL_ARG_OPTS = frozenset({"-u", "-U", "-g", "-G", "-P", "-s", "-t", "-F", "-O", "--euid", "--uid", "--pgroup", "--group", "--parent", "--session", "--terminal", "--pidfile", "--older", "--ns", "--nslist"})


MESH_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": (
            "Execute a bash command locally or directly on an optional SSH host (prefer host= over nested ssh quoting) "
            "and return combined stdout/stderr and exit code. Set timeout_s (default 120, no upper limit) per command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command or script to execute."},
                "timeout_s": {"type": "integer", "description": "Command timeout in seconds (default 120, no upper limit)."},
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local execution."},
                "allow_pid1": {
                    "type": "boolean",
                    "description": "Set true only if intentionally sending a terminating signal to PID 1 or a foreground container daemon.",
                },
                "allow_long_sleep": {
                    "type": "boolean",
                    "description": "Set true only if a blocking foreground sleep >90s is strictly required (prefer background '>file 2>&1 &' or terminal).",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "read",
        "description": (
            "Read a text file with line numbers (default 200 lines from line 1). "
            "Optionally set host to read over SSH."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read."},
                "offset": {"type": "integer", "description": "1-based starting line number (default 1)."},
                "limit": {"type": "integer", "description": "Maximum number of lines to return (default 200, max 500)."},
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local filesystem."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit",
        "description": (
            "Atomically replace one unique exact substring (old_text/new_text) or multiple unique exact "
            "substrings (edits list) in a file while preserving ownership and permissions, or pass "
            "revert=true to restore the file's first-touch snapshot. Reports a non-blocking syntax warning "
            "when a native language parser detects an error. Optionally set host to edit over SSH."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to edit."},
                "old_text": {"type": "string", "description": "Exact unique substring to replace (single-hunk mode)."},
                "new_text": {"type": "string", "description": "Replacement text (single-hunk mode)."},
                "edits": {
                    "type": "array",
                    "description": "Optional list of {old_text, new_text} replacements applied atomically in order.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": {"type": "string", "description": "Exact unique substring to replace."},
                            "new_text": {"type": "string", "description": "Replacement text."},
                        },
                        "required": ["old_text", "new_text"],
                    },
                },
                "revert": {
                    "type": "boolean",
                    "description": "If true, restore the file to its first-touch snapshot from this run (omit old_text/new_text/edits).",
                },
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local filesystem."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write",
        "description": (
            "Atomically write a complete file while preserving existing ownership and permissions. "
            "Optionally set host to write over SSH."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write."},
                "content": {"type": "string", "description": "Full text content to write."},
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local filesystem."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "terminal",
        "description": (
            "Persistent interactive terminal sessions backed by a real PTY (POSIX only). "
            "start creates a named session running command (default bash); send writes literal input "
            "(UTF-8 by default; include a trailing newline yourself, or '\\x03' for Ctrl-C; set "
            "encoding='hex' for raw bytes); poll returns only new output; list shows active sessions, "
            "status, and log paths; stop kills the session's process group. Optional wait_for "
            "(substring or 're:<regex>') wakes as soon as matching output arrives; ANSI escape codes "
            "are stripped by default (raw=true preserves them) and full output is logged to out_dir. "
            "timeout_s is the maximum time to wait for output, not a process lifetime."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(_TERMINAL_ACTIONS), "description": "Operation to perform."},
                "session": {"type": "string", "description": "Caller-chosen nonempty session name (required unless action is list)."},
                "command": {"type": "string", "description": "For start: command to run (default bash)."},
                "input": {"type": "string", "description": "For send: literal text (UTF-8) or hex bytes (encoding='hex'); no newline is added."},
                "encoding": {"type": "string", "enum": ["utf-8", "hex"], "description": "For send: 'utf-8' (default) or 'hex' for raw binary bytes."},
                "wait_for": {"type": "string", "description": "Optional pattern for start/send/poll: substring or 're:<regex>' to wake on match."},
                "raw": {"type": "boolean", "description": "If true, preserve raw ANSI escape sequences instead of stripping them (default false)."},
                "timeout_s": {"type": "number", "description": "Maximum seconds to wait for output (default 1)."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "subagent",
        "description": (
            "Launch a fresh-context subagent (or resume a previous one). Calls block synchronously until "
            "completion: batch parallel subagent calls (or subagent + bash/terminal) in ONE turn, and list "
            "already-exhausted surfaces to skip. Use mode='inspect' (default, read-only bash/read, 35 turns) "
            "as the primary Wave-1 parallel discovery mode across independent hosts or subsystems so the parent "
            "can synthesize cross-host clues centrally. Use mode='worker' with a non-overlapping scope (SSH host "
            "or local directory; grants bash, read, edit, write, terminal; 35 turns) only for targeted multi-file "
            "implementation on an independent subsystem. Pass resume='<id>' with a focused follow-up prompt to "
            "continue an earlier subagent on its warm conversation history (+20 turns from a separate resume budget)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Self-contained task for a new subagent, or focused follow-up instruction when resuming.",
                },
                "resume": {
                    "type": "string",
                    "description": "Optional prior subagent id (e.g. 's1') to resume on its warm conversation history (+20 turns).",
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum turns for the subagent (default 35 for inspect/worker, 20 for resume; max 35).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(_SUBAGENT_MODES),
                    "description": "Execution mode: 'inspect' (default, read-only Wave-1 discovery) or 'worker' (scope-fenced multi-file edits/verify).",
                },
                "scope": {
                    "type": "string",
                    "description": "Required for mode='worker': non-overlapping SSH host or local directory path.",
                },
            },
            "required": ["prompt"],
        },
    },
]

SUBAGENT_ALLOWED_TOOLS: frozenset[str] = frozenset({"bash", "read"})
SUBAGENT_TOOL_DEFS: list[dict[str, Any]] = [t for t in MESH_TOOL_DEFS if t["name"] in SUBAGENT_ALLOWED_TOOLS]
SUBAGENT_WORKER_ALLOWED_TOOLS: frozenset[str] = frozenset({"bash", "read", "edit", "write", "terminal"})
SUBAGENT_WORKER_TOOL_DEFS: list[dict[str, Any]] = [t for t in MESH_TOOL_DEFS if t["name"] in SUBAGENT_WORKER_ALLOWED_TOOLS]


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text) if "\x1b" in text else text


_NO_FOLD_LINES = frozenset({"}", "};", "});", "]", "];", ")", ");", "end", "fi", "done", "esac"})


def _purify_bash_output(text: str) -> str:
    """Strip ANSI escapes, resolve carriage-return overwrites, and fold >=4 identical consecutive lines."""
    if not text:
        return ""
    clean = _strip_ansi(text).replace("\r\n", "\n")
    resolved: list[str] = []
    for line in clean.split("\n"):
        if "\r" in line:
            parts = [p for p in line.split("\r") if p]
            resolved.append(parts[-1] if parts else "")
        else:
            resolved.append(line)
    out: list[str] = []
    n = len(resolved)
    i = 0
    while i < n:
        j = i + 1
        while j < n and resolved[j] == resolved[i]:
            j += 1
        run_len = j - i
        stripped = resolved[i].strip()
        no_fold = (
            not stripped
            or stripped in _NO_FOLD_LINES
            or (stripped.startswith("</") and stripped.endswith(">"))
        )
        if run_len >= 4 and not no_fold:
            out.append(resolved[i])
            out.append(f"[repeated {run_len} times]")
        else:
            out.extend(resolved[i:j])
        i = j
    return "\n".join(out)


def _safe_session_name(session: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", session.strip()).strip("._-")[:48] or "session"
    if cleaned != session:
        suffix = hashlib.sha256(session.encode("utf-8", errors="replace")).hexdigest()[:6]
        return f"{cleaned}_{suffix}"
    return cleaned


def _compile_wait_for(raw: Any) -> tuple[Callable[[str], bool] | None, str | None]:
    if raw is None or raw == "":
        return None, None
    if not isinstance(raw, str):
        return None, f"error: wait_for must be a string, got {raw!r}"
    if raw.startswith("re:"):
        pattern = raw[3:]
        if not pattern:
            return None, "error: wait_for regex pattern must be non-empty"
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return None, f"error: invalid wait_for regex: {exc}"
        return lambda text: bool(rx.search(text)), None
    return lambda text: raw in text, None


def _non_echo_clean_text(pending: bytearray, sent_line: str) -> str:
    if not pending:
        return ""
    if sent_line and _is_echo_only(pending, sent_line):
        return ""
    text = _strip_ansi(bytes(pending).decode("utf-8", errors="replace"))
    if sent_line:
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        return norm[len(sent_line) :] if norm.startswith(sent_line) else norm
    return text


def _normalize_scope_host(host: str) -> str:
    s = host.strip()
    if "@" in s:
        s = s.rsplit("@", 1)[1]
    return s.lower()


def _posix_under(path_str: str, root_posix: str) -> bool:
    norm_p = posixpath.normpath(path_str)
    norm_r = posixpath.normpath(root_posix)
    if norm_r == "/":
        return norm_p.startswith("/")
    return norm_p == norm_r or norm_p.startswith(norm_r.rstrip("/") + "/")


def _split_host_dir(val: str) -> tuple[str, str]:
    host, rel = val.split(":/", 1)
    return host, "/" + rel


def _parse_scope(scope: str) -> tuple[str, str]:
    """Classify and normalize a worker scope as ('local', realpath), ('host', host), or ('host_dir', 'host:/dir')."""
    s = scope.strip()
    if not s:
        return "host", ""
    if "://" in s:
        try:
            parsed = urlsplit(s)
        except ValueError:
            return "host", ""
        scheme = parsed.scheme.lower()
        if scheme == "file":
            local_path = url2pathname(unquote(parsed.path))
            return ("local", os.path.realpath(local_path)) if local_path else ("local", "")
        if scheme in ("ssh", "http", "https"):
            try:
                host = (parsed.hostname or "").strip().lower()
            except ValueError:
                return "host", ""
            return "host", host
        return "host", ""
    if (
        s in (".", "..")
        or s.startswith(("/", "./", "../", "~", "\\"))
        or (len(s) >= 2 and s[1] == ":" and s[0].isalpha())
        or os.path.isabs(s)
    ):
        return "local", os.path.realpath(os.path.expanduser(s))
    if s.startswith("["):
        end = s.find("]")
        if end > 1:
            host = s[1:end].strip().lower()
            rest = s[end + 1 :]
            if not rest:
                return "host", host
            if rest.startswith(":"):
                rhs = rest[1:]
                if rhs.isdigit():
                    return "host", host
                if rhs.startswith("/"):
                    norm_dir = posixpath.normpath(rhs)
                    return ("host", host) if norm_dir == "/" else ("host_dir", f"{host}:{norm_dir}")
            return "host", ""
    if ":" in s and s.count(":") == 1:
        lhs, rhs = s.split(":", 1)
        host = _normalize_scope_host(lhs)
        if not host:
            return "host", ""
        if not rhs or rhs.isdigit():
            return "host", host
        if rhs.startswith("/"):
            norm_dir = posixpath.normpath(rhs)
            return ("host", host) if norm_dir == "/" else ("host_dir", f"{host}:{norm_dir}")
        return "host", ""
    if "/" in s or "\\" in s:
        return "local", os.path.realpath(s)
    return "host", _normalize_scope_host(s)


def _is_under_dir(path_str: str, root_real: str) -> bool:
    target_real = os.path.realpath(path_str)
    try:
        return os.path.commonpath([target_real, root_real]) == root_real
    except ValueError:
        return False


def _scopes_collide(a: tuple[str, str], b: tuple[str, str]) -> bool:
    if a[0] == "local" or b[0] == "local":
        if a[0] != b[0]:
            return False
        try:
            common = os.path.commonpath([a[1], b[1]])
        except ValueError:
            return False
        return common == a[1] or common == b[1]
    ha, da = (a[1], None) if a[0] == "host" else _split_host_dir(a[1])
    hb, db = (b[1], None) if b[0] == "host" else _split_host_dir(b[1])
    if ha != hb:
        return False
    if da is None or db is None:
        return True
    return _posix_under(da, db) or _posix_under(db, da)


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass


async def _pump(
    stream: asyncio.StreamReader | None,
    chunks: list[bytes],
    *,
    max_bytes: int = _BASH_MAX_BUFFER_BYTES,
    dropped: list[int] | None = None,
) -> None:
    if stream is None:
        return
    kept = 0
    while chunk := await stream.read(65536):
        if kept < max_bytes:
            room = max_bytes - kept
            if len(chunk) <= room:
                chunks.append(chunk)
                kept += len(chunk)
            else:
                chunks.append(chunk[:room])
                kept += room
                if dropped is not None:
                    dropped[0] += len(chunk) - room
        elif dropped is not None:
            dropped[0] += len(chunk)


def _is_echo_only(pending: bytearray, sent_line: str) -> bool:
    """Return True if buffered PTY bytes contain only a prefix/exact echo of sent_line."""
    if not sent_line or not pending:
        return False
    if len(pending) > len(sent_line.encode("utf-8")) * 2 + 4:
        return False
    norm = bytes(pending).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return sent_line.startswith(norm)


_BASH_REMOTE_CMD = "command -v bash >/dev/null 2>&1 && exec bash -s || exec sh -s"


def _extract_cmd_subst(script: str, start: int) -> tuple[str, int]:
    """Extract inner command from $(...) starting at the index of '('; returns (inner, next_idx)."""
    n = len(script)
    i = start + 1
    depth = 1
    in_sq = False
    in_dq = False
    while i < n and depth > 0:
        ch = script[i]
        if in_sq:
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_dq = False
            elif ch == "$" and i + 1 < n and script[i + 1] == "(":
                depth += 1
                i += 2
                continue
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'":
            in_sq = True
        elif ch == '"':
            in_dq = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return script[start + 1 : i], i + 1
        i += 1
    return script[start + 1 : n], n


def _iter_shell_commands_ex(script: str) -> tuple[list[tuple[list[str], bool]], list[tuple[str, bool]]]:
    """Split a bash script into (command_words, is_background) tuples and (subshell_script, is_background) tuples."""
    cmds: list[tuple[list[str], bool]] = []
    subshells: list[tuple[str, int]] = []
    cur_cmd: list[str] = []
    cur_tok: list[str] = []
    in_tok = False
    pending_heredocs: list[tuple[str, bool]] = []
    list_start = 0
    group_stack: list[tuple[str, int]] = []
    _openers = {"{": "}", "while": "done", "until": "done", "for": "done", "if": "fi", "case": "esac"}
    _closers = frozenset(_openers.values())
    n = len(script)
    i = 0

    def flush_tok() -> None:
        nonlocal in_tok, list_start
        if in_tok:
            tok = "".join(cur_tok)
            cur_tok.clear()
            in_tok = False
            if not cur_cmd and tok in _openers:
                group_stack.append((_openers[tok], list_start))
            elif not cur_cmd and tok in _closers:
                if group_stack and group_stack[-1][0] == tok:
                    _, list_start = group_stack.pop()
                return
            cur_cmd.append(tok)

    def flush_cmd() -> None:
        flush_tok()
        if cur_cmd:
            cmds.append((list(cur_cmd), False))
            cur_cmd.clear()

    def mark_bg(start_idx: int) -> None:
        for idx in range(start_idx, len(cmds)):
            cmds[idx] = (cmds[idx][0], True)

    def skip_word(pos: int) -> int:
        while pos < n and script[pos] in " \t":
            pos += 1
        while pos < n and script[pos] not in " \t\r\n;|&()<>":
            ch = script[pos]
            if ch == "\\" and pos + 1 < n:
                pos += 2
            elif ch == "'":
                end = script.find("'", pos + 1)
                pos = n if end < 0 else end + 1
            elif ch == '"':
                pos += 1
                while pos < n and script[pos] != '"':
                    pos += 2 if script[pos] == "\\" and pos + 1 < n else 1
                pos = min(n, pos + 1)
            else:
                pos += 1
        return pos

    while i < n:
        ch = script[i]
        if ch == "\n":
            flush_cmd()
            list_start = len(cmds)
            i += 1
            if pending_heredocs:
                for delim, strip_tabs in pending_heredocs:
                    while i < n:
                        nl = script.find("\n", i)
                        line = script[i:] if nl < 0 else script[i:nl]
                        i = n if nl < 0 else nl + 1
                        clean = line.rstrip("\r")
                        if strip_tabs:
                            clean = clean.lstrip("\t")
                        if clean == delim:
                            break
                pending_heredocs.clear()
            continue
        if ch in " \t\r":
            flush_tok()
            i += 1
            continue
        if ch == "#" and not in_tok:
            nl = script.find("\n", i)
            i = n if nl < 0 else nl
            continue
        if ch in ";&|()":
            if ch == "&" and i + 1 < n and script[i + 1] == ">":
                flush_tok()
                i += 2
                if i < n and script[i] == ">":
                    i += 1
                i = skip_word(i)
                continue
            flush_cmd()
            if ch == "(":
                group_stack.append((")", list_start))
                list_start = len(cmds)
                i += 1
            elif ch == ")":
                if group_stack and group_stack[-1][0] == ")":
                    _, list_start = group_stack.pop()
                i += 1
            elif ch == "&" and not (i + 1 < n and script[i + 1] == "&"):
                mark_bg(list_start)
                list_start = len(cmds)
                i += 1
            elif ch == ";":
                list_start = len(cmds)
                i += 2 if (i + 1 < n and script[i + 1] in (";", "&")) else 1
            else:
                i += 2 if (i + 1 < n and script[i + 1] in (ch, "&")) else 1
            continue
        if ch == "<" and i + 1 < n and script[i + 1] == "<":
            if in_tok and "".join(cur_tok).isdigit():
                cur_tok.clear()
                in_tok = False
            else:
                flush_tok()
            if i + 2 < n and script[i + 2] == "<":
                i = skip_word(i + 3)
                continue
            i += 2
            strip_tabs = False
            if i < n and script[i] == "-":
                strip_tabs = True
                i += 1
            while i < n and script[i] in " \t":
                i += 1
            delim_chars: list[str] = []
            while i < n and script[i] not in " \t\r\n;|&()<>":
                dc = script[i]
                if dc == "\\" and i + 1 < n:
                    delim_chars.append(script[i + 1])
                    i += 2
                elif dc in ("'", '"'):
                    q = dc
                    i += 1
                    while i < n and script[i] != q:
                        delim_chars.append(script[i])
                        i += 1
                    i = min(n, i + 1)
                else:
                    delim_chars.append(dc)
                    i += 1
            delim = "".join(delim_chars)
            if delim:
                pending_heredocs.append((delim, strip_tabs))
            continue
        if ch in "<>":
            if in_tok and "".join(cur_tok).isdigit():
                cur_tok.clear()
                in_tok = False
            else:
                flush_tok()
            i += 1
            if i < n and script[i] in "<>&|":
                op2 = script[i]
                i += 1
                if op2 == "&" and i < n and (script[i].isdigit() or script[i] == "-"):
                    while i < n and (script[i].isdigit() or script[i] == "-"):
                        i += 1
                    continue
            i = skip_word(i)
            continue
        if ch == "\\" and i + 1 < n:
            if script[i + 1] == "\n":
                i += 2
                continue
            cur_tok.append(script[i + 1])
            in_tok = True
            i += 2
            continue
        if ch == "$":
            if i + 1 < n and script[i + 1] == "'":
                in_tok = True
                i += 2
                while i < n and script[i] != "'":
                    if script[i] == "\\" and i + 1 < n:
                        cur_tok.append(script[i + 1])
                        i += 2
                    else:
                        cur_tok.append(script[i])
                        i += 1
                i = min(n, i + 1)
                continue
            if i + 1 < n and script[i + 1] == "(":
                if i + 2 < n and script[i + 2] == "(":
                    cur_tok.append("$")
                    in_tok = True
                    i += 1
                    continue
                inner, next_i = _extract_cmd_subst(script, i + 1)
                if inner.strip():
                    subshells.append((inner, len(cmds)))
                cur_tok.append(script[i:next_i])
                in_tok = True
                i = next_i
                continue
            cur_tok.append("$")
            in_tok = True
            i += 1
            continue
        if ch == "`":
            end = i + 1
            while end < n and script[end] != "`":
                end += 2 if script[end] == "\\" and end + 1 < n else 1
            inner = script[i + 1 : end]
            if inner.strip():
                subshells.append((inner, len(cmds)))
            cur_tok.append(script[i : min(n, end + 1)])
            in_tok = True
            i = min(n, end + 1)
            continue
        if ch == "'":
            in_tok = True
            end = script.find("'", i + 1)
            if end < 0:
                cur_tok.append(script[i + 1 :])
                i = n
            else:
                cur_tok.append(script[i + 1 : end])
                i = end + 1
            continue
        if ch == '"':
            in_tok = True
            i += 1
            while i < n and script[i] != '"':
                if script[i] == "\\" and i + 1 < n and script[i + 1] in '"\\$`\n':
                    if script[i + 1] != "\n":
                        cur_tok.append(script[i + 1])
                    i += 2
                elif script[i] == "$" and i + 1 < n and script[i + 1] == "(" and not (i + 2 < n and script[i + 2] == "("):
                    inner, next_i = _extract_cmd_subst(script, i + 1)
                    if inner.strip():
                        subshells.append((inner, len(cmds)))
                    cur_tok.append(script[i:next_i])
                    i = next_i
                elif script[i] == "`":
                    end = i + 1
                    while end < n and script[end] != "`":
                        end += 2 if script[end] == "\\" and end + 1 < n else 1
                    inner = script[i + 1 : end]
                    if inner.strip():
                        subshells.append((inner, len(cmds)))
                    cur_tok.append(script[i : min(n, end + 1)])
                    i = min(n, end + 1)
                else:
                    cur_tok.append(script[i])
                    i += 1
            i = min(n, i + 1)
            continue
        cur_tok.append(ch)
        in_tok = True
        i += 1

    flush_cmd()
    sub_out = [(inner, cmds[idx][1] if idx < len(cmds) else False) for inner, idx in subshells]
    return cmds, sub_out


def _iter_shell_commands(script: str) -> tuple[list[list[str]], list[str]]:
    """Split a bash script into simple command word lists and extracted command substitutions."""
    cmds, subshells = _iter_shell_commands_ex(script)
    return [toks for toks, _ in cmds], [inner for inner, _ in subshells]


def _unwrap_shell_command(tokens: list[str], *, timeout_caps: list[float] | None = None) -> list[str]:
    """Strip leading shell keywords, VAR=val assignments, and transparent command runners."""
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in _SHELL_KEYWORDS or _ENV_ASSIGN_RE.match(tok):
            i += 1
            continue
        base = posixpath.basename(tok)
        if base in ("command", "builtin", "exec", "nohup", "setsid", "busybox"):
            i += 1
            while i < n and tokens[i].startswith("-") and tokens[i] != "-":
                flag = tokens[i]
                i += 1
                if flag == "--":
                    break
                if base == "command" and any(c in flag[1:] for c in ("v", "V")):
                    return []
                if base == "exec" and flag == "-a" and i < n:
                    i += 1
            continue
        if base == "env":
            i += 1
            while i < n:
                arg = tokens[i]
                if arg == "--":
                    i += 1
                    break
                if arg in ("-u", "-C", "-S", "--unset", "--chdir", "--split-string"):
                    i += 2
                    continue
                if arg.startswith("-") and arg != "-":
                    i += 1
                    continue
                if _ENV_ASSIGN_RE.match(arg):
                    i += 1
                    continue
                break
            continue
        if base in ("sudo", "doas"):
            i += 1
            while i < n:
                arg = tokens[i]
                if arg == "--":
                    i += 1
                    break
                if arg in _SUDO_ARG_OPTS:
                    i += 2
                    continue
                if arg.startswith("-") and arg != "-":
                    i += 1
                    continue
                if _ENV_ASSIGN_RE.match(arg):
                    i += 1
                    continue
                break
            continue
        if base == "runuser":
            if any(a in ("-c", "--command") or a.startswith("--command=") for a in tokens[i + 1 :]):
                break
            i += 1
            while i < n:
                arg = tokens[i]
                if arg == "--":
                    i += 1
                    break
                if arg in _RUNUSER_ARG_OPTS:
                    i += 2
                    continue
                if arg.startswith("-") and arg != "-":
                    i += 1
                    continue
                break
            continue
        if base == "timeout":
            i += 1
            dur_arg: str | None = None
            while i < n and tokens[i].startswith("-") and tokens[i] != "-":
                arg = tokens[i]
                i += 1
                if arg == "--":
                    break
                if arg in ("-t",) and i < n:
                    dur_arg = tokens[i]
                    i += 1
                elif arg in ("-k", "-s", "--kill-after", "--signal"):
                    i += 1
            if dur_arg is None and i < n:
                dur_arg = tokens[i]
                i += 1  # duration positional arg
            if timeout_caps is not None and dur_arg is not None:
                parsed_cap = _parse_sleep_seconds(["sleep", dur_arg])
                if parsed_cap is not None:
                    timeout_caps.append(parsed_cap)
            continue
        if base in ("nice", "ionice"):
            i += 1
            while i < n and tokens[i].startswith("-") and tokens[i] != "-":
                arg = tokens[i]
                i += 1
                if arg == "--":
                    break
                if arg in ("-n", "-c", "-p", "-P", "-u", "-t", "--adjustment"):
                    i += 1
            continue
        break
    return tokens[i:]


def _check_kill_cmd(tokens: list[str]) -> str | None:
    sig: str | None = None
    end_opts = False
    pids: list[str] = []
    i = 1
    n = len(tokens)
    while i < n:
        arg = tokens[i]
        if end_opts or not arg.startswith("-") or arg == "-":
            pids.append(arg)
            i += 1
            continue
        if arg == "--":
            end_opts = True
            i += 1
            continue
        if arg in ("-l", "-L", "--list", "--table") or arg.startswith(("--list=", "--table=")):
            return None
        if arg in ("-s", "-n", "--signal"):
            sig = tokens[i + 1] if i + 1 < n else ""
            i += 2
            continue
        if arg.startswith("--signal="):
            sig = arg.split("=", 1)[1]
            i += 1
            continue
        if arg.startswith(("-s", "-n")) and len(arg) > 2:
            sig = arg[2:]
            i += 1
            continue
        if sig is None:
            sig = arg[1:]
        else:
            pids.append(arg)
        i += 1
    hit = next((p for p in pids if _PID_INT_RE.match(p) and int(p) in (1, -1)), None)
    if hit is None:
        return None
    if sig is not None and sig.strip().upper() in _PID1_SAFE_SIGNALS:
        return None
    return f"terminating signal to PID {hit} ({' '.join(tokens[:4])})"


def _check_pkill_cmd(tokens: list[str]) -> str | None:
    full_match = False
    sig: str | None = None
    end_opts = False
    patterns: list[str] = []
    i = 1
    n = len(tokens)
    while i < n:
        arg = tokens[i]
        if end_opts or not arg.startswith("-") or arg == "-":
            patterns.append(arg)
            i += 1
            continue
        if arg == "--":
            end_opts = True
            i += 1
            continue
        if arg == "--full":
            full_match = True
            i += 1
            continue
        if arg == "--signal":
            sig = tokens[i + 1] if i + 1 < n else ""
            i += 2
            continue
        if arg.startswith("--signal="):
            sig = arg.split("=", 1)[1]
            i += 1
            continue
        if arg in _PKILL_ARG_OPTS:
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        short = arg[1:]
        upper = short.upper()
        if short.isdigit() or upper in _KNOWN_SIGNAL_NAMES or (upper.startswith("SIG") and upper[3:] in _KNOWN_SIGNAL_NAMES):
            sig = short
        elif "f" in short:
            full_match = True
        i += 1
    if not full_match or not patterns:
        return None
    if sig is not None and sig.strip().upper() in _PID1_SAFE_SIGNALS:
        return None
    for pat in patterns:
        if _PKILL_DAEMON_OFF_RE.search(pat) or _PKILL_LONG_FG_RE.search(pat):
            return f"pkill -f targeting foreground daemon pattern {pat!r}"
        if _PKILL_SHORT_FG_RE.search(pat):
            first_tok = re.split(r"[\s'\"\\]+", pat.strip().lstrip("^"))[0] if pat.strip() else ""
            if posixpath.basename(first_tok) not in _NON_DAEMON_UTILS:
                return f"pkill -f targeting foreground daemon pattern {pat!r}"
    return None


def _extract_nested_shell_cmd(tokens: list[str]) -> str | None:
    """Extract inline nested script from sh/bash -c, su/runuser -c, or ssh host ... commands."""
    if not tokens:
        return None
    base = posixpath.basename(tokens[0])
    if base in ("bash", "sh", "dash", "ash", "zsh", "ksh"):
        j = 1
        while j < len(tokens):
            arg = tokens[j]
            if arg == "--" or not arg.startswith(("-", "+")) or arg in ("-", "+"):
                break
            if arg in ("-o", "+o"):
                j += 2
                continue
            if arg == "-c" or (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:]):
                return tokens[j + 1] if j + 1 < len(tokens) else None
            j += 1
        return None
    if base in ("su", "runuser"):
        j = 1
        while j < len(tokens):
            arg = tokens[j]
            if arg in ("-c", "--command") and j + 1 < len(tokens):
                return tokens[j + 1]
            if arg.startswith("--command="):
                return arg.split("=", 1)[1]
            j += 1
        return None
    if base == "ssh":
        j = 1
        while j < len(tokens):
            arg = tokens[j]
            if arg == "--":
                j += 1
                break
            if arg in _SSH_ARG_OPTS:
                j += 2
                continue
            if arg.startswith("-") and arg != "-":
                j += 1
                continue
            break
        rest = tokens[j + 1 :]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return " ".join(rest) if rest else None
    return None


def _parse_sleep_seconds(tokens: list[str]) -> float | None:
    """Parse GNU/POSIX sleep duration arguments in seconds (summing multiple operands)."""
    mult = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
    total = 0.0
    found = False
    after_dd = False
    for arg in tokens[1:]:
        if not after_dd and arg == "--":
            after_dd = True
            continue
        if not after_dd and arg.startswith("-"):
            continue
        low = arg.strip().lower()
        if low in ("inf", "infinity"):
            return float("inf")
        m = _SLEEP_DUR_RE.match(low)
        if not m:
            continue
        unit = m.group(1) or ""
        num_str = low[:-1] if unit else low
        try:
            total += float(num_str) * mult[unit]
            found = True
        except ValueError:
            continue
    return total if found else None


def _check_long_sleep_guard(command: str, *, _depth: int = 0) -> str | None:
    """Block un-backgrounded foreground `sleep` exceeding _LONG_SLEEP_MAX_S (90s)."""
    if _depth > 2 or not command.strip():
        return None
    cmds, subshells = _iter_shell_commands_ex(command)
    for raw_tokens, is_bg in cmds:
        if is_bg:
            continue
        caps: list[float] = []
        tokens = _unwrap_shell_command(raw_tokens, timeout_caps=caps)
        if any(0.0 < c <= _LONG_SLEEP_MAX_S for c in caps):
            continue
        if not tokens:
            continue
        base = posixpath.basename(tokens[0])
        if base == "sleep":
            secs = _parse_sleep_seconds(tokens)
            if secs is not None and secs > _LONG_SLEEP_MAX_S:
                dur = "infinity" if math.isinf(secs) else f"{secs:g}s"
                return (
                    f"error: blocked foreground sleep ({dur}) exceeding {int(_LONG_SLEEP_MAX_S)}s. "
                    "Run long waits/monitors in the background ('>file 2>&1 &') or use `terminal` so you "
                    "can pursue other work in parallel. Pass allow_long_sleep=true only if a blocking wait is strictly required."
                )
        else:
            nested = _extract_nested_shell_cmd(tokens)
            if nested:
                err = _check_long_sleep_guard(nested, _depth=_depth + 1)
                if err is not None:
                    return err
    for inner, is_bg in subshells:
        if is_bg:
            continue
        err = _check_long_sleep_guard(inner, _depth=_depth + 1)
        if err is not None:
            return err
    return None


def _check_pid1_guard(command: str, *, _depth: int = 0) -> str | None:
    """Block explicit terminating signals to PID 1 or pkill -f targeting foreground container flags."""
    if _depth > 2 or not command.strip():
        return None
    cmds, subshells = _iter_shell_commands(command)
    for raw_tokens in cmds:
        tokens = _unwrap_shell_command(raw_tokens)
        if not tokens:
            continue
        base = posixpath.basename(tokens[0])
        reason: str | None = None
        if base == "kill":
            reason = _check_kill_cmd(tokens)
        elif base == "pkill":
            reason = _check_pkill_cmd(tokens)
        else:
            nested = _extract_nested_shell_cmd(tokens)
            if nested:
                err = _check_pid1_guard(nested, _depth=_depth + 1)
                if err is not None:
                    return err
        if reason is not None:
            return (
                f"error: blocked {reason}. Inspect process supervision (`ps -ef` / PID 1) and prefer an "
                "in-place reload (`kill -HUP`, `service <name> reload`, or daemon reload command) instead "
                "of killing PID 1 (which terminates the container). Pass allow_pid1=true only if intentional."
            )
    for inner in subshells:
        err = _check_pid1_guard(inner, _depth=_depth + 1)
        if err is not None:
            return err
    return None


def _ssh_run(
    target: str,
    script: str,
    timeout_s: float = 20.0,
    *,
    remote_cmd: str = "sh -s",
) -> tuple[int, bytes, str]:
    if target.strip().startswith("-"):
        return 1, b"", f"invalid SSH host {target!r}: host must not start with '-'"
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", target, remote_cmd],
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout or b"", (proc.stderr or b"").decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        raw_out = exc.stdout if isinstance(exc.stdout, bytes) else (exc.stdout.encode("utf-8", errors="replace") if exc.stdout else b"")
        raw_err = exc.stderr if isinstance(exc.stderr, bytes) else (exc.stderr.encode("utf-8", errors="replace") if exc.stderr else b"")
        err_text = raw_err.decode("utf-8", errors="replace")
        timeout_note = f"ssh timeout after {timeout_s:.0f}s"
        sep = "\n" if (err_text and not err_text.endswith("\n")) else ""
        return 124, raw_out, f"{err_text}{sep}{timeout_note}" if err_text else timeout_note
    except Exception as exc:
        return 1, b"", f"ssh error: {exc}"


class _Terminal:
    """One PTY-backed process. Output is buffered (bounded) until a call takes it."""

    def __init__(
        self,
        name: str,
        proc: subprocess.Popen[bytes],
        master: int,
        loop: asyncio.AbstractEventLoop,
        *,
        log_path: Path | None = None,
    ) -> None:
        self.name = name
        self.proc = proc
        self.master = master
        self.loop = loop
        self.log_path = log_path
        self._log_bytes = 0
        self.lock = asyncio.Lock()
        self.activity = asyncio.Event()
        self.pending = bytearray()
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.eof = False
        self.paused = False
        self.closing = False
        self.closed = False
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self.log_path.touch(exist_ok=True)
                self._log_bytes = self.log_path.stat().st_size
            except OSError:
                pass
        loop.add_reader(master, self.read_available)

    def _remove_reader(self) -> None:
        try:
            self.loop.remove_reader(self.master)
        except (OSError, ValueError, RuntimeError):
            pass

    def read_available(self, drain: bool = False) -> None:
        """Move readable PTY bytes into the backlog; pause the reader when the backlog is full."""
        while not self.eof and len(self.pending) < _TERMINAL_BACKLOG:
            try:
                data = os.read(self.master, 65536)
            except BlockingIOError:
                break
            except OSError:  # EIO: every slave end is closed
                data = b""
            if not data:
                self.eof = True
                self._remove_reader()
                break
            self.pending += data
            self.activity.set()
            if not drain:
                break
        if not self.eof and not self.paused and len(self.pending) >= _TERMINAL_BACKLOG:
            self.paused = True
            self._remove_reader()
        self.activity.set()

    def exit_code(self) -> int | None:
        return self.proc.poll()

    async def wait_output(
        self,
        timeout_s: float,
        *,
        sent_line: str = "",
        wait_for: Callable[[str], bool] | None = None,
    ) -> bool:
        """Wait up to timeout_s for wait_for match (if set) or non-echo output + quiet period.

        Returns True when wait_for matched (or when wait_for is None), False if wait_for timed out.
        """
        deadline = self.loop.time() + timeout_s
        self.read_available(drain=True)
        while not self.closing:
            if wait_for is not None:
                cand = _non_echo_clean_text(self.pending, sent_line)
                if cand and wait_for(cand):
                    return True
            if self.exit_code() is not None:
                self.read_available(drain=True)
                if wait_for is not None:
                    cand = _non_echo_clean_text(self.pending, sent_line)
                    return bool(cand and wait_for(cand))
                return True
            remaining = deadline - self.loop.time()
            if remaining <= 0 or len(self.pending) >= _TERMINAL_BACKLOG:
                if wait_for is not None:
                    cand = _non_echo_clean_text(self.pending, sent_line)
                    return bool(cand and wait_for(cand))
                return True
            have_output = (
                False
                if wait_for is not None
                else (bool(self.pending) and not _is_echo_only(self.pending, sent_line))
            )
            self.activity.clear()
            try:
                await asyncio.wait_for(
                    self.activity.wait(), timeout=min(remaining, _TERMINAL_QUIET_S if have_output else 0.05)
                )
            except asyncio.TimeoutError:
                if have_output:
                    return True
        if wait_for is not None:
            cand = _non_echo_clean_text(self.pending, sent_line)
            return bool(cand and wait_for(cand))
        return True

    def _tee_log(self, clean_text: str) -> None:
        if self.log_path is None or not clean_text or self._log_bytes >= _TERMINAL_LOG_MAX_BYTES:
            return
        enc = clean_text.encode("utf-8", errors="replace")
        room = _TERMINAL_LOG_MAX_BYTES - self._log_bytes
        try:
            with self.log_path.open("ab") as fh:
                if len(enc) <= room:
                    fh.write(enc)
                    self._log_bytes += len(enc)
                else:
                    fh.write(enc[:room])
                    fh.write(b"\n[terminal log truncated]\n")
                    self._log_bytes = _TERMINAL_LOG_MAX_BYTES
        except OSError:
            pass

    def take(self, *, raw: bool = False) -> str:
        data = bytes(self.pending)
        self.pending.clear()
        if self.paused and not self.eof:
            self.paused = False
            try:
                self.loop.add_reader(self.master, self.read_available)
            except (OSError, ValueError, RuntimeError):
                pass
        decoded = self.decoder.decode(data, final=self.eof and not self.pending)
        clean = _strip_ansi(decoded)
        self._tee_log(clean)
        return decoded if raw else clean

    async def write(self, data: bytes, timeout_s: float) -> int:
        """Write as much of data as the PTY accepts before the deadline; return bytes written."""
        deadline = self.loop.time() + max(1.0, timeout_s)
        view = memoryview(data)
        while view:
            try:
                n = os.write(self.master, view)
                view = view[n:]
            except BlockingIOError:
                if self.closing or self.loop.time() >= deadline:
                    break
                await asyncio.sleep(0.01)
        return len(data) - len(view)

    def signal_group(self, sig: int) -> None:
        try:
            os.killpg(self.proc.pid, sig)
        except OSError:
            pass

    async def terminate(self) -> str:
        """Kill the whole process group, drain final output, release the PTY. Idempotent."""
        self.closing = True
        self.activity.set()
        async with self.lock:
            if self.closed:
                return ""
            try:
                self.signal_group(signal.SIGHUP)
                self.signal_group(signal.SIGTERM)
                for _ in range(50):
                    if self.exit_code() is not None:
                        break
                    await asyncio.sleep(0.02)
            finally:
                self.signal_group(signal.SIGKILL)  # also reaps stragglers after the leader exited
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                self.read_available(drain=True)
                self._remove_reader()
                try:
                    os.close(self.master)
                except OSError:
                    pass
                self.eof = True
                self.closed = True
            return self.take()


class ToolExecutor:
    def __init__(
        self,
        *,
        out_dir: Path,
        output_cap: int = 16384,
        allowed_tools: set[str] | frozenset[str] | None = None,
        file_locks: dict[tuple[str, str], asyncio.Lock] | None = None,
        write_scope: str | None = None,
        isolate_tmpdir: bool = False,
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.output_cap = max(4096, int(output_cap))
        self.allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None
        self._terminals: dict[str, _Terminal] = {}
        self._starting_terminals: set[str] = set()
        self._file_locks: dict[tuple[str, str], asyncio.Lock] = file_locks if file_locks is not None else {}
        self._local = LocalFiles(lock_for=lambda p: self._file_locks.setdefault(("", str(p)), asyncio.Lock()))
        self._recent_bash: dict[str, tuple[int, str, int]] = {}
        self._isolate_tmpdir = bool(isolate_tmpdir)
        self._write_scope_label = write_scope.strip() if isinstance(write_scope, str) and write_scope.strip() else None
        # Mechanical Python-level edit/write scope fence (note: bash itself is not kernel-sandboxed).
        self.write_scope: tuple[str, str] | None = _parse_scope(self._write_scope_label) if self._write_scope_label else None
        self._track_lock = threading.Lock()
        self._read_paths: dict[tuple[str, str], None] = {}
        self._modified_paths: dict[tuple[str, str], None] = {}
        self._touched_hosts: dict[str, None] = {}
        self._bash_commands = 0
        self._mod_epoch = 0
        self._in_context_reads: dict[tuple[Path, int, int], tuple[bytes, int]] = {}
        self._current_turn = 0
        self._orig_snapshots: dict[tuple[str, str], bytes | None] = {}
        self._latest_snapshots: dict[tuple[str, str], bytes | None] = {}
        self._latest_digests: dict[tuple[str, str], bytes] = {}
        self._orig_snapshot_bytes = 0
        self._latest_snapshot_bytes = 0
        self._checkpoint_active = False
        self._checkpoint_snapshots: dict[tuple[str, str], bytes | None] = {}
        self._checkpoint_snapshot_bytes = 0
        self._since_checkpoint_mods: dict[tuple[str, str], None] = {}

    @staticmethod
    def _format_target(host: str, path: str) -> str:
        return f"{host}:{path}" if host else path

    @staticmethod
    def _telemetry_key(host: str | None, path_str: str) -> tuple[str, str]:
        norm_host = _normalize_scope_host(host) if host else ""
        return (norm_host, os.path.realpath(path_str) if not norm_host else posixpath.normpath(path_str))

    def _expand_local_path(self, path_str: str) -> str:
        """Expand leading $MESH_OUT_DIR/${MESH_OUT_DIR} (and $TMPDIR/${TMPDIR} when isolated) on local paths."""
        prefixes: tuple[str, ...] = (
            "$MESH_OUT_DIR/",
            "${MESH_OUT_DIR}/",
            "$MESH_OUT_DIR\\",
            "${MESH_OUT_DIR}\\",
        )
        exact: tuple[str, ...] = ("$MESH_OUT_DIR", "${MESH_OUT_DIR}")
        if self._isolate_tmpdir:
            prefixes += ("$TMPDIR/", "${TMPDIR}/", "$TMPDIR\\", "${TMPDIR}\\")
            exact += ("$TMPDIR", "${TMPDIR}")
        for prefix in prefixes:
            if path_str.startswith(prefix):
                rel = path_str[len(prefix) :].lstrip("/\\")
                return str(self.out_dir / rel) if rel else str(self.out_dir)
        if path_str in exact:
            return str(self.out_dir)
        return path_str

    def _is_local_scratch(self, path_str: str) -> bool:
        roots = [os.path.realpath(str(self.out_dir))]
        tmp_candidates = [os.path.realpath(tempfile.gettempdir())]
        if os.name == "posix":
            tmp_candidates.append(os.path.realpath("/tmp"))
        for tmp_root in dict.fromkeys(tmp_candidates):
            # Permit general /tmp scratch scripts unless the worker's local scope itself lives inside tmp.
            if self.write_scope is None or self.write_scope[0] in ("host", "host_dir") or not _is_under_dir(self.write_scope[1], tmp_root):
                roots.append(tmp_root)
        return any(_is_under_dir(path_str, r) for r in roots)

    def _check_write_scope(self, path_str: str, target: str | None) -> str | None:
        if self.write_scope is None:
            return None
        kind, scope_val = self.write_scope
        if target is None:
            if self._is_local_scratch(path_str):
                return None
            if kind == "local" and _is_under_dir(path_str, scope_val):
                return None
            return (
                f"error: write/edit to local path {path_str!r} is outside worker scope {self._write_scope_label!r} "
                "(only assigned scope targets and local scratch paths under $MESH_OUT_DIR or $TMPDIR are allowed)"
            )
        if kind == "host" and _normalize_scope_host(target) == scope_val:
            return None
        if kind == "host_dir":
            scope_host, scope_dir = _split_host_dir(scope_val)
            if _normalize_scope_host(target) == scope_host and _posix_under(path_str, scope_dir):
                return None
            return f"error: write/edit to {target}:{path_str} is outside worker scope {self._write_scope_label!r}"
        return f"error: write/edit to host {target!r} is outside worker scope {self._write_scope_label!r}"

    def _is_worker_scratch_only(self, target: str | None, path_str: str) -> bool:
        if self.write_scope is None or target is not None:
            return False
        if self.write_scope[0] == "local" and _is_under_dir(path_str, self.write_scope[1]):
            return False
        return self._is_local_scratch(path_str)

    def _check_bash_host_scope(self, target: str | None) -> str | None:
        if target is None or self.write_scope is None:
            return None
        kind, scope_val = self.write_scope
        norm_target = _normalize_scope_host(target)
        if kind == "host" and norm_target == scope_val:
            return None
        if kind == "host_dir":
            scope_host, _ = _split_host_dir(scope_val)
            if norm_target == scope_host:
                return None
        return f"error: bash on host {target!r} is outside worker scope {self._write_scope_label!r}"

    def _record_host(self, host: str | None) -> None:
        norm = self._normalize_host(host)
        if not norm:
            return
        key = _normalize_scope_host(norm)
        if not key:
            return
        with self._track_lock:
            self._touched_hosts.pop(key, None)
            self._touched_hosts[key] = None

    def _is_oracle_artifact(self, target: str | None, path_str: str) -> bool:
        return target is None and _is_under_dir(path_str, os.path.realpath(str(self.out_dir / "oracles")))

    def _record_read(self, host: str | None, path_str: str) -> None:
        path = path_str.strip()
        if not path:
            return
        norm_host = self._normalize_host(host)
        if norm_host:
            self._record_host(norm_host)
        key = self._telemetry_key(norm_host, path)
        with self._track_lock:
            self._read_paths.pop(key, None)
            self._read_paths[key] = None

    def _store_snapshot_locked(
        self,
        store: dict[tuple[str, str], bytes | None],
        total_attr: str,
        key: tuple[str, str],
        data: bytes | None,
        *,
        overwrite: bool,
    ) -> None:
        if not overwrite and key in store:
            return
        prev = store.get(key)
        total = getattr(self, total_attr)
        if prev is not None:
            total -= len(prev)
        if data is not None and len(data) <= _SNAPSHOT_FILE_CAP and total + len(data) <= _SNAPSHOT_TOTAL_CAP:
            store[key] = data
            total += len(data)
        else:
            store[key] = None
        setattr(self, total_attr, total)

    def set_turn(self, turn: int) -> None:
        self._current_turn = max(0, int(turn))

    def clear_in_context_reads(self) -> None:
        with self._track_lock:
            self._in_context_reads.clear()

    def _invalidate_in_context_read(self, source: Path) -> None:
        with self._track_lock:
            for key in [k for k in self._in_context_reads if k[0] == source]:
                self._in_context_reads.pop(key, None)

    def _record_modification(
        self,
        host: str | None,
        path_str: str,
        orig_bytes: bytes | None,
        new_bytes: bytes | None,
    ) -> None:
        path = path_str.strip()
        if not path:
            return
        norm_host = self._normalize_host(host)
        if norm_host:
            self._record_host(norm_host)
        if self._is_worker_scratch_only(norm_host, path) or self._is_oracle_artifact(norm_host, path):
            return
        key = self._telemetry_key(norm_host, path)
        with self._track_lock:
            self._mod_epoch += 1
            self._modified_paths.pop(key, None)
            self._modified_paths[key] = None
            self._store_snapshot_locked(self._orig_snapshots, "_orig_snapshot_bytes", key, orig_bytes, overwrite=False)
            if self._checkpoint_active:
                self._since_checkpoint_mods.pop(key, None)
                self._since_checkpoint_mods[key] = None
                self._store_snapshot_locked(
                    self._checkpoint_snapshots, "_checkpoint_snapshot_bytes", key, orig_bytes, overwrite=False
                )
            self._store_snapshot_locked(self._latest_snapshots, "_latest_snapshot_bytes", key, new_bytes, overwrite=True)
            if new_bytes is not None:
                self._latest_digests[key] = hashlib.sha256(new_bytes).digest()

    def checkpoint_modifications(self) -> None:
        """Mark current modified-file state as the baseline for a subsequent incremental diff."""
        with self._track_lock:
            self._checkpoint_active = True
            self._checkpoint_snapshots = dict(self._latest_snapshots)
            self._checkpoint_snapshot_bytes = self._latest_snapshot_bytes
            self._since_checkpoint_mods.clear()

    def has_modifications_since_checkpoint(self) -> bool:
        with self._track_lock:
            return bool(self._since_checkpoint_mods)

    def merge_tracking_from(self, other: ToolExecutor) -> None:
        """Roll up mechanical read/modified paths, touched hosts, and first-touch snapshots from a child executor."""
        with other._track_lock:
            reads = list(other._read_paths)
            mods = list(other._modified_paths)
            hosts = list(other._touched_hosts)
            origs = dict(other._orig_snapshots)
            latests = dict(other._latest_snapshots)
            digests = dict(other._latest_digests)
        with self._track_lock:
            for key in reads:
                self._read_paths.pop(key, None)
                self._read_paths[key] = None
            for h in hosts:
                self._touched_hosts.pop(h, None)
                self._touched_hosts[h] = None
            for key in mods:
                already_mod = key in self._modified_paths
                prev_digest = self._latest_digests.get(key)
                new_digest = digests.get(key)
                prev_latest = self._latest_snapshots.get(key)
                new_latest = latests.get(key)
                if prev_digest is not None and new_digest is not None:
                    changed = (not already_mod) or (prev_digest != new_digest)
                else:
                    changed = (not already_mod) or (new_latest is None) or (prev_latest != new_latest)
                if changed:
                    self._mod_epoch += 1
                    if not key[0]:
                        local_src = Path(key[1])
                        for rk in [k for k in self._in_context_reads if k[0] == local_src]:
                            self._in_context_reads.pop(rk, None)
                self._modified_paths.pop(key, None)
                self._modified_paths[key] = None
                if key in origs:
                    self._store_snapshot_locked(self._orig_snapshots, "_orig_snapshot_bytes", key, origs[key], overwrite=False)
                if self._checkpoint_active and changed:
                    self._since_checkpoint_mods.pop(key, None)
                    self._since_checkpoint_mods[key] = None
                    if key in origs:
                        self._store_snapshot_locked(
                            self._checkpoint_snapshots, "_checkpoint_snapshot_bytes", key, origs[key], overwrite=False
                        )
                if key in latests:
                    self._store_snapshot_locked(self._latest_snapshots, "_latest_snapshot_bytes", key, latests[key], overwrite=True)
                if new_digest is not None:
                    self._latest_digests[key] = new_digest

    def build_unified_diffs(self, *, max_chars: int = 12_000, since_checkpoint: bool = False) -> str:
        """Build bounded unified diffs for all files modified via edit/write (or only since checkpoint)."""
        with self._track_lock:
            mods = list(self._since_checkpoint_mods if since_checkpoint else self._modified_paths)
            origs = dict(self._checkpoint_snapshots if since_checkpoint else self._orig_snapshots)
            latests = dict(self._latest_snapshots)
        blocks: list[str] = []
        for key in mods:
            label = self._format_target(*key)
            orig = origs.get(key)
            latest = latests.get(key)
            if orig is None or latest is None:
                blocks.append(
                    f"--- a/{label}\n+++ b/{label}\n"
                    "@@ [snapshot omitted: remote full-file write or 64KB/256KB cap; inspect directly with read()] @@"
                )
                continue
            orig_lines = orig.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").splitlines(keepends=True)
            latest_lines = latest.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n").splitlines(keepends=True)
            diff = "".join(difflib.unified_diff(orig_lines, latest_lines, fromfile=f"a/{label}", tofile=f"b/{label}", n=3))
            blocks.append(diff.rstrip("\n") if diff else f"--- a/{label}\n+++ b/{label}\n@@ [no net diff vs first-touch snapshot] @@")
        joined = "\n\n".join(blocks)
        if len(joined) > max_chars:
            return (
                joined[:max_chars]
                + f"\n... [diff truncated at {max_chars} chars; inspect remaining modified files directly with read()]"
            )
        return joined

    @staticmethod
    def _normalize_host(host: Any) -> str | None:
        if host is None:
            return None
        val = str(host).strip()
        if not val:
            return None
        if val.startswith("-"):
            raise ValueError(f"invalid SSH host {val!r}: host must not start with '-'")
        return val

    def _path_lock(self, path_str: str, host: Any) -> asyncio.Lock:
        raw_host = self._normalize_host(host)
        norm_host = _normalize_scope_host(raw_host) if raw_host else ""
        norm_path = os.path.realpath(path_str) if not norm_host else posixpath.normpath(path_str)
        key = (norm_host, norm_path)
        lock = self._file_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._file_locks[key] = lock
        return lock

    async def close(self) -> None:
        """Stop every terminal session and wait for pending local file I/O. Safe to call repeatedly."""
        await self._local.close()
        terminals = list(self._terminals.values())
        await asyncio.gather(*(self._stop_terminal(t) for t in terminals), return_exceptions=True)

    async def _stop_terminal(self, term: _Terminal) -> str:
        try:
            return await term.terminate()
        finally:
            if term.closed and self._terminals.get(term.name) is term:
                del self._terminals[term.name]

    def spill_if_needed(
        self,
        text: str,
        tag: str,
        *,
        head_ratio: float = 0.5,
        cap: int | None = None,
        spill_text: str | None = None,
    ) -> str:
        limit = self.output_cap if cap is None else max(4096, min(self.output_cap, int(cap)))
        raw = text.encode("utf-8", errors="replace")
        if len(raw) <= limit:
            return text
        full_text = spill_text if spill_text is not None else text
        full_raw = full_text.encode("utf-8", errors="replace")
        spill_file = self.out_dir / f"{tag}.log"
        spill_file.write_bytes(full_raw)
        lines = full_text.count("\n") + 1
        ratio = max(0.2, min(0.8, float(head_ratio)))
        avail = max(3000, limit - 512)
        head_bytes = max(1000, int(avail * ratio))
        tail_bytes = max(1000, avail - head_bytes)
        head = raw[:head_bytes].decode("utf-8", errors="replace")
        tail = raw[-tail_bytes:].decode("utf-8", errors="replace")
        nl_h = head.rfind("\n")
        if nl_h > len(head) * 3 // 4:
            head = head[:nl_h]
        nl_t = tail.find("\n")
        if 0 <= nl_t < len(tail) // 4:
            tail = tail[nl_t + 1 :]
        return f"{head}\n\n... [spilled {len(full_raw)} bytes / {lines} lines to {spill_file}] ...\n\n{tail}"

    @staticmethod
    def _write_remote(
        path_str: str,
        data: bytes,
        target: str,
        *,
        check_syntax: bool = True,
    ) -> tuple[str | None, str | None]:
        b64 = base64.b64encode(data).decode("ascii")
        ext = Path(path_str).suffix.lower()
        remote_cmd_map = {
            ".sh": ("bash", "-n"),
            ".php": ("php", "-l"),
            ".rb": ("ruby", "-c"),
            ".js": ("node", "--check"),
            ".mjs": ("node", "--check"),
            ".cjs": ("node", "--check"),
        }
        syntax_block = ""
        if check_syntax and ext in remote_cmd_map:
            prog, flag = remote_cmd_map[ext]
            syntax_block = (
                f'if command -v {prog} >/dev/null 2>&1; then\n'
                '  case "$p" in -*) _cp="./$p";; *) _cp="$p";; esac\n'
                '  _to=""; timeout 2 true >/dev/null 2>&1 && _to="timeout 2"\n'
                f'  _sc=$($_to {prog} {flag} "$_cp" 2>&1) || printf \'{_REMOTE_SYNTAX_MARKER}%s\\n\' "$_sc"\n'
                'fi\n'
                'exit 0\n'
            )
        script = (
            f"p={shlex.quote(path_str)}\n"
            'if [ -L "$p" ]; then p=$(readlink -f "$p" 2>/dev/null || echo "$p"); fi\n'
            'dir=$(dirname "$p")\n'
            'mkdir -p "$dir" || exit 1\n'
            'tmp="${dir}/.mesh-tmp.$$"\n'
            'trap \'rm -f "$tmp"\' EXIT\n'
            'if command -v base64 >/dev/null 2>&1; then\n'
            '  base64 -d <<\'__MESH_B64__\' > "$tmp" || exit 1\n'
            f"{b64}\n"
            "__MESH_B64__\n"
            'elif command -v python3 >/dev/null 2>&1; then\n'
            '  python3 -c \'import base64,sys; open(sys.argv[1],"wb").write(base64.b64decode(sys.stdin.read()))\' "$tmp" <<\'__MESH_B64__\' || exit 1\n'
            f"{b64}\n"
            "__MESH_B64__\n"
            "else\n"
            "  echo 'neither base64 nor python3 available on remote host' >&2; exit 1\n"
            "fi\n"
            'if [ -e "$p" ]; then\n'
            '  chmod --reference="$p" "$tmp" 2>/dev/null || true\n'
            '  chown --reference="$p" "$tmp" 2>/dev/null || true\n'
            "fi\n"
            'mv -f "$tmp" "$p" || exit 1\n'
            + syntax_block
        )
        rc, raw_out, err = _ssh_run(target, script, timeout_s=25.0)
        if rc != 0:
            out = raw_out.decode("utf-8", errors="replace").strip()
            err = err.strip()
            detail = f"{out}\n{err}".strip() if (out and err) else (out or err)
            return (detail or f"remote write failed (rc={rc})"), None
        hint: str | None = None
        if check_syntax and ext in remote_cmd_map and raw_out:
            out_txt = raw_out.decode("utf-8", errors="replace")
            marker_pos = out_txt.find(_REMOTE_SYNTAX_MARKER)
            if marker_pos >= 0:
                payload = out_txt[marker_pos + len(_REMOTE_SYNTAX_MARKER) :]
                first = next((ln.strip() for ln in payload.splitlines() if ln.strip()), "")
                if first:
                    hint = f"[syntax warning ({ext}): {first[:180]}]"
        return None, hint

    def _record_bash_result(self, command: str, rc: int, out_digest: str) -> int:
        """Track consecutive identical outputs per normalized command in a bounded LRU ring."""
        key = hashlib.sha256(command.strip().encode("utf-8", errors="replace")).hexdigest()
        prev = self._recent_bash.pop(key, None)
        count = prev[2] + 1 if (prev is not None and prev[0] == rc and prev[1] == out_digest) else 1
        self._recent_bash[key] = (rc, out_digest, count)
        while len(self._recent_bash) > _BASH_DUP_HISTORY:
            self._recent_bash.pop(next(iter(self._recent_bash)))
        return count

    def _format_bash_output(
        self,
        *,
        command: str = "",
        dup_key: str,
        raw_bytes: bytes,
        raw_text: str,
        rc: int,
        timed_out: bool,
        to_s: int,
        elapsed: float,
        tag: str,
        dropped_bytes: int = 0,
        held_open: bool = False,
    ) -> tuple[str, bool]:
        text = _purify_bash_output(raw_text)
        raw_clean = _strip_ansi(raw_text)
        suffixes: list[str] = []
        if dropped_bytes > 0:
            suffixes.append(f"[output exceeded {_BASH_MAX_BUFFER_BYTES} bytes; {dropped_bytes} trailing bytes dropped]")
        if held_open:
            suffixes.append("[a background process still holds stdout; redirect it (>file 2>&1 &) to keep it running reliably]")
        if timed_out:
            suffixes.append(f"[command timed out after {to_s}s]")
        elif rc != 0:
            suffixes.append(f"[exit code {rc}]")
        if suffixes:
            tail_s = "\n".join(suffixes)
            text = f"{text}\n{tail_s}".strip()
            raw_clean = f"{raw_clean}\n{tail_s}".strip()
        elif not text.strip():
            text = "(no output, exit code 0)"
            raw_clean = text

        out_hash = hashlib.sha256(raw_bytes)
        if dropped_bytes > 0:
            out_hash.update(f":{dropped_bytes}".encode("ascii"))
        dup_count = self._record_bash_result(dup_key, rc, out_hash.hexdigest())

        notes: list[str] = []
        if not timed_out and elapsed >= 5.0:
            notes.append(f"[elapsed {elapsed:.1f}s]")
        has_sleep = bool(command and _SLEEP_CMD_RE.search(command))
        if not timed_out and elapsed >= 45.0:
            notes.append(
                f"[note: command blocked foreground for {elapsed:.1f}s; background long polls/scans "
                "(>file 2>&1 &) or use `terminal` so you can pursue other work in parallel]"
            )
        elif not timed_out and rc == 0 and elapsed >= 15.0 and not raw_text.strip():
            notes.append(
                "[note: command exited 0 with no output; avoid passive waiting when active inspection, "
                "testing, or next steps remain]"
            )
        elif not timed_out and elapsed >= 15.0 and has_sleep:
            notes.append(
                f"[note: command blocked foreground for {elapsed:.1f}s with sleep; background long polls/scans "
                "(>file 2>&1 &) or use `terminal` instead of blocking]"
            )
        if dup_count >= 2:
            notes.append(
                "[note: identical command returned identical output again; change approach or move to "
                "the next step unless waiting on a state change]"
            )
        head_ratio = 0.35 if (rc != 0 or timed_out) else 0.5
        out = self.spill_if_needed(text, tag, head_ratio=head_ratio, cap=_BASH_OUTPUT_CAP, spill_text=raw_clean)
        if notes:
            out = f"{out}\n" + "\n".join(notes)
        return out, timed_out

    async def exec_bash(
        self,
        command: str,
        timeout_s: int,
        tag: str,
        host: str | None = None,
        allow_pid1: bool = False,
        allow_long_sleep: bool = False,
    ) -> tuple[str, bool]:
        if not command.strip():
            return "error: empty command", True
        if not allow_pid1:
            guard_err = _check_pid1_guard(command)
            if guard_err is not None:
                return guard_err, True
        if not allow_long_sleep:
            sleep_err = _check_long_sleep_guard(command)
            if sleep_err is not None:
                return sleep_err, True
        to_s = max(1, int(timeout_s or 120))
        target = self._normalize_host(host)
        if target is not None:
            scope_err = self._check_bash_host_scope(target)
            if scope_err is not None:
                return scope_err, True
            self._record_host(target)
            with self._track_lock:
                self._bash_commands += 1
            started = _monotonic()

            def _run_remote_bash() -> tuple[int, bytes, str]:
                try:
                    return _ssh_run(target, command, float(to_s), remote_cmd=_BASH_REMOTE_CMD)
                except TypeError:
                    return _ssh_run(target, command, float(to_s))

            rc, raw_out, err_str = await asyncio.to_thread(_run_remote_bash)
            elapsed = _monotonic() - started
            timeout_marker = f"ssh timeout after {float(to_s):.0f}s"
            timed_out = rc == 124 and (err_str == timeout_marker or err_str.endswith("\n" + timeout_marker))
            out_str = raw_out.decode("utf-8", errors="replace") if raw_out else ""
            if timed_out:
                partial_err = err_str[: -len(timeout_marker)].rstrip("\n")
                sep = "\n" if (out_str and not out_str.endswith("\n") and partial_err) else ""
                raw_text = f"{out_str}{sep}{partial_err}" if partial_err else out_str
                raw_bytes = raw_text.encode("utf-8", errors="replace")
                rc = -1
            else:
                sep = "\n" if (out_str and not out_str.endswith("\n") and err_str) else ""
                raw_text = f"{out_str}{sep}{err_str}" if err_str else out_str
                raw_bytes = raw_text.encode("utf-8", errors="replace")
            return self._format_bash_output(
                command=command,
                dup_key=f"{_normalize_scope_host(target)}\0{command.strip()}",
                raw_bytes=raw_bytes,
                raw_text=raw_text,
                rc=rc,
                timed_out=timed_out,
                to_s=to_s,
                elapsed=elapsed,
                tag=tag,
            )

        with self._track_lock:
            self._bash_commands += 1
        started = _monotonic()
        env = {**os.environ, "MESH_OUT_DIR": str(self.out_dir)}
        if self._isolate_tmpdir:
            env["TMPDIR"] = str(self.out_dir)
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.STDOUT,
            "env": env,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
        try:
            proc = await asyncio.create_subprocess_exec("bash", "-c", command, **kwargs)
        except FileNotFoundError:
            proc = await asyncio.create_subprocess_shell(command, **kwargs)

        chunks: list[bytes] = []
        dropped = [0]
        reader = asyncio.create_task(_pump(proc.stdout, chunks, dropped=dropped))
        timed_out = False
        try:
            async def wait_for_shell() -> None:
                # asyncio's Process.wait() may also wait for inherited pipes to close.
                # returncode changes when the direct child exits, even if a background
                # grandchild still holds stdout open.
                while proc.returncode is None:
                    await asyncio.sleep(0.05)

            try:
                await asyncio.wait_for(wait_for_shell(), timeout=to_s)
            except asyncio.TimeoutError:
                timed_out = True
                _kill_group(proc)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
            done, _ = await asyncio.wait({reader}, timeout=2.0)
            held_open = not done
            if held_open:
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            if held_open:
                # The direct child has exited. asyncio has no public detach API;
                # close only its pipe transport so it cannot die with a closed loop.
                proc._transport.close()
            if not held_open and proc.returncode is not None:
                await proc.wait()
        except BaseException:
            if proc.returncode is None:
                _kill_group(proc)
            reader.cancel()
            raise

        elapsed = _monotonic() - started
        raw_bytes = b"".join(chunks) if chunks else b""
        raw_text = raw_bytes.decode("utf-8", errors="replace") if raw_bytes else ""
        rc = -1 if timed_out else (proc.returncode or 0)
        return self._format_bash_output(
            command=command,
            dup_key=command,
            raw_bytes=raw_bytes,
            raw_text=raw_text,
            rc=rc,
            timed_out=timed_out,
            to_s=to_s,
            elapsed=elapsed,
            tag=tag,
            dropped_bytes=dropped[0],
            held_open=held_open,
        )

    def _exec_read_sync(self, path_str: str, offset: int, limit: int, host: str | None, tag: str) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        off = max(1, int(offset or 1))
        lim = max(1, min(500, int(limit or 200)))
        target = self._normalize_host(host)
        if target is None:
            raise ValueError("local reads must run via LocalFiles")

        end = off + lim - 1
        script = (
            f"p={shlex.quote(path_str)}\n"
            'if [ ! -f "$p" ]; then echo "__MESH_ERR__: file not found: $p"; exit 1; fi\n'
            'tot=$(wc -l < "$p" 2>/dev/null || echo 0)\n'
            'echo "__MESH_TOTAL__ $tot"\n'
            f'awk \'NR>{end}{{exit}} NR>={off} {{sub(/\\r$/, ""); n=length($0); '
            f'if (n>{_READ_LINE_CAP}) printf "%5d | %s ... [line truncated: %d chars]\\n", NR, substr($0, 1, {_READ_LINE_CAP}), n; '
            f'else printf "%5d | %s\\n", NR, $0}}\' < "$p"\n'
        )
        rc, raw_out, err = _ssh_run(target, script, timeout_s=20.0)
        out = raw_out.decode("utf-8", errors="replace")
        if rc != 0 or out.startswith("__MESH_ERR__:"):
            detail = (out if out.startswith("__MESH_ERR__:") else (err or out)).replace("__MESH_ERR__:", "").strip()
            return f"error reading {target}:{path_str}: {detail}", True
        lines = out[:-1].split("\n") if out.endswith("\n") else (out.split("\n") if out else [])
        total, body = "?", lines
        if lines and lines[0].startswith("__MESH_TOTAL__ "):
            total = lines[0].split(" ", 1)[1].strip()
            body = lines[1:]
        if body:
            hdr = f"[{target}:{path_str}: lines {off}-{off + len(body) - 1} of {total}]"
        else:
            hdr = f"[{target}:{path_str}: no lines in range from {off} (file has {total} lines)]"
        self._record_read(target, path_str)
        return self.spill_if_needed(hdr + ("\n" + "\n".join(body) if body else ""), tag), False

    @staticmethod
    def _check_syntax_hint(path_str: str, content: str, target: str | None) -> str | None:
        """Best-effort, non-blocking (<200ms) native syntax sanity check after edit/write."""
        ext = Path(path_str).suffix.lower()
        if not ext:
            return None
        if ext == ".py":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ast.parse(content, filename=path_str)
            except SyntaxError as exc:
                loc = f"line {exc.lineno}: " if exc.lineno else ""
                return f"[syntax warning (.py): {loc}{exc.msg}]"[:220]
            return None
        if ext == ".json":
            try:
                json.loads(content)
            except ValueError as exc:
                return f"[syntax warning (.json): {exc}]"[:220]
            return None
        if target is not None:
            return None
        cmd_map = {
            ".sh": ("bash", "-n"),
            ".php": ("php", "-l"),
            ".js": ("node", "--check"),
            ".mjs": ("node", "--check"),
            ".cjs": ("node", "--check"),
            ".rb": ("ruby", "-c"),
        }
        spec = cmd_map.get(ext)
        if spec is None:
            return None
        prog, flag = spec
        exe = shutil.which(prog)
        if not exe:
            return None
        if prog == "bash" and os.name != "posix" and "system32" in exe.lower():
            return None
        try:
            proc = subprocess.run(
                [exe, flag, os.path.abspath(path_str)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=_SYNTAX_CHECK_TIMEOUT_S,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if proc.returncode == 0:
            return None
        raw_err = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace")
        first = next((ln.strip() for ln in raw_err.splitlines() if ln.strip()), f"exit code {proc.returncode}")
        return f"[syntax warning ({ext}): {first[:180]}]"

    def _revert_local(self, path_str: str, *, source: Path) -> tuple[str, bool]:
        scope_err = self._check_write_scope(path_str, None)
        if scope_err is not None:
            return scope_err, True
        key = self._telemetry_key(None, path_str)
        with self._track_lock:
            if key not in self._orig_snapshots:
                return f"revert error ({path_str}): no original snapshot recorded for this file in this session", True
            orig = self._orig_snapshots[key]
        if orig is None:
            return (
                f"revert error ({path_str}): original snapshot unavailable "
                "(file exceeded snapshot cap or was a remote full-file write)"
            ), True
        cur = source.read_bytes() if source.is_file() else None
        self._local._remember(
            Path(path_str),
            _Revision(source, hashlib.sha256(cur).digest() if cur is not None else None),
        )
        message = f"Reverted {path_str} to original snapshot ({len(orig)} bytes)."
        msg = self._local.replace(Path(path_str), orig, cur, source=source, message=message)
        self._invalidate_in_context_read(source)
        with self._track_lock:
            self._mod_epoch += 1
            self._store_snapshot_locked(self._latest_snapshots, "_latest_snapshot_bytes", key, orig, overwrite=True)
            self._latest_digests[key] = hashlib.sha256(orig).digest()
            if self._checkpoint_active:
                self._since_checkpoint_mods.pop(key, None)
                self._since_checkpoint_mods[key] = None
        return msg, False

    def _exec_revert_sync(self, path_str: str, host: str | None, *, source: Path | None = None) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        target = self._normalize_host(host)
        if target is None:
            return self._revert_local(path_str, source=source or Path(path_str).resolve())
        scope_err = self._check_write_scope(path_str, target)
        if scope_err is not None:
            return scope_err, True
        label = f"{target}:{path_str}"
        key = self._telemetry_key(target, path_str)
        with self._track_lock:
            if key not in self._orig_snapshots:
                return f"revert error ({label}): no original snapshot recorded for this file in this session", True
            orig = self._orig_snapshots[key]
        if orig is None:
            return (
                f"revert error ({label}): original snapshot unavailable "
                "(file exceeded snapshot cap or was a remote full-file write)"
            ), True
        err_msg, _ = self._write_remote(path_str, orig, target, check_syntax=False)
        if err_msg:
            return f"revert error ({label}): {err_msg}", True
        self._record_host(target)
        with self._track_lock:
            self._mod_epoch += 1
            self._store_snapshot_locked(self._latest_snapshots, "_latest_snapshot_bytes", key, orig, overwrite=True)
            self._latest_digests[key] = hashlib.sha256(orig).digest()
            if self._checkpoint_active:
                self._since_checkpoint_mods.pop(key, None)
                self._since_checkpoint_mods[key] = None
        return f"Reverted {label} to original snapshot ({len(orig)} bytes).", False

    @staticmethod
    def _parse_edit_hunks(args: dict[str, Any]) -> tuple[Hunks | None, str | None]:
        raw_edits = args.get("edits")
        has_single = "old_text" in args or "new_text" in args
        if raw_edits is not None:
            if has_single and (args.get("old_text") is not None or args.get("new_text") is not None):
                return None, "error: specify either old_text/new_text or edits, not both"
            if not isinstance(raw_edits, list) or not raw_edits:
                return None, "error: edits must be a non-empty list of {old_text, new_text} objects"
            hunks: Hunks = []
            for idx, item in enumerate(raw_edits, 1):
                if not isinstance(item, dict):
                    return None, f"error: edits[{idx}] must be an object with old_text and new_text"
                old_s = item.get("old_text")
                new_s = item.get("new_text")
                if not isinstance(old_s, str) or not old_s:
                    return None, f"error: edits[{idx}].old_text must be a non-empty string"
                if not isinstance(new_s, str):
                    return None, f"error: edits[{idx}].new_text must be a string"
                hunks.append((old_s, new_s))
            return hunks, None
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or not old_text:
            return None, "error: old_text must be non-empty"
        if not isinstance(new_text, str):
            return None, "error: new_text must be a string"
        return [(old_text, new_text)], None

    @classmethod
    def _format_edit_snippet(
        cls, updated: str, spans: list[tuple[int, int]], *, shared: bool = False,
    ) -> str:
        lines, clipped = cls._snippet_lines(updated, spans, _EDIT_SNIPPET_CONTEXT)
        if shared and clipped:
            # Only one result carries the preview for a batch. Drop surrounding
            # context before letting it displace the later edits.
            lines, clipped = cls._snippet_lines(updated, spans, 0)
            if clipped:
                # One large insertion should not hide every other location.
                lines, _ = cls._snippet_lines(updated, [(s, s) for s, _ in spans], 0)
        if clipped:
            lines.append("... [snippet truncated; use read() for full file]")
        return "\n".join(lines)

    @staticmethod
    def _snippet_lines(
        updated: str, spans: list[tuple[int, int]], context: int,
    ) -> tuple[list[str], bool]:
        # Locate only the windows that will be displayed. Splitting the entire
        # document used to allocate a separate string for every untouched line.
        windows: list[tuple[int, int]] = []
        for start, stop in sorted(spans):
            if stop > start and updated[stop - 1] == "\n":
                stop -= 1
            left = updated.rfind("\n", 0, start)
            right = updated.find("\n", stop)
            for _ in range(context):
                if left >= 0:
                    left = updated.rfind("\n", 0, left)
                if right >= 0:
                    right = updated.find("\n", right + 1)
            lo, hi = left + 1, len(updated) if right < 0 else right + 1
            if lo >= hi:
                continue
            if windows and lo <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
            else:
                windows.append((lo, hi))

        out_lines: list[str] = []
        chars = line_count = cursor = 0
        ln = 1
        truncated = False
        for w_idx, (lo, hi) in enumerate(windows):
            need_sep = w_idx > 0
            ln += updated.count("\n", cursor, lo)
            cursor = lo
            while cursor < hi:
                if line_count >= _EDIT_SNIPPET_MAX_LINES or chars >= _EDIT_SNIPPET_MAX_CHARS:
                    truncated = True
                    break
                end = updated.find("\n", cursor, hi)
                if end < 0:
                    end = hi
                length = end - cursor - int(end > cursor and updated[end - 1] == "\r")
                raw_ln = updated[cursor:cursor + min(length, _READ_LINE_CAP)]
                if length > _READ_LINE_CAP:
                    raw_ln += f" ... [line truncated: {length} chars]"
                formatted = f"{ln:5d} | {raw_ln}"
                cursor = end + 1
                ln += 1
                if line_count > 0 and chars + len(formatted) + 1 > _EDIT_SNIPPET_MAX_CHARS:
                    truncated = True
                    break
                if len(formatted) > _EDIT_SNIPPET_MAX_CHARS:
                    formatted = formatted[: _EDIT_SNIPPET_MAX_CHARS - 24] + " ... [line truncated]"
                if need_sep:
                    out_lines.append("  ...")
                    chars += 6
                    need_sep = False
                out_lines.append(formatted)
                chars += len(formatted) + 1
                line_count += 1
            if truncated:
                break
        return out_lines, truncated

    def _edit_local(self, path_str: str, calls: list[Hunks], *, source: Path) -> tuple[str, bool]:
        scope_err = self._check_write_scope(path_str, None)
        if scope_err is not None:
            return scope_err, True
        path = Path(path_str)
        if not source.is_file():
            return f"error: file not found: {path_str}", True
        raw = source.read_bytes()
        try:
            updated_raw, spans = plan_edits(raw.decode("utf-8"), calls)
        except UnicodeDecodeError:
            return f"edit error ({path_str}): file is not valid UTF-8", True
        except ValueError as exc:
            return f"edit error ({path_str}): {exc} No changes applied.", True

        data = updated_raw.encode("utf-8")
        updated_display = updated_raw
        # read() uses universal newlines. Map offsets for snippets only, leaving
        # the original bytes outside replacement spans exactly as they were.
        if "\r" in updated_display:
            spans = [(s - updated_display.count("\r\n", 0, s), e - updated_display.count("\r\n", 0, e)) for s, e in spans]
            updated_display = updated_display.replace("\r\n", "\n").replace("\r", "\n")
        result = self._edit_result(
            path_str, updated_display, spans, sum(map(len, calls)), len(data), shared=len(calls) > 1
        )
        msg = self._local.replace(path, data, raw, source=source, message=result)
        if msg.startswith(result):
            self._invalidate_in_context_read(source)
            self._record_modification(None, path_str, raw, data)
            syntax_hint = self._check_syntax_hint(path_str, updated_raw, None)
            if syntax_hint:
                msg = f"{msg}\n{syntax_hint}"
        return msg, False

    def _exec_edit_sync(
        self,
        path_str: str,
        hunks: Hunks,
        host: str | None,
        *,
        source: Path | None = None,
    ) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        if not hunks:
            return "error: old_text must be non-empty", True
        target = self._normalize_host(host)
        if target is None:
            return self._edit_local(path_str, [hunks], source=source or Path(path_str).resolve())

        scope_err = self._check_write_scope(path_str, target)
        if scope_err is not None:
            return scope_err, True
        label = f"{target}:{path_str}"
        script = (
            f"p={shlex.quote(path_str)}\n"
            'if [ ! -f "$p" ]; then echo "__MESH_ERR__: file not found: $p"; exit 1; fi\n'
            'cat "$p"\n'
        )
        rc, raw, err = _ssh_run(target, script, timeout_s=20.0)
        if rc != 0 or raw.startswith(b"__MESH_ERR__:"):
            msg = raw.decode("utf-8", errors="replace")
            detail = (msg if raw.startswith(b"__MESH_ERR__:") else (err or msg)).replace("__MESH_ERR__:", "").strip()
            return f"error reading {label}: {detail}", True

        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"edit error ({label}): file is not valid UTF-8; use bash", True

        updated = content
        spans: list[tuple[int, int]] = []
        multi = len(hunks) > 1
        for i, (old_text, new_text) in enumerate(hunks, 1):
            prefix = f"hunk {i} " if multi else ""
            count = updated.count(old_text)
            if count == 0 and "\r\n" in updated and "\r" not in old_text:
                crlf_old = old_text.replace("\n", "\r\n")
                crlf_count = updated.count(crlf_old)
                if crlf_count > 0:
                    old_text = crlf_old
                    new_text = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
                    count = crlf_count
            if count == 0:
                return f"edit error ({label}): {prefix}old_text not found; use read() to inspect exact lines.", True
            if count > 1:
                return (
                    f"edit error ({label}): {prefix}old_text matched {count} times; "
                    "provide more surrounding context so it is unique."
                ), True
            idx = updated.find(old_text)
            old_end = idx + len(old_text)
            new_end = idx + len(new_text)
            delta = len(new_text) - len(old_text)
            adjusted: list[tuple[int, int]] = []
            for s, e in spans:
                if e <= idx:
                    adjusted.append((s, e))
                elif s >= old_end:
                    adjusted.append((s + delta, e + delta))
                else:
                    adjusted.append((min(s, idx), max(e + delta, new_end)))
            adjusted.append((idx, new_end))
            spans = adjusted
            updated = updated[:idx] + new_text + updated[old_end:]

        out_bytes = updated.encode("utf-8")
        err_msg, remote_hint = self._write_remote(path_str, out_bytes, target)
        if err_msg:
            return f"edit error ({label}): {err_msg}", True
        self._record_modification(target, path_str, raw, out_bytes)

        updated_display = updated
        if "\r" in updated_display:
            spans = [(s - updated_display.count("\r\n", 0, s), e - updated_display.count("\r\n", 0, e)) for s, e in spans]
            updated_display = updated_display.replace("\r\n", "\n").replace("\r", "\n")
        msg = self._edit_result(label, updated_display, spans, len(hunks), len(out_bytes))
        syntax_hint = self._check_syntax_hint(path_str, updated, target) or remote_hint
        return (f"{msg}\n{syntax_hint}" if syntax_hint else msg), False

    def _edit_result(
        self, label: str, updated: str, spans: list[tuple[int, int]], count: int, size: int,
        *, shared: bool = False,
    ) -> str:
        if count > 1:
            header = f"Edited {label} atomically ({count} edits, {size} bytes)."
        else:
            start, stop = spans[0]
            if stop > start and updated[stop - 1] == "\n":
                stop -= 1
            start_ln = updated.count("\n", 0, start) + 1
            end_ln = start_ln + updated.count("\n", start, stop)
            header = f"Edited {label} atomically (lines {start_ln}-{end_ln}, {size} bytes)."
        snippet = self._format_edit_snippet(updated, spans, shared=shared)
        return f"{header}\n{snippet}" if snippet else header

    def _exec_write_sync(
        self, path_str: str, content: str, host: str | None, *, source: Path | None = None,
    ) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        target = self._normalize_host(host)
        scope_err = self._check_write_scope(path_str, target)
        if scope_err is not None:
            return scope_err, True
        out_bytes = content.encode("utf-8")
        if target is None:
            resolved = source or Path(path_str).resolve()
            orig_raw: bytes | None = b""
            if not self._is_worker_scratch_only(None, path_str) and not self._is_oracle_artifact(None, path_str):
                if resolved.is_file():
                    try:
                        orig_raw = resolved.read_bytes() if resolved.stat().st_size <= _SNAPSHOT_FILE_CAP else None
                    except OSError:
                        orig_raw = None
            count = content.count("\n") + content.count("\r") - content.count("\r\n")
            count += int(bool(content) and not content.endswith(("\n", "\r")))
            message = f"Wrote {path_str} atomically ({len(out_bytes)} bytes, {count} lines)."
            msg = self._local.replace(Path(path_str), out_bytes, None, source=resolved, message=message)
            if msg.startswith(message):
                self._invalidate_in_context_read(resolved)
                self._record_modification(None, path_str, orig_raw, out_bytes)
                syntax_hint = self._check_syntax_hint(path_str, content, None)
                if syntax_hint:
                    msg = f"{msg}\n{syntax_hint}"
            return msg, False
        label = f"{target}:{path_str}"
        err_msg, remote_hint = self._write_remote(path_str, out_bytes, target)
        if err_msg:
            return f"write error ({label}): {err_msg}", True
        self._record_modification(target, path_str, None, out_bytes)
        msg = f"Wrote {label} atomically ({len(out_bytes)} bytes, {content.count(chr(10)) + 1} lines)."
        syntax_hint = self._check_syntax_hint(path_str, content, target) or remote_hint
        return (f"{msg}\n{syntax_hint}" if syntax_hint else msg), False

    @staticmethod
    def _parse_int(value: Any, default: int, name: str) -> int:
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer, got {value!r}") from exc

    @staticmethod
    def _parse_float(value: Any, default: float, name: str) -> float:
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a number, got {value!r}")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number, got {value!r}") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
        return max(0.0, number)

    def _render_terminal(self, term: _Terminal, text: str, tag: str, *, wait_missed: bool = False) -> str:
        body = self.spill_if_needed(text, tag) if text else "(no new output)"
        code = term.exit_code()
        state = "running" if code is None else f"exited with code {code}"
        extra = " | wait_for timed out" if wait_missed else ""
        return f"{body}\n[session {term.name}: {state}{extra}]"

    async def exec_terminal(self, args: dict[str, Any], tag: str) -> tuple[str, bool]:
        action = args.get("action")
        if action not in _TERMINAL_ACTIONS:
            return f"error: invalid action {action!r} (expected one of: {', '.join(_TERMINAL_ACTIONS)})", True
        if action == "list":
            items = sorted(self._terminals.items())
            if not items:
                return "(no active terminal sessions)", False
            lines = []
            for name, term in items:
                code = term.exit_code()
                state = "running" if code is None else f"exited with code {code}"
                log_path = getattr(term, "log_path", None)
                suffix = f" (log: {log_path})" if log_path else ""
                lines.append(f"- {name}: {state}{suffix}")
            return "\n".join(lines), False
        session = args.get("session")
        if not isinstance(session, str) or not session.strip():
            return "error: session must be a nonempty string", True
        timeout_s = self._parse_float(args.get("timeout_s"), 1.0, "timeout_s")
        raw_flag = args.get("raw", False)
        if not isinstance(raw_flag, bool):
            return f"error: raw must be a boolean, got {raw_flag!r}", True
        wait_fn, wait_err = _compile_wait_for(args.get("wait_for"))
        if wait_err is not None:
            return wait_err, True

        if action == "start":
            return await self._terminal_start(
                session, str(args.get("command") or "bash"), timeout_s, tag, wait_for=wait_fn, raw=raw_flag
            )

        term = self._terminals.get(session)
        if action == "stop":
            if term is None:
                return f"session {session} not found (already stopped)", False
            text = await self._stop_terminal(term)
            return self.spill_if_needed(f"{text}\n[session {session}: stopped]".strip(), tag), False

        if term is None:
            return f"error: unknown session {session!r}", True
        input_text = args.get("input")
        enc_mode = "utf-8"
        if action == "send":
            if not isinstance(input_text, str):
                return "error: send requires string input", True
            raw_enc = args.get("encoding")
            if raw_enc is not None and raw_enc != "":
                if not isinstance(raw_enc, str) or raw_enc.strip().lower() not in ("utf-8", "utf8", "hex"):
                    return f"error: invalid encoding {raw_enc!r} (expected 'utf-8' or 'hex')", True
                enc_mode = "hex" if raw_enc.strip().lower() == "hex" else "utf-8"
        async with term.lock:
            if term.closed or term.closing:
                return f"error: session {session!r} is stopped", True
            sent_line = ""
            if action == "send":
                if term.exit_code() is not None:
                    term.read_available(drain=True)
                    return self._render_terminal(term, term.take(raw=raw_flag), tag) + "\nerror: process has exited; input not sent", True
                if enc_mode == "hex":
                    hex_clean = "".join(input_text.split())
                    if not hex_clean:
                        return "error: hex input must be non-empty", True
                    try:
                        data = bytes.fromhex(hex_clean)
                    except ValueError as exc:
                        return f"error: invalid hex input: {exc}", True
                else:
                    data = input_text.encode("utf-8")
                try:
                    written = await term.write(data, timeout_s)
                except OSError as exc:
                    return f"error: write to session {session!r} failed: {exc}", True
                if written < len(data):
                    return f"error: only {written} bytes of input were accepted by session {session!r}", True
                if enc_mode == "utf-8" and input_text.endswith(("\n", "\r")):
                    sent_line = input_text.replace("\r\n", "\n").replace("\r", "\n")
            matched = await term.wait_output(timeout_s, sent_line=sent_line, wait_for=wait_fn)
            return self._render_terminal(term, term.take(raw=raw_flag), tag, wait_missed=(wait_fn is not None and not matched)), False

    async def _terminal_start(
        self,
        session: str,
        command: str,
        timeout_s: float,
        tag: str,
        *,
        wait_for: Callable[[str], bool] | None = None,
        raw: bool = False,
    ) -> tuple[str, bool]:
        if session in self._terminals or session in self._starting_terminals:
            return f"error: session {session!r} already exists", True
        self._starting_terminals.add(session)
        try:
            return await self._start_terminal(session, command, timeout_s, tag, wait_for=wait_for, raw=raw)
        finally:
            self._starting_terminals.discard(session)

    async def _start_terminal(
        self,
        session: str,
        command: str,
        timeout_s: float,
        tag: str,
        *,
        wait_for: Callable[[str], bool] | None = None,
        raw: bool = False,
    ) -> tuple[str, bool]:
        if os.name != "posix":
            return f"error: terminal requires a POSIX platform with PTY support (os.name={os.name!r})", True
        import fcntl
        import pty
        import termios

        def acquire_controlling_tty() -> None:
            try:
                fcntl.ioctl(0, termios.TIOCSCTTY, 0)
            except OSError:
                pass

        shell = shutil.which("bash") or "/bin/sh"
        master, slave = pty.openpty()
        try:
            env = {**os.environ, "MESH_OUT_DIR": str(self.out_dir)}
            if self._isolate_tmpdir:
                env["TMPDIR"] = str(self.out_dir)
            env.setdefault("TERM", "xterm")
            proc = subprocess.Popen(
                [shell, "-c", command],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
                start_new_session=True,
                preexec_fn=acquire_controlling_tty,
            )
        except OSError as exc:
            os.close(master)
            return f"error: cannot start {command!r}: {exc}", True
        finally:
            os.close(slave)
        os.set_blocking(master, False)
        log_path = self.out_dir / f"term_{_safe_session_name(session)}.log"
        try:
            term = _Terminal(session, proc, master, asyncio.get_running_loop(), log_path=log_path)
        except BaseException:
            _kill_group(proc)
            proc.wait()
            os.close(master)
            raise
        self._terminals[session] = term
        async with term.lock:
            matched = True
            if not term.closing:
                matched = await term.wait_output(timeout_s, wait_for=wait_for)
            return self._render_terminal(term, term.take(raw=raw), tag, wait_missed=(wait_for is not None and not matched)), False

    async def _apply_local_set(self, group: LocalChangeSet, tag: str) -> tuple[str, bool]:
        if self.allowed_tools is not None and any(kind not in self.allowed_tools for kind, _ in group.mutations):
            return "error: document change includes a disallowed tool", True
        if len(group.mutations) == 1:
            kind, args = group.mutations[0]
            return await self.execute(kind, args, tag, planned=group.source)

        raw_path = group.mutations[0][1]["path"]
        path = self._expand_local_path(raw_path)
        calls: list[Hunks] = []
        for kind, args in group.mutations:
            if kind != "edit" or args.get("revert", False) is not False or args["path"] != raw_path or "_parse_error" in args:
                return f"edit error ({path}): conflicting writes, aliases or invalid arguments. No changes applied.", True
            hunks, error = self._parse_edit_hunks(args)
            if error or not hunks:
                return f"{error or 'error: empty edit'}. No changes applied to {path}.", True
            calls.append(hunks)
        try:
            result = await self._local.call(self._edit_local, path, calls, planned=group.source)
        except (OSError, ValueError, RuntimeError) as exc:
            return f"edit error ({path}): {exc}", True
        if not result[1]:
            self._recent_bash.clear()
        return result

    async def execute_local_set(
        self, group: LocalChangeSet, kind: str, args: dict[str, Any], tag: str
    ) -> tuple[str, bool]:
        if group.task is None:
            group.task = asyncio.create_task(self._apply_local_set(group, tag))
        result = await group.task
        if kind.lower() == "read":
            return await self.execute(kind, args, tag, planned=group.source)
        # The first edit gets the full snippet. Do not repeat it for every sibling.
        if args is not group.mutations[0][1] and not result[1]:
            return result[0].split("\n", 1)[0], False
        return result

    async def execute(
        self, tool_name: str, args: dict[str, Any], tag: str, *, planned: Path | None = None,
    ) -> tuple[str, bool]:
        if "_parse_error" in args:
            return f"error: {args['_parse_error']}", True
        name = (tool_name or "").strip().lower()
        if self.allowed_tools is not None and name not in self.allowed_tools:
            allowed = ", ".join(sorted(self.allowed_tools))
            return f"error: tool {tool_name!r} is not allowed in this subagent (available: {allowed})", True
        try:
            if name in ("read", "edit", "write"):
                path_str = args.get("path")
                if not isinstance(path_str, str) or not path_str.strip():
                    return "error: expected a non-empty path string", True
                host = self._normalize_host(args.get("host"))
                if host is None:
                    path_str = self._expand_local_path(path_str)
                if name == "read":
                    offset = self._parse_int(args.get("offset"), 1, "offset")
                    limit = self._parse_int(args.get("limit"), 200, "limit")
                    if host is None:
                        off = max(1, offset or 1)
                        lim = max(1, min(500, limit or 200))
                        spilled = [False]

                        def _render_read(text: str) -> str:
                            rendered = self.spill_if_needed(text, tag)
                            spilled[0] = rendered is not text
                            return rendered

                        out, is_err = await self._local.call(
                            self._local.read_window, path_str, off, lim,
                            _READ_LINE_CAP, _render_read, planned=planned,
                        )
                        if not is_err:
                            self._record_read(None, path_str)
                            resolved = planned or Path(path_str).resolve()
                            rev = self._local._seen.get(resolved)
                            cur_digest = rev.digest if rev is not None else None
                            if self._current_turn > 0 and cur_digest is not None and not spilled[0]:
                                dedup_key = (resolved, off, lim)
                                with self._track_lock:
                                    prev = self._in_context_reads.get(dedup_key)
                                    if prev is not None and prev[0] == cur_digest:
                                        return (
                                            f"[{path_str}: lines {off}-{off + lim - 1} unchanged since turn {prev[1]}; "
                                            "still in context]"
                                        ), False
                                    self._in_context_reads[dedup_key] = (cur_digest, self._current_turn)
                        return out, is_err
                    return await asyncio.to_thread(self._exec_read_sync, path_str, offset, limit, host, tag)
                if name == "edit":
                    revert = args.get("revert", False)
                    if not isinstance(revert, bool):
                        return f"error: revert must be a boolean, got {revert!r}", True
                    if revert:
                        if any(args.get(k) is not None for k in ("old_text", "new_text", "edits")):
                            return "error: specify either revert=true or old_text/edits, not both", True
                        if host is None:
                            out, is_err = await self._local.call(self._revert_local, path_str, planned=planned)
                        else:
                            async with self._path_lock(path_str, host):
                                out, is_err = await asyncio.to_thread(self._exec_revert_sync, path_str, host)
                        if not is_err:
                            self._recent_bash.clear()
                        return out, is_err
                    hunks, parse_err = self._parse_edit_hunks(args)
                    if parse_err is not None or hunks is None:
                        return parse_err or "error: invalid edit arguments", True
                    fn, value = self._exec_edit_sync, hunks
                else:
                    content = args.get("content")
                    if not isinstance(content, str):
                        return "error: content must be a string", True
                    fn, value = self._exec_write_sync, content
                if host is None:
                    out, is_err = await self._local.call(
                        fn, path_str, value, None, overwrite=name == "write", planned=planned,
                    )
                else:
                    async with self._path_lock(path_str, host):
                        out, is_err = await asyncio.to_thread(fn, path_str, value, host)
                if not is_err:
                    self._recent_bash.clear()
                return out, is_err
            if name == "bash":
                raw_pid1 = args.get("allow_pid1")
                allow_pid1 = False if raw_pid1 is None else raw_pid1
                if not isinstance(allow_pid1, bool):
                    return f"error: allow_pid1 must be a boolean, got {allow_pid1!r}", True
                raw_sleep = args.get("allow_long_sleep")
                allow_long_sleep = False if raw_sleep is None else raw_sleep
                if not isinstance(allow_long_sleep, bool):
                    return f"error: allow_long_sleep must be a boolean, got {allow_long_sleep!r}", True
                return await self.exec_bash(
                    str(args.get("command") or ""),
                    self._parse_int(args.get("timeout_s"), 120, "timeout_s"),
                    tag,
                    host=args.get("host"),
                    allow_pid1=allow_pid1,
                    allow_long_sleep=allow_long_sleep,
                )
            if name == "terminal":
                return await self.exec_terminal(args, tag)
            return f"error: unknown tool {tool_name!r} (available: bash, read, edit, write, terminal)", True
        except Exception as exc:
            return f"error: {exc}", True
