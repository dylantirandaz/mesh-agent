from __future__ import annotations

import ast
import asyncio
import base64
import codecs
import difflib
import fnmatch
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
import stat
import subprocess
import tempfile
import threading
from time import monotonic as _monotonic
from typing import Any, Callable
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname
import warnings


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
_BASH_DUP_HISTORY = 8
_READ_LINE_CAP = 2000
_EDIT_SNIPPET_CONTEXT = 2
_EDIT_SNIPPET_MAX_LINES = 30
_EDIT_SNIPPET_MAX_CHARS = 2400
_SUBAGENT_MODES = ("inspect", "worker")
_SNAPSHOT_FILE_CAP = 64 * 1024
_SNAPSHOT_TOTAL_CAP = 256 * 1024
_SEARCH_MODES = ("content", "files", "symbols")
_SEARCH_SKIP_DIRS = (
    ".git",
    "node_modules",
    "vendor",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    ".next",
    "target",
)
_SEARCH_SKIP_SET = frozenset(_SEARCH_SKIP_DIRS)
_SEARCH_MAX_FILE_BYTES = 4 * 1024 * 1024
_SEARCH_DISPLAY_LINE_CAP = 300
_SEARCH_TRACK_CAP = 20
_SYNTAX_CHECK_TIMEOUT_S = 0.2
_MATCH_LINE_RE = re.compile(r"^(.+?):(\d+):(.*)$")
_SYMBOL_RE = (
    r"^[ \t]*("
    r"(async[ \t]+)?def[ \t]+[A-Za-z_][A-Za-z0-9_]*|"
    r"class[ \t]+[A-Za-z_][A-Za-z0-9_]*|"
    r"((export|public|private|protected|static|async|abstract|final)[ \t]+)*function[ \t]+&?[A-Za-z_$][A-Za-z0-9_$]*|"
    r"func[ \t]+(\([^)]*\)[ \t]+)?[A-Za-z_][A-Za-z0-9_]*|"
    r"(pub[ \t]+)?(async[ \t]+)?(fn|struct|enum|trait|impl|interface|type|module)[ \t]+[A-Za-z_][A-Za-z0-9_]*|"
    r"(export[ \t]+)?(const|let|var)[ \t]+[A-Za-z_$][A-Za-z0-9_$]*[ \t]*=[ \t]*(async[ \t]*)?(\(|[A-Za-z_$][A-Za-z0-9_$]*[ \t]*=>)|"
    r"(@[A-Za-z_][A-Za-z0-9_.]*\.(route|get|post|put|delete|patch)|[A-Za-z_][A-Za-z0-9_]*\.(get|post|put|delete|patch|use|all))\("
    r")"
)


MESH_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": (
            "Execute a bash command locally or on an optional SSH host and return combined stdout/stderr "
            "and exit code. Set timeout_s (default 120, no upper limit) per command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command or script to execute."},
                "timeout_s": {"type": "integer", "description": "Command timeout in seconds (default 120, no upper limit)."},
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local execution."},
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
        "name": "search",
        "description": (
            "Search files, content (regex), or symbol/route definitions locally or over SSH. "
            "Auto-skips VCS, dependency/vendor directories, binary files, and minified lines, returning "
            "file-grouped line-numbered results with match counts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(_SEARCH_MODES),
                    "description": "Search mode: 'content' (default, regex search), 'files' (file paths), or 'symbols' (definitions/routes).",
                },
                "pattern": {
                    "type": "string",
                    "description": "Regex pattern to match (required for content; optional filter for files/symbols).",
                },
                "path": {"type": "string", "description": "Directory or file path to search (default '.')."},
                "glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py', '*.js')."},
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local filesystem."},
                "max_results": {"type": "integer", "description": "Maximum matches or files to return (default 100, max 500)."},
            },
            "required": [],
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
            "Launch a fresh-context subagent (parallel calls are supported). Default mode='inspect' is "
            "read-only with bash, read, and search only to inspect separate services, hosts, or codebases in parallel, "
            "or to independently audit your work before finishing. Optional mode='worker' grants bash, read, "
            "search, edit, write, and terminal fenced to a required non-overlapping scope (SSH host or local directory) "
            "for end-to-end audit, edits, and live verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Self-contained investigation, implementation, or verification task for the subagent.",
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum turns for the subagent (default 20 for inspect, 25 for worker; max 35).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(_SUBAGENT_MODES),
                    "description": "Execution mode: 'inspect' (default, read-only) or 'worker' (scope-fenced read/write).",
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

SUBAGENT_ALLOWED_TOOLS: frozenset[str] = frozenset({"bash", "read", "search"})
SUBAGENT_TOOL_DEFS: list[dict[str, Any]] = [t for t in MESH_TOOL_DEFS if t["name"] in SUBAGENT_ALLOWED_TOOLS]
SUBAGENT_WORKER_ALLOWED_TOOLS: frozenset[str] = frozenset({"bash", "read", "search", "edit", "write", "terminal"})
SUBAGENT_WORKER_TOOL_DEFS: list[dict[str, Any]] = [t for t in MESH_TOOL_DEFS if t["name"] in SUBAGENT_WORKER_ALLOWED_TOOLS]


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text) if "\x1b" in text else text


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
_REMOTE_PY_SEARCH = (
    "import fnmatch,os,re,sys\n"
    "root,mode,rx_s,pat_s,glob_s,skips_s,cap_s=sys.argv[1:8]\n"
    "cap=int(cap_s)\n"
    "skips=set(x for x in skips_s.split(',') if x)\n"
    "rx_main=re.compile(rx_s) if mode!='files' else None\n"
    "rx_filt=re.compile(pat_s) if (pat_s and mode in ('files','symbols')) else None\n"
    "def files():\n"
    " if os.path.isfile(root):\n"
    "  if not glob_s or fnmatch.fnmatch(os.path.basename(root),glob_s): yield root\n"
    "  return\n"
    " for dp,dns,fns in os.walk(root):\n"
    "  dns[:]=[d for d in sorted(dns) if d not in skips]\n"
    "  for fn in sorted(fns):\n"
    "   if not glob_s or fnmatch.fnmatch(fn,glob_s): yield os.path.join(dp,fn)\n"
    "n=0\n"
    "for fp in files():\n"
    " if mode=='files':\n"
    "  if rx_filt is None or rx_filt.search(fp):\n"
    "   print(fp); n+=1\n"
    "   if n>=cap: break\n"
    "  continue\n"
    " try:\n"
    "  if os.path.getsize(fp)>4194304: continue\n"
    "  with open(fp,'rb') as bf:\n"
    "   if b'\\x00' in bf.read(4096): continue\n"
    "  with open(fp,'r',encoding='utf-8',errors='replace') as fh:\n"
    "   for lno,ln in enumerate(fh,1):\n"
    "    c=ln.rstrip('\\r\\n')\n"
    "    if len(c)>2000: continue\n"
    "    if rx_main.search(c) and (rx_filt is None or rx_filt.search(c)):\n"
    "     print(f'{fp}:{lno}:{c}'); n+=1\n"
    "     if n>=cap: break\n"
    " except OSError: continue\n"
    " if n>=cap: break\n"
)
_REMOTE_PY_SYM_FILTER = (
    "import re,sys\n"
    "rx=re.compile(sys.argv[1]); cap=int(sys.argv[2]); m_re=re.compile(r'^(.+?):(\\d+):(.*)$'); n=0\n"
    "for ln in sys.stdin:\n"
    " m=m_re.match(ln.rstrip('\\r\\n'))\n"
    " if m and rx.search(m.group(3)):\n"
    "  sys.stdout.write(ln); n+=1\n"
    "  if n>=cap: break\n"
)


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
        self._recent_bash: dict[str, tuple[int, str, int]] = {}
        self._isolate_tmpdir = bool(isolate_tmpdir)
        self._write_scope_label = write_scope.strip() if isinstance(write_scope, str) and write_scope.strip() else None
        # Mechanical Python-level edit/write scope fence (note: bash itself is not kernel-sandboxed).
        self.write_scope: tuple[str, str] | None = _parse_scope(self._write_scope_label) if self._write_scope_label else None
        self._track_lock = threading.Lock()
        self._read_paths: dict[tuple[str, str], None] = {}
        self._modified_paths: dict[tuple[str, str], None] = {}
        self._touched_hosts: dict[str, None] = {}
        self._orig_snapshots: dict[tuple[str, str], bytes | None] = {}
        self._latest_snapshots: dict[tuple[str, str], bytes | None] = {}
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
        with self._track_lock:
            for key in reads:
                self._read_paths.pop(key, None)
                self._read_paths[key] = None
            for h in hosts:
                self._touched_hosts.pop(h, None)
                self._touched_hosts[h] = None
            for key in mods:
                self._modified_paths.pop(key, None)
                self._modified_paths[key] = None
                if key in origs:
                    self._store_snapshot_locked(self._orig_snapshots, "_orig_snapshot_bytes", key, origs[key], overwrite=False)
                if self._checkpoint_active:
                    self._since_checkpoint_mods.pop(key, None)
                    self._since_checkpoint_mods[key] = None
                    if key in origs:
                        self._store_snapshot_locked(
                            self._checkpoint_snapshots, "_checkpoint_snapshot_bytes", key, origs[key], overwrite=False
                        )
                if key in latests:
                    self._store_snapshot_locked(self._latest_snapshots, "_latest_snapshot_bytes", key, latests[key], overwrite=True)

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
        """Stop every terminal session. Safe to call repeatedly."""
        terminals = list(self._terminals.values())
        await asyncio.gather(*(self._stop_terminal(t) for t in terminals), return_exceptions=True)

    async def _stop_terminal(self, term: _Terminal) -> str:
        try:
            return await term.terminate()
        finally:
            if term.closed and self._terminals.get(term.name) is term:
                del self._terminals[term.name]

    def spill_if_needed(self, text: str, tag: str) -> str:
        raw = text.encode("utf-8", errors="replace")
        if len(raw) <= self.output_cap:
            return text
        spill_file = self.out_dir / f"{tag}.log"
        spill_file.write_bytes(raw)
        lines = text.count("\n") + 1
        half = max(1500, (self.output_cap - 512) // 2)
        head = raw[:half].decode("utf-8", errors="replace")
        tail = raw[-half:].decode("utf-8", errors="replace")
        return f"{head}\n\n... [spilled {len(raw)} bytes / {lines} lines to {spill_file}] ...\n\n{tail}"

    @staticmethod
    def _write_bytes(path_str: str, data: bytes, target: str | None) -> str | None:
        if target is None:
            path = Path(os.path.realpath(path_str))
            path.parent.mkdir(parents=True, exist_ok=True)
            st = path.stat() if path.exists() else None
            fd, tmp_name = tempfile.mkstemp(prefix=".mesh-tmp-", dir=str(path.parent))
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                if st is not None:
                    os.chmod(tmp_name, stat.S_IMODE(st.st_mode))
                    if hasattr(os, "chown"):
                        try:
                            os.chown(tmp_name, st.st_uid, st.st_gid)
                        except OSError:
                            pass
                else:
                    os.chmod(tmp_name, 0o644)
                os.replace(tmp_name, path)
                return None
            except Exception as exc:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                return str(exc)

        b64 = base64.b64encode(data).decode("ascii")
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
            'fi\n'
            'mv -f "$tmp" "$p"\n'
        )
        rc, raw_out, err = _ssh_run(target, script, timeout_s=25.0)
        if rc != 0:
            out = raw_out.decode("utf-8", errors="replace").strip()
            err = err.strip()
            detail = f"{out}\n{err}".strip() if (out and err) else (out or err)
            return detail or f"remote write failed (rc={rc})"
        return None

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
        text = raw_text
        if dropped_bytes > 0:
            text = f"{text}\n[output exceeded {_BASH_MAX_BUFFER_BYTES} bytes; {dropped_bytes} trailing bytes dropped]".strip()
        if held_open:
            text = f"{text}\n[a background process still holds stdout; redirect it (>file 2>&1 &) to keep it running reliably]".strip()
        if timed_out:
            text = f"{text}\n[command timed out after {to_s}s]".strip()
        elif rc != 0:
            text = f"{text}\n[exit code {rc}]".strip()
        elif not text.strip():
            text = "(no output, exit code 0)"

        out_hash = hashlib.sha256(raw_bytes)
        if dropped_bytes > 0:
            out_hash.update(f":{dropped_bytes}".encode("ascii"))
        dup_count = self._record_bash_result(dup_key, rc, out_hash.hexdigest())

        notes: list[str] = []
        if not timed_out and elapsed >= 5.0:
            notes.append(f"[elapsed {elapsed:.1f}s]")
        if not timed_out and rc == 0 and elapsed >= 15.0 and not raw_text.strip():
            notes.append(
                "[note: command exited 0 with no output; avoid passive waiting when active inspection, "
                "testing, or next steps remain]"
            )
        if dup_count >= 2:
            notes.append(
                "[note: identical command returned identical output again; change approach or move to "
                "the next step unless waiting on a state change]"
            )
        out = self.spill_if_needed(text, tag)
        if notes:
            out = f"{out}\n" + "\n".join(notes)
        return out, timed_out

    async def exec_bash(
        self,
        command: str,
        timeout_s: int,
        tag: str,
        host: str | None = None,
    ) -> tuple[str, bool]:
        if not command.strip():
            return "error: empty command", True
        to_s = max(1, int(timeout_s or 120))
        target = self._normalize_host(host)
        if target is not None:
            scope_err = self._check_bash_host_scope(target)
            if scope_err is not None:
                return scope_err, True
            self._record_host(target)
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
                dup_key=f"{_normalize_scope_host(target)}\0{command.strip()}",
                raw_bytes=raw_bytes,
                raw_text=raw_text,
                rc=rc,
                timed_out=timed_out,
                to_s=to_s,
                elapsed=elapsed,
                tag=tag,
            )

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
            p = Path(path_str)
            if not p.is_file():
                return f"error: file not found: {path_str}", True
            numbered: list[str] = []
            total = 0
            try:
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    for total, ln in enumerate(fh, 1):
                        if off <= total < off + lim:
                            clean = ln.rstrip("\r\n")
                            if len(clean) > _READ_LINE_CAP:
                                clean = f"{clean[:_READ_LINE_CAP]} ... [line truncated: {len(clean)} chars]"
                            numbered.append(f"{total:5d} | {clean}")
            except Exception as exc:
                return f"error reading {path_str}: {exc}", True
            if numbered:
                hdr = f"[{path_str}: lines {off}-{off + len(numbered) - 1} of {total}]"
            else:
                hdr = f"[{path_str}: no lines in range from {off} (file has {total} lines)]"
            self._record_read(target, path_str)
            return self.spill_if_needed(hdr + ("\n" + "\n".join(numbered) if numbered else ""), tag), False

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
    def _clip_search_line(text: str) -> str:
        clean = text.rstrip("\r\n")
        if len(clean) > _SEARCH_DISPLAY_LINE_CAP:
            return f"{clean[:_SEARCH_DISPLAY_LINE_CAP]} ... [truncated {len(clean)} chars]"
        return clean

    @staticmethod
    def _is_binary_prefix(path: Path) -> bool:
        try:
            with path.open("rb") as fh:
                return b"\x00" in fh.read(4096)
        except OSError:
            return True

    def _search_local_rg(
        self,
        rg_bin: str,
        mode: str,
        regex_str: str,
        filter_re: re.Pattern[str] | None,
        path_str: str,
        glob_str: str | None,
        max_results: int,
    ) -> tuple[list[tuple[str, int, str]], list[str], int, bool]:
        fetch_cap = max(max_results * 4, 2000)
        path_parts = set(Path(path_str).parts)
        cmd = [rg_bin, "--color=never"]
        if not Path(path_str).is_file():
            for d in _SEARCH_SKIP_DIRS:
                if d not in path_parts:
                    cmd.extend(["-g", f"!**/{d}/**"])
        if glob_str:
            cmd.extend(["-g", glob_str])
        if mode == "files":
            cmd.extend(["--files", "--", path_str])
        else:
            cmd.extend(["--no-heading", "--with-filename", "--line-number", f"--max-columns={_READ_LINE_CAP}", "-e", regex_str, "--", path_str])
        proc = subprocess.run(cmd, capture_output=True, timeout=20.0, stdin=subprocess.DEVNULL)
        if proc.returncode not in (0, 1):
            err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(err or f"rg failed (rc={proc.returncode})")
        raw_lines = (proc.stdout or b"").decode("utf-8", errors="replace").splitlines()
        if mode == "files":
            files: list[str] = []
            total = 0
            capped = False
            for ln in raw_lines:
                p = ln.strip()
                if not p:
                    continue
                if filter_re is not None and not filter_re.search(p):
                    continue
                total += 1
                if len(files) < max_results:
                    files.append(p)
                if total >= fetch_cap:
                    capped = True
                    break
            return [], files, total, capped
        matches: list[tuple[str, int, str]] = []
        total = 0
        capped = False
        for ln in raw_lines:
            m = _MATCH_LINE_RE.match(ln)
            if not m:
                continue
            fpath, lno_s, body = m.group(1), m.group(2), m.group(3)
            if body == "[Omitted long matching line]" or len(body) > _READ_LINE_CAP:
                continue
            if filter_re is not None and not filter_re.search(body):
                continue
            total += 1
            if len(matches) < max_results:
                matches.append((fpath, int(lno_s), body))
            if total >= fetch_cap:
                capped = True
                break
        return matches, [], total, capped

    def _search_local_python(
        self,
        mode: str,
        regex_obj: re.Pattern[str] | None,
        filter_re: re.Pattern[str] | None,
        root: Path,
        glob_str: str | None,
        max_results: int,
    ) -> tuple[list[tuple[str, int, str]], list[str], int, bool]:
        fetch_cap = max(max_results * 4, 2000)

        def iter_files():
            if root.is_file():
                if not glob_str or fnmatch.fnmatch(root.name, glob_str):
                    yield root
                return
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in sorted(dirnames) if d not in _SEARCH_SKIP_SET]
                for fname in sorted(filenames):
                    if glob_str and not fnmatch.fnmatch(fname, glob_str):
                        continue
                    yield Path(dirpath) / fname

        if mode == "files":
            files: list[str] = []
            total = 0
            capped = False
            for fp in iter_files():
                p_str = str(fp)
                if filter_re is not None and not filter_re.search(p_str):
                    continue
                total += 1
                if len(files) < max_results:
                    files.append(p_str)
                if total >= fetch_cap:
                    capped = True
                    break
            return [], files, total, capped

        matches: list[tuple[str, int, str]] = []
        total = 0
        capped = False
        for fp in iter_files():
            try:
                if fp.stat().st_size > _SEARCH_MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            if self._is_binary_prefix(fp):
                continue
            try:
                with fp.open("r", encoding="utf-8", errors="replace") as fh:
                    for lno, ln in enumerate(fh, 1):
                        clean = ln.rstrip("\r\n")
                        if len(clean) > _READ_LINE_CAP:
                            continue
                        if regex_obj is not None and not regex_obj.search(clean):
                            continue
                        if filter_re is not None and not filter_re.search(clean):
                            continue
                        total += 1
                        if len(matches) < max_results:
                            matches.append((str(fp), lno, clean))
                        if total >= fetch_cap:
                            capped = True
                            break
            except OSError:
                continue
            if capped:
                break
        return matches, [], total, capped

    def _search_remote(
        self,
        target: str,
        mode: str,
        regex_str: str,
        pattern: str | None,
        filter_re: re.Pattern[str] | None,
        path_str: str,
        glob_str: str | None,
        max_results: int,
    ) -> tuple[list[tuple[str, int, str]], list[str], int, bool]:
        fetch_cap = max(max_results * 4, 2000)
        limit_n = fetch_cap + 1
        path_parts = set(posixpath.normpath(path_str).split("/"))
        skip_dirs = [d for d in _SEARCH_SKIP_DIRS if d not in path_parts]
        rg_skips = " ".join(f"-g {shlex.quote(f'!**/{d}/**')}" for d in skip_dirs)
        find_prunes = " -o ".join(f"-name {shlex.quote(d)}" for d in skip_dirs)
        find_prune_expr = f"\\( {find_prunes} \\) -prune -o " if find_prunes else ""
        rg_glob = f" -g {shlex.quote(glob_str)}" if glob_str else ""
        find_glob = f" -name {shlex.quote(glob_str)}" if glob_str else ""
        py_search_call = (
            f"python3 -c {shlex.quote(_REMOTE_PY_SEARCH)} "
            f'"$p" {shlex.quote(mode)} {shlex.quote(regex_str)} {shlex.quote(pattern or "")} '
            f'{shlex.quote(glob_str or "")} {shlex.quote(",".join(skip_dirs))} {limit_n}'
        )
        awk_sym_body = (
            'awk -v pat="$pat" \'length($0)<=' + str(_READ_LINE_CAP + 256) + ' '
            '{if (match($0, /:[0-9]+:/)) {b=substr($0, RSTART+RLENGTH); if (b ~ pat) print $0}}\''
        )
        pcre_only = bool(re.search(r"\(\?|\\[dDsSwW]", regex_str if mode != "files" else (pattern or "")))
        pcre_guard = (
            'if [ "$gmode" = "-E" ]; then '
            'echo "__MESH_ERR__: remote grep regex error: host lacks rg/python3/grep -P for PCRE syntax; use POSIX ERE"; exit 1; '
            'fi; '
            if pcre_only
            else ""
        )
        if mode == "files":
            rg_pat = f' | rg --color=never -e {shlex.quote(pattern)} 2>/dev/null' if pattern else ""
            grep_pat = f' | grep $gmode -e {shlex.quote(pattern)} 2>/dev/null' if pattern else ""
            posix_validate = (
                f'{pcre_guard}'
                f'err=$(printf "" | grep $gmode -e {shlex.quote(pattern)} 2>&1); '
                f'if [ $? -gt 1 ]; then echo "__MESH_ERR__: remote grep regex error: $err"; exit 1; fi; '
                if pattern
                else ""
            )
            search_cmd = (
                f'if command -v rg >/dev/null 2>&1; then '
                f'rg --files --color=never {rg_skips}{rg_glob} -- "$p" 2>/dev/null{rg_pat} | head -n {limit_n} || true; '
                f'elif command -v python3 >/dev/null 2>&1; then '
                f'{py_search_call}; '
                f'else '
                f'gmode="-E"; printf "123\\n" | grep -P \'\\d+\' >/dev/null 2>&1 && gmode="-P"; '
                f'{posix_validate}'
                f'find "$p" {find_prune_expr}-type f{find_glob} -print 2>/dev/null{grep_pat} | head -n {limit_n} || true; '
                f'fi\n'
            )
        else:
            if mode == "symbols" and pattern:
                rg_body_pipe = (
                    f' | if command -v python3 >/dev/null 2>&1; then '
                    f'python3 -c {shlex.quote(_REMOTE_PY_SYM_FILTER)} "$pat" {limit_n}; '
                    f'else {awk_sym_body} | head -n {limit_n}; fi'
                )
                posix_post = f' | {awk_sym_body} | head -n {limit_n}'
            else:
                rg_body_pipe = f' | head -n {limit_n}'
                posix_post = f' | awk \'length($0)<={_READ_LINE_CAP + 256}\' | head -n {limit_n}'
            search_cmd = (
                f're={shlex.quote(regex_str)}\n'
                f'pat={shlex.quote(pattern or "")}\n'
                f'if command -v rg >/dev/null 2>&1; then '
                f'err=$(printf "" | rg --color=never -e "$re" 2>&1); '
                f'if [ $? -gt 1 ]; then echo "__MESH_ERR__: remote rg regex error: $err"; exit 1; fi; '
                f'rg --no-heading --with-filename --line-number --color=never --max-columns={_READ_LINE_CAP} '
                f'{rg_skips}{rg_glob} -e "$re" -- "$p" 2>/dev/null{rg_body_pipe} || true; '
                f'elif command -v python3 >/dev/null 2>&1; then '
                f'{py_search_call}; '
                f'else '
                f'gmode="-E"; printf "123\\n" | grep -P \'\\d+\' >/dev/null 2>&1 && gmode="-P"; '
                f'{pcre_guard}'
                f'gflag=""; printf "" | grep -I "" >/dev/null 2>&1; [ $? -le 1 ] && gflag="-I"; '
                f'err=$(printf "" | grep $gmode -e "$re" 2>&1); '
                f'if [ $? -gt 1 ]; then echo "__MESH_ERR__: remote grep regex error: $err"; exit 1; fi; '
                f'find "$p" {find_prune_expr}-type f{find_glob} '
                f'-exec grep $gmode -nH $gflag -e "$re" -- {{}} + 2>/dev/null{posix_post} || true; '
                f'fi\n'
            )
        script = (
            f"p={shlex.quote(path_str)}\n"
            'if [ ! -e "$p" ]; then echo "__MESH_ERR__: path not found: $p"; exit 1; fi\n'
            + search_cmd
        )
        rc, raw_out, err = _ssh_run(target, script, timeout_s=25.0)
        out = raw_out.decode("utf-8", errors="replace")
        if rc != 0 or out.startswith("__MESH_ERR__:"):
            detail = (out if out.startswith("__MESH_ERR__:") else (err or out)).replace("__MESH_ERR__:", "").strip()
            raise RuntimeError(detail or f"remote search failed (rc={rc})")
        raw_lines = out.splitlines()
        capped = len(raw_lines) > fetch_cap
        if capped:
            raw_lines = raw_lines[:fetch_cap]
        if mode == "files":
            files = [ln.strip() for ln in raw_lines if ln.strip() and (filter_re is None or filter_re.search(ln.strip()))]
            return [], files[:max_results], len(files), capped
        matches: list[tuple[str, int, str]] = []
        total = 0
        for ln in raw_lines:
            m = _MATCH_LINE_RE.match(ln)
            if not m:
                continue
            fpath, lno_s, body = m.group(1), m.group(2), m.group(3)
            if body == "[Omitted long matching line]" or len(body) > _READ_LINE_CAP:
                continue
            if filter_re is not None and not filter_re.search(body):
                continue
            total += 1
            if len(matches) < max_results:
                matches.append((fpath, int(lno_s), body))
        return matches, [], total, capped

    def _exec_search_sync(
        self,
        mode: str,
        pattern: str | None,
        path_str: str,
        glob_str: str | None,
        host: str | None,
        max_results: int,
        tag: str,
    ) -> tuple[str, bool]:
        m = (mode or "content").strip().lower()
        if m not in _SEARCH_MODES:
            return f"error: invalid search mode {mode!r} (expected one of: {', '.join(_SEARCH_MODES)})", True
        pat = pattern.strip() if isinstance(pattern, str) and pattern.strip() else None
        if m == "content" and not pat:
            return "error: search mode='content' requires a non-empty pattern", True
        compiled_pat: re.Pattern[str] | None = None
        if pat is not None:
            try:
                compiled_pat = re.compile(pat)
            except re.error as exc:
                return f"error: invalid regex pattern {pat!r}: {exc}", True
        lim = max(1, min(500, int(max_results or 100)))
        search_path = path_str.strip() if isinstance(path_str, str) and path_str.strip() else "."
        g_filter = glob_str.strip() if isinstance(glob_str, str) and glob_str.strip() else None
        target = self._normalize_host(host)
        label = search_path if target is None else f"{target}:{search_path}"

        regex_str = pat if m == "content" else _SYMBOL_RE
        regex_obj = compiled_pat if m == "content" else re.compile(_SYMBOL_RE)
        filter_re = compiled_pat if m in ("files", "symbols") else None

        try:
            if target is None:
                root = Path(search_path)
                if not root.exists():
                    return f"error: path not found: {search_path}", True
                rg_bin = shutil.which("rg")
                if rg_bin:
                    matches, files, total, capped = self._search_local_rg(
                        rg_bin, m, regex_str or "", filter_re, search_path, g_filter, lim
                    )
                else:
                    matches, files, total, capped = self._search_local_python(
                        m, regex_obj if m != "files" else None, filter_re, root, g_filter, lim
                    )
            else:
                self._record_host(target)
                matches, files, total, capped = self._search_remote(
                    target, m, regex_str or "", pat, filter_re, search_path, g_filter, lim
                )
        except Exception as exc:
            return f"error searching {label}: {exc}", True

        total_str = f"{total}+" if capped else str(total)
        if m == "files":
            if not files:
                return f"[search files {label}: 0 files]", False
            if target is None and Path(search_path).is_file():
                self._record_read(target, search_path)
            hdr = f"[search files {label}: {len(files)}/{total_str} files]"
            return self.spill_if_needed(hdr + "\n" + "\n".join(files), tag), False

        if not matches:
            return f"[search {m} {label}: 0 matches]", False

        grouped: dict[str, list[tuple[int, str]]] = {}
        for fpath, lno, body in matches:
            grouped.setdefault(fpath, []).append((lno, body))
        for tracked_idx, fpath in enumerate(grouped):
            if tracked_idx >= _SEARCH_TRACK_CAP:
                break
            self._record_read(target, fpath)

        hdr = f"[search {m} {label}: {len(matches)}/{total_str} matches across {len(grouped)} files]"
        out_lines = [hdr]
        for fpath, entries in grouped.items():
            out_lines.append(f"{fpath}:")
            for lno, body in entries:
                out_lines.append(f"{lno:5d} | {self._clip_search_line(body)}")
        return self.spill_if_needed("\n".join(out_lines), tag), False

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

    def _exec_revert_sync(self, path_str: str, host: str | None) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        target = self._normalize_host(host)
        scope_err = self._check_write_scope(path_str, target)
        if scope_err is not None:
            return scope_err, True
        label = path_str if target is None else f"{target}:{path_str}"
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
        err_msg = self._write_bytes(path_str, orig, target)
        if err_msg:
            return f"revert error ({label}): {err_msg}", True
        if target is not None:
            self._record_host(target)
        with self._track_lock:
            self._store_snapshot_locked(self._latest_snapshots, "_latest_snapshot_bytes", key, orig, overwrite=True)
            if self._checkpoint_active:
                self._since_checkpoint_mods.pop(key, None)
                self._since_checkpoint_mods[key] = None
        return f"Reverted {label} to original snapshot ({len(orig)} bytes).", False

    @staticmethod
    def _parse_edit_hunks(args: dict[str, Any]) -> tuple[list[tuple[str, str]] | None, str | None]:
        raw_edits = args.get("edits")
        has_single = "old_text" in args or "new_text" in args
        if raw_edits is not None:
            if has_single and (args.get("old_text") is not None or args.get("new_text") is not None):
                return None, "error: specify either old_text/new_text or edits, not both"
            if not isinstance(raw_edits, list) or not raw_edits:
                return None, "error: edits must be a non-empty list of {old_text, new_text} objects"
            hunks: list[tuple[str, str]] = []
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
        if new_text is None:
            new_text = ""
        elif not isinstance(new_text, str):
            return None, "error: new_text must be a string"
        return [(old_text, new_text)], None

    @staticmethod
    def _format_edit_snippet(updated: str, line_spans: list[tuple[int, int]]) -> str:
        raw_lines = updated.split("\n")
        if raw_lines and raw_lines[-1] == "":
            raw_lines.pop()
        all_lines = [ln[:-1] if ln.endswith("\r") else ln for ln in raw_lines]
        if not all_lines or not line_spans:
            return ""
        total = len(all_lines)
        windows: list[tuple[int, int]] = []
        for s_ln, e_ln in sorted(line_spans):
            lo = max(1, s_ln - _EDIT_SNIPPET_CONTEXT)
            hi = min(total, e_ln + _EDIT_SNIPPET_CONTEXT)
            if lo > hi:
                continue
            if windows and lo <= windows[-1][1] + 1:
                windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
            else:
                windows.append((lo, hi))
        out_lines: list[str] = []
        chars = 0
        line_count = 0
        truncated = False
        for w_idx, (lo, hi) in enumerate(windows):
            need_sep = w_idx > 0
            for ln in range(lo, hi + 1):
                if line_count >= _EDIT_SNIPPET_MAX_LINES or chars >= _EDIT_SNIPPET_MAX_CHARS:
                    truncated = True
                    break
                raw_ln = all_lines[ln - 1]
                if len(raw_ln) > _READ_LINE_CAP:
                    raw_ln = f"{raw_ln[:_READ_LINE_CAP]} ... [line truncated: {len(raw_ln)} chars]"
                formatted = f"{ln:5d} | {raw_ln}"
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
        if truncated:
            out_lines.append("... [snippet truncated; use read() for full file]")
        return "\n".join(out_lines)

    def _exec_edit_sync(
        self,
        path_str: str,
        hunks: list[tuple[str, str]],
        host: str | None,
    ) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        if not hunks:
            return "error: old_text must be non-empty", True
        target = self._normalize_host(host)
        scope_err = self._check_write_scope(path_str, target)
        if scope_err is not None:
            return scope_err, True

        if target is None:
            p = Path(path_str)
            if not p.is_file():
                return f"error: file not found: {path_str}", True
            label = path_str
            try:
                raw = p.read_bytes()
            except Exception as exc:
                return f"error reading {path_str}: {exc}", True
        else:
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
        err_msg = self._write_bytes(path_str, out_bytes, target)
        if err_msg:
            return f"edit error ({label}): {err_msg}", True
        self._record_modification(target, path_str, raw, out_bytes)

        line_spans: list[tuple[int, int]] = []
        for s, e in spans:
            start_ln = updated[:s].count("\n") + 1
            end_pos = e - 1 if (e > s and updated[e - 1] == "\n") else e
            end_ln = max(start_ln, updated[:end_pos].count("\n") + 1)
            line_spans.append((start_ln, end_ln))

        if multi:
            header = f"Edited {label} atomically ({len(hunks)} edits, {len(out_bytes)} bytes)."
        else:
            start_ln, end_ln = line_spans[0] if line_spans else (1, 1)
            header = f"Edited {label} atomically (lines {start_ln}-{end_ln}, {len(out_bytes)} bytes)."
        snippet = self._format_edit_snippet(updated, line_spans)
        syntax_hint = self._check_syntax_hint(path_str, updated, target)
        parts = [header]
        if snippet:
            parts.append(snippet)
        if syntax_hint:
            parts.append(syntax_hint)
        return "\n".join(parts), False

    def _exec_write_sync(self, path_str: str, content: str, host: str | None) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        target = self._normalize_host(host)
        scope_err = self._check_write_scope(path_str, target)
        if scope_err is not None:
            return scope_err, True
        orig_raw: bytes | None = b"" if target is None else None
        if target is None and not self._is_worker_scratch_only(None, path_str):
            p = Path(os.path.realpath(path_str))
            if p.is_file():
                try:
                    orig_raw = p.read_bytes() if p.stat().st_size <= _SNAPSHOT_FILE_CAP else None
                except OSError:
                    orig_raw = None
        out_bytes = content.encode("utf-8")
        label = path_str if target is None else f"{target}:{path_str}"
        err_msg = self._write_bytes(path_str, out_bytes, target)
        if err_msg:
            return f"write error ({label}): {err_msg}", True
        self._record_modification(target, path_str, orig_raw, out_bytes)
        msg = f"Wrote {label} atomically ({len(out_bytes)} bytes, {content.count(chr(10)) + 1} lines)."
        syntax_hint = self._check_syntax_hint(path_str, content, target)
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

    async def execute(self, tool_name: str, args: dict[str, Any], tag: str) -> tuple[str, bool]:
        if "_parse_error" in args:
            return f"error: {args['_parse_error']}", True
        name = (tool_name or "").strip().lower()
        if self.allowed_tools is not None and name not in self.allowed_tools:
            allowed = ", ".join(sorted(self.allowed_tools))
            return f"error: tool {tool_name!r} is not allowed in this subagent (available: {allowed})", True
        try:
            if name == "read":
                return await asyncio.to_thread(
                    self._exec_read_sync,
                    str(args.get("path") or ""),
                    self._parse_int(args.get("offset"), 1, "offset"),
                    self._parse_int(args.get("limit"), 200, "limit"),
                    args.get("host"),
                    tag,
                )
            if name == "search":
                return await asyncio.to_thread(
                    self._exec_search_sync,
                    str(args.get("mode") or "content"),
                    args.get("pattern") if args.get("pattern") is None else str(args.get("pattern")),
                    str(args.get("path") or "."),
                    args.get("glob") if args.get("glob") is None else str(args.get("glob")),
                    args.get("host"),
                    self._parse_int(args.get("max_results"), 100, "max_results"),
                    tag,
                )
            if name == "edit":
                path_str = str(args.get("path") or "")
                if not path_str.strip():
                    return "error: empty path", True
                revert = args.get("revert", False)
                if not isinstance(revert, bool):
                    return f"error: revert must be a boolean, got {revert!r}", True
                host = args.get("host")
                if revert:
                    if any(args.get(k) is not None for k in ("old_text", "new_text", "edits")):
                        return "error: specify either revert=true or old_text/edits, not both", True
                    async with self._path_lock(path_str, host):
                        out, is_err = await asyncio.to_thread(self._exec_revert_sync, path_str, host)
                    if not is_err:
                        self._recent_bash.clear()
                    return out, is_err
                hunks, parse_err = self._parse_edit_hunks(args)
                if parse_err is not None or hunks is None:
                    return parse_err or "error: invalid edit arguments", True
                async with self._path_lock(path_str, host):
                    out, is_err = await asyncio.to_thread(self._exec_edit_sync, path_str, hunks, host)
                if not is_err:
                    self._recent_bash.clear()
                return out, is_err
            if name == "write":
                path_str = str(args.get("path") or "")
                if not path_str.strip():
                    return "error: empty path", True
                host = args.get("host")
                async with self._path_lock(path_str, host):
                    out, is_err = await asyncio.to_thread(
                        self._exec_write_sync,
                        path_str,
                        str(args.get("content") or ""),
                        host,
                    )
                if not is_err:
                    self._recent_bash.clear()
                return out, is_err
            if name == "bash":
                return await self.exec_bash(
                    str(args.get("command") or ""),
                    self._parse_int(args.get("timeout_s"), 120, "timeout_s"),
                    tag,
                    host=args.get("host"),
                )
            if name == "terminal":
                return await self.exec_terminal(args, tag)
            return f"error: unknown tool {tool_name!r} (available: bash, read, search, edit, write, terminal)", True
        except Exception as exc:
            return f"error: {exc}", True
