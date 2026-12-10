from __future__ import annotations

import asyncio
import base64
import codecs
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
from typing import Any


_TERMINAL_ACTIONS = ("start", "send", "poll", "stop")
_TERMINAL_BACKLOG = 256 * 1024  # reader pauses (kernel PTY buffer applies backpressure) beyond this
_TERMINAL_QUIET_S = 0.05  # output-free interval that ends a wait once some output arrived


MESH_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": (
            "Execute a bash command and return combined stdout/stderr and exit code. "
            "Set timeout_s (default 120, no upper limit) per command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command or script to execute."},
                "timeout_s": {"type": "integer", "description": "Command timeout in seconds (default 120, no upper limit)."},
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
            "Atomically replace one unique exact substring in a file while preserving ownership and permissions. "
            "Optionally set host to edit over SSH."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to edit."},
                "old_text": {"type": "string", "description": "Exact unique substring to replace."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "host": {"type": "string", "description": "Optional SSH host (or user@host); omit for local filesystem."},
            },
            "required": ["path", "old_text", "new_text"],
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
            "(include a trailing newline yourself); poll returns only new output; stop kills the session's "
            "process group. timeout_s is the maximum time to wait for output, not a process lifetime."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(_TERMINAL_ACTIONS), "description": "Operation to perform."},
                "session": {"type": "string", "description": "Caller-chosen nonempty session name."},
                "command": {"type": "string", "description": "For start: command to run (default bash)."},
                "input": {"type": "string", "description": "For send: literal text to write; no newline is added."},
                "timeout_s": {"type": "number", "description": "Maximum seconds to wait for output (default 1)."},
            },
            "required": ["action", "session"],
        },
    },
]


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass


async def _pump(stream: asyncio.StreamReader | None, chunks: list[bytes]) -> None:
    if stream is None:
        return
    while chunk := await stream.read(65536):
        chunks.append(chunk)


def _ssh_run(target: str, script: str, timeout_s: float = 20.0) -> tuple[int, bytes, str]:
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, "sh", "-s"],
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout or b"", (proc.stderr or b"").decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return 124, b"", f"ssh timeout after {timeout_s:.0f}s"
    except Exception as exc:
        return 1, b"", f"ssh error: {exc}"


class _Terminal:
    """One PTY-backed process. Output is buffered (bounded) until a call takes it."""

    def __init__(self, name: str, proc: subprocess.Popen[bytes], master: int, loop: asyncio.AbstractEventLoop) -> None:
        self.name = name
        self.proc = proc
        self.master = master
        self.loop = loop
        self.lock = asyncio.Lock()
        self.activity = asyncio.Event()
        self.pending = bytearray()
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.eof = False
        self.paused = False
        self.closing = False
        self.closed = False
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

    async def wait_output(self, timeout_s: float) -> None:
        """Wait up to timeout_s for output; once output arrives, return after a short quiet period."""
        deadline = self.loop.time() + timeout_s
        self.read_available(drain=True)
        while not self.closing:
            if self.exit_code() is not None:
                self.read_available(drain=True)
                return
            remaining = deadline - self.loop.time()
            if remaining <= 0 or len(self.pending) >= _TERMINAL_BACKLOG:
                return
            have_output = bool(self.pending)
            self.activity.clear()
            try:
                await asyncio.wait_for(
                    self.activity.wait(), timeout=min(remaining, _TERMINAL_QUIET_S if have_output else 0.05)
                )
            except asyncio.TimeoutError:
                if have_output:
                    return

    def take(self) -> str:
        data = bytes(self.pending)
        self.pending.clear()
        if self.paused and not self.eof:
            self.paused = False
            try:
                self.loop.add_reader(self.master, self.read_available)
            except (OSError, ValueError, RuntimeError):
                pass
        return self.decoder.decode(data, final=self.eof and not self.pending)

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
    def __init__(self, *, out_dir: Path, output_cap: int = 16384) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.output_cap = max(4096, int(output_cap))
        self._terminals: dict[str, _Terminal] = {}
        self._starting_terminals: set[str] = set()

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

    async def exec_bash(self, command: str, timeout_s: int, tag: str) -> tuple[str, bool]:
        if not command.strip():
            return "error: empty command", True
        to_s = max(1, int(timeout_s or 120))
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.STDOUT,
            "env": {**os.environ, "MESH_OUT_DIR": str(self.out_dir)},
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
        try:
            proc = await asyncio.create_subprocess_exec("bash", "-c", command, **kwargs)
        except FileNotFoundError:
            proc = await asyncio.create_subprocess_shell(command, **kwargs)

        chunks: list[bytes] = []
        reader = asyncio.create_task(_pump(proc.stdout, chunks))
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

        text = b"".join(chunks).decode("utf-8", errors="replace") if chunks else ""
        rc = -1 if timed_out else (proc.returncode or 0)
        if held_open:
            text = f"{text}\n[a background process still holds stdout; redirect it (>file 2>&1 &) to keep it running reliably]".strip()
        if timed_out:
            text = f"{text}\n[command timed out after {to_s}s]".strip()
        elif rc != 0:
            text = f"{text}\n[exit code {rc}]".strip()
        elif not text.strip():
            text = "(no output, exit code 0)"
        return self.spill_if_needed(text, tag), (timed_out or rc != 0)

    def _exec_read_sync(self, path_str: str, offset: int, limit: int, host: str | None, tag: str) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        off = max(1, int(offset or 1))
        lim = max(1, min(500, int(limit or 200)))
        target = host.strip() if host and str(host).strip() else None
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
                            numbered.append(f"{total:5d} | {clean}")
            except Exception as exc:
                return f"error reading {path_str}: {exc}", True
            hdr = f"[{path_str}: lines {off}-{min(total, off + len(numbered) - 1)} of {total}]"
            return self.spill_if_needed(hdr + "\n" + "\n".join(numbered), tag), False

        end = off + lim - 1
        script = (
            f"p={shlex.quote(path_str)}\n"
            'if [ ! -f "$p" ]; then echo "__MESH_ERR__: file not found: $p"; exit 1; fi\n'
            'tot=$(wc -l < "$p" 2>/dev/null || echo 0)\n'
            'echo "__MESH_TOTAL__ $tot"\n'
            f'awk \'NR>={off} && NR<={end} {{printf "%5d | %s\\n", NR, $0}}\' "$p"\n'
        )
        rc, raw_out, err = _ssh_run(target, script, timeout_s=20.0)
        out = raw_out.decode("utf-8", errors="replace")
        if rc != 0 or out.startswith("__MESH_ERR__:"):
            detail = (out if out.startswith("__MESH_ERR__:") else (err or out)).replace("__MESH_ERR__:", "").strip()
            return f"error reading {target}:{path_str}: {detail}", True
        lines = out.splitlines()
        total, body = "?", lines
        if lines and lines[0].startswith("__MESH_TOTAL__ "):
            total = lines[0].split(" ", 1)[1].strip()
            body = lines[1:]
        hdr = f"[{target}:{path_str}: lines {off}-{off + max(0, len(body) - 1)} of {total}]"
        return self.spill_if_needed(hdr + "\n" + "\n".join(body), tag), False

    def _exec_edit_sync(self, path_str: str, old_text: str, new_text: str, host: str | None) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        if not old_text:
            return "error: old_text must be non-empty", True
        target = host.strip() if host and str(host).strip() else None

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

        count = content.count(old_text)
        if count == 0:
            return f"edit error ({label}): old_text not found; use read() to inspect exact lines.", True
        if count > 1:
            return f"edit error ({label}): old_text matched {count} times; provide more surrounding context so it is unique.", True

        idx = content.find(old_text)
        updated = content[:idx] + new_text + content[idx + len(old_text) :]
        out_bytes = updated.encode("utf-8")
        err_msg = self._write_bytes(path_str, out_bytes, target)
        if err_msg:
            return f"edit error ({label}): {err_msg}", True

        start_ln = content[:idx].count("\n") + 1
        end_ln = start_ln + new_text.count("\n")
        return f"Edited {label} atomically (lines {start_ln}-{end_ln}, {len(out_bytes)} bytes).", False

    def _exec_write_sync(self, path_str: str, content: str, host: str | None) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        target = host.strip() if host and str(host).strip() else None
        out_bytes = content.encode("utf-8")
        label = path_str if target is None else f"{target}:{path_str}"
        err_msg = self._write_bytes(path_str, out_bytes, target)
        if err_msg:
            return f"write error ({label}): {err_msg}", True
        return f"Wrote {label} atomically ({len(out_bytes)} bytes, {content.count(chr(10)) + 1} lines).", False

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

    def _render_terminal(self, term: _Terminal, text: str, tag: str) -> str:
        body = self.spill_if_needed(text, tag) if text else "(no new output)"
        code = term.exit_code()
        state = "running" if code is None else f"exited with code {code}"
        return f"{body}\n[session {term.name}: {state}]"

    async def exec_terminal(self, args: dict[str, Any], tag: str) -> tuple[str, bool]:
        action = args.get("action")
        if action not in _TERMINAL_ACTIONS:
            return f"error: invalid action {action!r} (expected one of: {', '.join(_TERMINAL_ACTIONS)})", True
        session = args.get("session")
        if not isinstance(session, str) or not session.strip():
            return "error: session must be a nonempty string", True
        timeout_s = self._parse_float(args.get("timeout_s"), 1.0, "timeout_s")

        if action == "start":
            return await self._terminal_start(session, str(args.get("command") or "bash"), timeout_s, tag)

        term = self._terminals.get(session)
        if action == "stop":
            if term is None:
                return f"session {session} not found (already stopped)", False
            text = await self._stop_terminal(term)
            return self.spill_if_needed(f"{text}\n[session {session}: stopped]".strip(), tag), False

        if term is None:
            return f"error: unknown session {session!r}", True
        input_text = args.get("input")
        if action == "send" and not isinstance(input_text, str):
            return "error: send requires string input", True
        async with term.lock:
            if term.closed or term.closing:
                return f"error: session {session!r} is stopped", True
            if action == "send":
                if term.exit_code() is not None:
                    term.read_available(drain=True)
                    return self._render_terminal(term, term.take(), tag) + "\nerror: process has exited; input not sent", True
                data = input_text.encode("utf-8")
                try:
                    written = await term.write(data, timeout_s)
                except OSError as exc:
                    return f"error: write to session {session!r} failed: {exc}", True
                if written < len(data):
                    return f"error: only {written} bytes of input were accepted by session {session!r}", True
            await term.wait_output(timeout_s)
            return self._render_terminal(term, term.take(), tag), False

    async def _terminal_start(self, session: str, command: str, timeout_s: float, tag: str) -> tuple[str, bool]:
        if session in self._terminals or session in self._starting_terminals:
            return f"error: session {session!r} already exists", True
        self._starting_terminals.add(session)
        try:
            return await self._start_terminal(session, command, timeout_s, tag)
        finally:
            self._starting_terminals.discard(session)

    async def _start_terminal(self, session: str, command: str, timeout_s: float, tag: str) -> tuple[str, bool]:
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
        try:
            term = _Terminal(session, proc, master, asyncio.get_running_loop())
        except BaseException:
            _kill_group(proc)
            proc.wait()
            os.close(master)
            raise
        self._terminals[session] = term
        async with term.lock:
            if not term.closing:
                await term.wait_output(timeout_s)
            return self._render_terminal(term, term.take(), tag), False

    async def execute(self, tool_name: str, args: dict[str, Any], tag: str) -> tuple[str, bool]:
        if "_parse_error" in args:
            return f"error: {args['_parse_error']}", True
        name = (tool_name or "").strip().lower()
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
            if name == "edit":
                return await asyncio.to_thread(
                    self._exec_edit_sync,
                    str(args.get("path") or ""),
                    str(args.get("old_text") or ""),
                    str(args.get("new_text") or ""),
                    args.get("host"),
                )
            if name == "write":
                return await asyncio.to_thread(
                    self._exec_write_sync,
                    str(args.get("path") or ""),
                    str(args.get("content") or ""),
                    args.get("host"),
                )
            if name == "bash":
                return await self.exec_bash(
                    str(args.get("command") or ""),
                    self._parse_int(args.get("timeout_s"), 120, "timeout_s"),
                    tag,
                )
            if name == "terminal":
                return await self.exec_terminal(args, tag)
            return f"error: unknown tool {tool_name!r} (available: bash, read, edit, write, terminal)", True
        except Exception as exc:
            return f"error: {exc}", True
