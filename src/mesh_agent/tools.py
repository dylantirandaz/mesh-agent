from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import shlex
import signal
import stat
import subprocess
import tempfile
from typing import Any


MESH_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "bash",
        "description": (
            "Execute a bash command and return combined stdout/stderr and exit code. "
            "Set timeout_s (1 to 600, default 120) per command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command or script to execute."},
                "timeout_s": {"type": "integer", "description": "Command timeout in seconds (1 to 600, default 120)."},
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


class ToolExecutor:
    def __init__(self, *, out_dir: Path, output_cap: int = 16384) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.output_cap = max(4096, int(output_cap))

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
        to_s = max(1, min(600, int(timeout_s or 120)))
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
            try:
                await asyncio.wait_for(proc.wait(), timeout=to_s)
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
            return f"error: unknown tool {tool_name!r} (available: bash, read, edit, write)", True
        except Exception as exc:
            return f"error: {exc}", True
