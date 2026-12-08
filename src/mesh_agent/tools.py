from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path
import shlex
import signal
import stat
import subprocess
import tempfile
from typing import Any, Callable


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


def _ssh_run(target: str, script: str, timeout_s: float = 20.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, "sh", "-s"],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"ssh timeout after {timeout_s:.0f}s"
    except Exception as exc:
        return 1, "", f"ssh error: {exc}"


class ToolExecutor:
    """Executes bash, read, edit, and write locally or over SSH with lossless output spilling."""

    def __init__(
        self,
        *,
        out_dir: Path | None = None,
        output_cap: int = 16384,
        env_provider: Callable[[], dict[str, str]] | None = None,
    ) -> None:
        self.out_dir = out_dir or Path(tempfile.mkdtemp(prefix="mesh-out-"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.output_cap = max(4096, int(output_cap))
        self.env_provider = env_provider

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
    def _validate_staged_local(path: Path, tmp_name: str, data: bytes) -> str | None:
        ext = path.suffix.lower()
        if ext == ".json":
            try:
                json.loads(data.decode("utf-8"))
            except Exception as exc:
                return f"JSON syntax check failed: {exc}"
        elif ext == ".py":
            try:
                ast.parse(data.decode("utf-8"), filename=str(path))
            except SyntaxError as exc:
                return f"Python syntax check failed (line {exc.lineno}): {exc.msg}"
        elif ext == ".php":
            try:
                proc = subprocess.run(["php", "-l", tmp_name], capture_output=True, text=True, timeout=10)
                if proc.returncode != 0:
                    return f"PHP syntax check failed: {(proc.stdout or proc.stderr).strip()[:300]}"
            except FileNotFoundError:
                pass
        elif ext == ".rb":
            try:
                proc = subprocess.run(["ruby", "-c", tmp_name], capture_output=True, text=True, timeout=10)
                if proc.returncode != 0:
                    return f"Ruby syntax check failed: {(proc.stdout or proc.stderr).strip()[:300]}"
            except FileNotFoundError:
                pass
        return None

    @staticmethod
    def _atomic_write_local(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        st = path.stat() if path.exists() else None
        fd, tmp_name = tempfile.mkstemp(prefix=".mesh-tmp-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            syn_err = ToolExecutor._validate_staged_local(path, tmp_name, data)
            if syn_err:
                raise ValueError(syn_err)
            if st is not None:
                os.chmod(tmp_name, stat.S_IMODE(st.st_mode))
                if hasattr(os, "chown"):
                    try:
                        os.chown(tmp_name, st.st_uid, st.st_gid)
                    except OSError:
                        pass
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _atomic_write_remote(target: str, path_str: str, data: bytes) -> tuple[bool, str]:
        """Stage, syntax-check, and atomically replace a file over SSH without leaving backups."""
        import base64

        b64 = base64.b64encode(data).decode("ascii")
        qp = shlex.quote(path_str)
        ext = Path(path_str).suffix.lower()
        script = (
            f"p={qp}\n"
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
        )
        if ext == ".php":
            script += 'if command -v php >/dev/null 2>&1; then php -l "$tmp" >/dev/null || { php -l "$tmp"; exit 2; }; fi\n'
        elif ext == ".py":
            script += 'if command -v python3 >/dev/null 2>&1; then python3 -m py_compile "$tmp" || exit 2; fi\n'
        elif ext == ".rb":
            script += 'if command -v ruby >/dev/null 2>&1; then ruby -c "$tmp" >/dev/null || { ruby -c "$tmp"; exit 2; }; fi\n'
        elif ext == ".json":
            script += 'if command -v python3 >/dev/null 2>&1; then python3 -c \'import json,sys; json.load(open(sys.argv[1]))\' "$tmp" || exit 2; fi\n'
        script += (
            'if [ -e "$p" ]; then\n'
            '  chmod --reference="$p" "$tmp" 2>/dev/null || true\n'
            '  chown --reference="$p" "$tmp" 2>/dev/null || true\n'
            'fi\n'
            'mv -f "$tmp" "$p"\n'
        )
        rc, out, err = _ssh_run(target, script, timeout_s=25.0)
        if rc != 0:
            detail = f"{out.strip()}\n{err.strip()}".strip() if (out.strip() and err.strip()) else (out.strip() or err.strip())
            return False, (detail or f"remote atomic write failed (rc={rc})")
        return True, ""

    async def exec_bash(self, command: str, timeout_s: int, tag: str) -> tuple[str, bool]:
        if not command.strip():
            return "error: empty command", True
        to_s = max(1, min(600, int(timeout_s or 120)))
        env = self.env_provider() if self.env_provider is not None else dict(os.environ)
        kwargs: dict[str, Any] = {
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

        timed_out = False
        try:
            raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=to_s)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            try:
                raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
            except asyncio.TimeoutError:
                raw_out = b""

        text = raw_out.decode("utf-8", errors="replace") if raw_out else ""
        rc = -1 if timed_out else (proc.returncode or 0)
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
            try:
                all_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception as exc:
                return f"error reading {path_str}: {exc}", True
            total = len(all_lines)
            chunk = all_lines[off - 1 : off - 1 + lim]
            numbered = [f"{off + i:5d} | {ln}" for i, ln in enumerate(chunk)]
            hdr = f"[{path_str}: lines {off}-{min(total, off + len(chunk) - 1)} of {total}]"
            return self.spill_if_needed(hdr + "\n" + "\n".join(numbered), tag), False

        qp = shlex.quote(path_str)
        end = off + lim - 1
        script = (
            f"p={qp}\n"
            'if [ ! -f "$p" ]; then echo "__MESH_ERR__: file not found: $p"; exit 1; fi\n'
            'tot=$(wc -l < "$p" 2>/dev/null || echo 0)\n'
            'echo "__MESH_TOTAL__ $tot"\n'
            f'awk \'NR>={off} && NR<={end} {{printf "%5d | %s\\n", NR, $0}}\' "$p"\n'
        )
        rc, out, err = _ssh_run(target, script, timeout_s=20.0)
        if rc != 0 or out.startswith("__MESH_ERR__:"):
            detail = (out if out.startswith("__MESH_ERR__:") else (err or out)).replace("__MESH_ERR__:", "").strip()
            return f"error reading {target}:{path_str}: {detail}", True
        lines = out.splitlines()
        total = "?"
        body = lines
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
            try:
                content = p.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                return f"error reading {path_str}: {exc}", True
            label = path_str
        else:
            qp = shlex.quote(path_str)
            script = (
                f"p={qp}\n"
                'if [ ! -f "$p" ]; then echo "__MESH_ERR__: file not found: $p"; exit 1; fi\n'
                'cat "$p"\n'
            )
            rc, content, err = _ssh_run(target, script, timeout_s=20.0)
            if rc != 0 or content.startswith("__MESH_ERR__:"):
                detail = (content if content.startswith("__MESH_ERR__:") else (err or content)).replace("__MESH_ERR__:", "").strip()
                return f"error reading {target}:{path_str}: {detail}", True
            label = f"{target}:{path_str}"

        count = content.count(old_text)
        if count == 0:
            return f"edit error ({label}): old_text not found; use read() to inspect exact lines.", True
        if count > 1:
            return f"edit error ({label}): old_text matched {count} times; provide more surrounding context so it is unique.", True

        updated = content.replace(old_text, new_text, 1)
        out_bytes = updated.encode("utf-8")
        if target is None:
            try:
                self._atomic_write_local(Path(path_str), out_bytes)
            except Exception as exc:
                return f"edit error ({label}): {exc}", True
        else:
            ok, werr = self._atomic_write_remote(target, path_str, out_bytes)
            if not ok:
                return f"edit error ({label}): {werr}", True

        idx = updated.find(new_text)
        start_ln = updated[:idx].count("\n") + 1
        end_ln = start_ln + new_text.count("\n")
        return f"Edited {label} atomically (lines {start_ln}-{end_ln}, {len(out_bytes)} bytes).", False

    def _exec_write_sync(self, path_str: str, content: str, host: str | None) -> tuple[str, bool]:
        if not path_str.strip():
            return "error: empty path", True
        target = host.strip() if host and str(host).strip() else None
        out_bytes = content.encode("utf-8")
        label = path_str if target is None else f"{target}:{path_str}"
        if target is None:
            try:
                self._atomic_write_local(Path(path_str), out_bytes)
            except Exception as exc:
                return f"write error ({label}): {exc}", True
        else:
            ok, werr = self._atomic_write_remote(target, path_str, out_bytes)
            if not ok:
                return f"write error ({label}): {werr}", True
        return f"Wrote {label} atomically ({len(out_bytes)} bytes, {content.count(chr(10)) + 1} lines).", False

    async def execute(self, tool_name: str, args: dict[str, Any], tag: str) -> tuple[str, bool]:
        name = (tool_name or "bash").strip().lower()
        if name == "read":
            path = str(args.get("path") or args.get("file_path") or "")
            offset = int(args.get("offset") or 1)
            limit = int(args.get("limit") or 200)
            host = args.get("host")
            return await asyncio.to_thread(self._exec_read_sync, path, offset, limit, host, tag)
        if name == "edit":
            path = str(args.get("path") or args.get("file_path") or "")
            old_t = str(args.get("old_text") if "old_text" in args else args.get("oldText") if "oldText" in args else args.get("old_string", ""))
            new_t = str(args.get("new_text") if "new_text" in args else args.get("newText") if "newText" in args else args.get("new_string", ""))
            host = args.get("host")
            return await asyncio.to_thread(self._exec_edit_sync, path, old_t, new_t, host)
        if name == "write":
            path = str(args.get("path") or args.get("file_path") or "")
            content = str(args.get("content") if "content" in args else args.get("text", ""))
            host = args.get("host")
            return await asyncio.to_thread(self._exec_write_sync, path, content, host)
        cmd = str(args.get("command") or args.get("cmd") or args.get("script") or "")
        to_s = int(args.get("timeout_s") or args.get("timeout") or args.get("timeout_sec") or 120)
        return await self.exec_bash(cmd, to_s, tag)
