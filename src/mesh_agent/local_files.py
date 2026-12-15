"""Local data integrity for Mesh's structured file tools. No shell or remote I/O."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import errno
import hashlib
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
from typing import Any


# Executors in the same process must not both validate the same old inode
# and then both publish. Only the last stat and rename use this lock.
_publish = threading.Lock()


def _rename_exclusive(temp: str, target: Path) -> None:
    """Move a complete file to an unused name on volumes without hard links."""
    if os.name == "nt":
        # On Windows os.rename always fails if the destination exists.
        os.rename(temp, target)
        return

    # POSIX os.rename can overwrite the destination. Only use a native
    # no-replace operation, even if a competing writer arrives at the last instant.
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        src, dst = os.fsencode(temp), os.fsencode(target)
        if sys.platform == "linux":
            at_fdcwd, rename_noreplace = -100, 1
            rename = libc.renameat2
            rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            rc = rename(at_fdcwd, src, at_fdcwd, dst, rename_noreplace)
        elif sys.platform == "darwin":
            rename_excl = 4
            rename = libc.renamex_np
            rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            rc = rename(src, dst, rename_excl)
        else:
            raise OSError(errno.ENOTSUP, "Atomic file creation requires exclusive rename or hard links")
    except (ImportError, AttributeError) as exc:
        raise OSError(errno.ENOTSUP, "Atomic file creation requires exclusive rename or hard links") from exc
    if rc != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _publish_new(temp: str, target: Path) -> str | None:
    """Return the remaining staging path, if any, to clean up after publication."""
    if os.name != "nt":
        try:
            os.link(temp, target)
            return temp
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EMLINK):
                raise
    _rename_exclusive(temp, target)
    return None


def _preserve_mode(temp: str, prior: os.stat_result) -> None:
    if os.name == "nt" and not prior.st_mode & stat.S_IWRITE:
        raise PermissionError("Cannot replace a read-only file")
    if hasattr(os, "chown"):
        staged = os.stat(temp)
        if (staged.st_uid, staged.st_gid) != (prior.st_uid, prior.st_gid):
            # If ownership cannot be preserved, leave the original untouched.
            os.chown(temp, prior.st_uid, prior.st_gid)
    os.chmod(temp, stat.S_IMODE(prior.st_mode))


@dataclass(frozen=True)
class _Revision:
    target: Path
    digest: bytes | None  # None denotes an observed absence, distinct from an empty file.


@dataclass(frozen=True)
class _Read:
    revision: _Revision
    message: str


class _HashingReader(io.FileIO):
    """Fingerprint the bytes consumed by TextIOWrapper without a second scan."""

    def __init__(self, path: Path):
        super().__init__(path, "rb")
        self.digest = hashlib.sha256()

    def readinto(self, buf):
        n = super().readinto(buf)
        if n:
            self.digest.update(memoryview(buf)[:n])
        return n


class LocalFiles:
    """Per-executor observations. A successful save advances the known revision."""

    def __init__(self, lock_for: Callable[[Path], asyncio.Lock] | None = None) -> None:
        self._seen: dict[Path, _Revision] = {}
        self._locks: dict[Path, asyncio.Lock] = {}
        self._lock_for = lock_for
        self._pending: set[asyncio.Task] = set()

    async def call(
        self, fn: Callable[..., tuple[str, bool] | _Read], name: str, *args: Any,
        overwrite: bool = False, planned: Path | None = None,
    ) -> tuple[str, bool]:
        if not name.strip() or os.path.basename(name) in ("", ".", ".."):
            return "error: expected a local file path", True

        source = planned or Path(name).resolve()
        lock = self._lock_for(source) if self._lock_for is not None else self._locks.setdefault(source, asyncio.Lock())
        if overwrite and lock.locked():
            return f"write error ({name}): concurrent file operation, read again before replacing", True
        await lock.acquire()

        def run():
            if Path(name).resolve() != source:
                raise OSError(f"{name} changed while waiting. Read it again before saving.")
            return fn(name, *args, source=source)

        # A cancelled waiter cannot stop a filesystem operation already in a thread.
        task = asyncio.create_task(asyncio.to_thread(run))
        self._pending.add(task)

        def done(completed: asyncio.Task) -> None:
            self._pending.discard(completed)
            lock.release()
            if not completed.cancelled():
                completed.exception()

        try:
            result = await asyncio.shield(task)
            if isinstance(result, _Read):
                # Only a delivered read may advance the executor's revision.
                self._remember(Path(name), result.revision)
                return result.message, result.revision.digest is None
            return result
        finally:
            if task.done():
                done(task)
            else:
                task.add_done_callback(done)

    async def close(self) -> None:
        if self._pending:
            await asyncio.gather(*(asyncio.shield(t) for t in self._pending), return_exceptions=True)

    def _remember(self, path: Path, revision: _Revision) -> None:
        self._seen[path.absolute()] = self._seen[revision.target] = revision

    @staticmethod
    def read_window(
        name: str, start: int, count: int, line_cap: int, render: Callable[[str], str], *, source: Path,
    ) -> _Read:
        if not source.is_file():
            if not source.exists():
                return _Read(_Revision(source, None), f"error: file not found: {name}")
            raise OSError(f"{name} is not a regular file")

        lines = []
        total = 0
        with _HashingReader(source) as raw:
            with io.TextIOWrapper(io.BufferedReader(raw), encoding="utf-8", errors="replace") as stream:
                for total, line in enumerate(stream, 1):
                    if start <= total < start + count:
                        clean = line.rstrip("\r\n")
                        if len(clean) > line_cap:
                            clean = f"{clean[:line_cap]} ... [line truncated: {len(clean)} chars]"
                        lines.append(f"{total:5d} | {clean}")
            revision = _Revision(source, raw.digest.digest())
        if lines:
            header = f"[{name}: lines {start}-{start + len(lines) - 1} of {total}]"
        else:
            header = f"[{name}: no lines in range from {start} (file has {total} lines)]"
        return _Read(revision, render("\n".join([header, *lines])))

    def replace(self, path: Path, data: bytes, original: bytes | None, *, source: Path, message: str) -> str:
        """Stage and publish a verified change. Return a receipt or raise before publication."""
        target = source
        alias = self._seen.get(path.absolute())
        known = self._seen.get(target)
        conflict = f"{path} changed since last observation. Read it again before saving."
        if alias and alias.target != target:
            raise OSError(conflict)

        try:
            prior = target.stat()
        except FileNotFoundError:
            prior = None
        if prior and not stat.S_ISREG(prior.st_mode):
            raise OSError(f"{path} is not a regular file")
        if known and (prior is None) != (known.digest is None):
            raise OSError(conflict)
        if original is not None and prior is None:
            raise OSError(conflict)

        saved = _Revision(target, hashlib.sha256(data).digest())
        expected = hashlib.sha256(original).digest() if original is not None else None
        if known and original is not None and known.digest != expected:
            raise OSError(conflict)
        if known:
            expected = known.digest
        elif original is None and prior is not None:
            # Pin a first write too, even when the replacement changes the file size.
            try:
                with target.open("rb") as current:
                    expected = hashlib.file_digest(current, "sha256").digest()
            except PermissionError:
                pass

        def check_contents() -> None:
            if expected is not None:
                with target.open("rb") as current:
                    if hashlib.file_digest(current, "sha256").digest() != expected:
                        raise OSError(conflict)

        if expected == saved.digest:
            # Do not rewrite an unchanged document or disturb its file watchers.
            check_contents()
            if path.resolve() != target or not os.path.samestat(prior, target.stat()):
                raise OSError(conflict)
            self._remember(path, saved)
            return f"{path} unchanged ({len(data)} bytes)."

        if prior is None:
            target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".mesh-tmp-", dir=target.parent)
        committed = False
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            if prior is not None:
                _preserve_mode(temp, prior)
            else:
                os.chmod(temp, 0o644)

            check_contents()
            if path.resolve() != target:
                raise OSError(conflict)
            if prior is None:
                # Publish a new file only if nobody else has created the name.
                try:
                    temp = _publish_new(temp, target)
                except FileExistsError:
                    raise OSError(conflict) from None
            else:
                with _publish:
                    now = target.stat()
                    if not os.path.samestat(prior, now) or _metadata(prior) != _metadata(now):
                        raise OSError(conflict)
                    os.replace(temp, target)
                    temp = None
            committed = True
            self._remember(path, saved)
        finally:
            if temp is not None:
                try:
                    Path(temp).unlink(missing_ok=True)
                except OSError as exc:
                    if committed:
                        message += f" Saved, but temporary file cleanup failed: {exc}"
                    # An earlier publication error takes priority over cleanup.
        return message


def _metadata(st: os.stat_result) -> tuple[int, ...]:
    return st.st_size, st.st_mtime_ns, st.st_mode, st.st_uid, st.st_gid


@dataclass
class LocalChangeSet:
    """One publication shared by the tool calls that address the same local file."""

    source: Path
    mutations: list[tuple[str, dict[str, Any]]]
    task: asyncio.Task[tuple[str, bool]] | None = None


def local_change_sets(
    calls: list[dict[str, Any]],
    allowed: frozenset[str] | None = None,
    *,
    normalize_path: Callable[[str], str] | None = None,
) -> dict[int, LocalChangeSet]:
    """Resolve aliases before dispatch. A sibling read must not refresh a stale save."""
    if len(calls) < 2:
        return {}
    groups: dict[Path, list[tuple[int, str, dict[str, Any]]]] = {}
    targets: dict[str, Path] = {}
    for i, call in enumerate(calls):
        kind = (call.get("name") or "").strip().lower()
        if allowed is not None and kind not in allowed:
            continue  # executor reports the rejection without touching the path
        args = call.get("arguments")
        if kind not in ("read", "edit", "write") or not isinstance(args, dict):
            continue
        host = args.get("host")
        if host is not None and (not isinstance(host, str) or host.strip()):
            continue
        name = args.get("path")
        if not isinstance(name, str) or not name.strip():
            continue
        if normalize_path is not None:
            name = normalize_path(name)
        try:
            if name not in targets:
                targets[name] = Path(name).resolve()
            key = targets[name]
        except (OSError, RuntimeError, ValueError):
            continue  # normal tool dispatch reports an invalid path
        groups.setdefault(key, []).append((i, kind, args))

    plan = {}
    for source, group in groups.items():
        changes = [(kind, args) for _, kind, args in group if kind != "read"]
        if len(group) > 1 and changes:
            pending = LocalChangeSet(source, changes)
            for i, _, _ in group:
                plan[i] = pending
    return plan
