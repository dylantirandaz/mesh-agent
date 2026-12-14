"""Local maintenance regressions exercised through the public tool interface."""

import asyncio
import errno
import os
import stat
import sys
import threading

import pytest

from mesh_agent.tools import ToolExecutor


@pytest.fixture
def tools(tmp_path):
    return ToolExecutor(out_dir=tmp_path / "out")


async def call(tools, kind, file, **args):
    return await tools.execute(kind, {"path": str(file), **args}, f"test_{kind}")


@pytest.mark.parametrize("kind", ["write", "edit"])
async def test_changed_since_read_requires_a_fresh_read(tmp_path, tools, kind):
    file = tmp_path / "settings.json"
    file.write_bytes(b'{"theme":"blue","count":1}\r\n')
    assert not (await call(tools, "read", file))[1]
    # A different writer with the same file length and modification time.
    before = file.stat()
    changed = b'{"theme":"blue","count":2}\r\n'
    file.write_bytes(changed)
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    target = b'{"theme":"green","count":2}\r\n'
    args = ({"content": '{"theme":"green","count":1}\r\n'} if kind == "write"
            else {"old_text": "blue", "new_text": "green"})
    for _ in range(2):
        msg, failed = await call(tools, kind, file, **args)
        assert failed and "changed" in msg.lower() and "read" in msg.lower()
        assert file.read_bytes() == changed
    assert not (await call(tools, "read", file))[1]
    if kind == "write":
        args["content"] = target.decode()
    assert not (await call(tools, kind, file, **args))[1]
    assert file.read_bytes() == target


@pytest.mark.parametrize("kind,field", [("write", "content"), ("edit", "new_text")])
@pytest.mark.parametrize("bad", [None, 0, False, [], {}, 1.3, "omitted"])
async def test_invalid_payload_never_becomes_an_empty_string(tmp_path, tools, kind, field, bad):
    file = tmp_path / "settings.txt"
    file.write_bytes(b"keep")
    args = {"old_text": "keep"} if kind == "edit" else {}
    if bad != "omitted":
        args[field] = bad
    msg, failed = await call(tools, kind, file, **args)
    assert failed and field in msg
    assert file.read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["write", "edit"])
async def test_explicit_empty_string_is_still_a_valid_change(tmp_path, tools, kind):
    file = tmp_path / "settings.txt"
    file.write_bytes(b"remove")
    args = {"content": ""} if kind == "write" else {"old_text": "remove", "new_text": ""}
    assert not (await call(tools, kind, file, **args))[1]
    assert file.read_bytes() == b""


async def test_missing_then_created_or_deleted_is_a_conflict(tmp_path, tools):
    file = tmp_path / "notes.txt"
    assert (await call(tools, "read", file))[1]
    file.write_bytes(b"created by another worker")
    assert (await call(tools, "write", file, content="mine"))[1]
    assert file.read_bytes() == b"created by another worker"
    assert not (await call(tools, "read", file))[1]
    file.unlink()
    assert (await call(tools, "write", file, content="do not resurrect"))[1]
    assert not file.exists()
    assert (await call(tools, "read", file))[1]
    assert not (await call(tools, "write", file, content="new"))[1]
    assert file.read_bytes() == b"new"


async def test_revision_tracks_successful_changes_and_two_executors(tmp_path, tools):
    other = ToolExecutor(out_dir=tmp_path / "other")
    file = tmp_path / "daily.txt"
    assert not (await call(tools, "write", file, content="one"))[1]
    assert not (await call(other, "read", file))[1]
    assert not (await call(tools, "edit", file, old_text="one", new_text="two"))[1]
    assert (await call(other, "write", file, content="old"))[1]
    assert not (await call(tools, "write", file, content="three"))[1]
    assert file.read_bytes() == b"three"


async def test_ambiguous_overlapping_match_does_not_modify_data(tmp_path, tools):
    file = tmp_path / "notes.txt"
    file.write_bytes(b"aaaa")
    _, failed = await call(tools, "edit", file, old_text="aaa", new_text="new")
    assert failed
    assert file.read_bytes() == b"aaaa"


async def test_partial_read_fingerprints_the_entire_document_as_bytes(tmp_path, tools):
    file = tmp_path / "daily.txt"
    original = b"first\r\nsecond\r" + b"unseen\n" * 4000 + b"\xff"
    file.write_bytes(original)
    text, failed = await call(tools, "read", file, offset=2, limit=1)
    assert not failed and "second" in text and "unseen" not in text
    file.write_bytes(original[:-1] + b"\xfe")
    assert (await call(tools, "write", file, content="oops"))[1]
    assert file.read_bytes() == original[:-1] + b"\xfe"


async def test_serial_edits_compose_and_concurrent_replacements_conflict(tmp_path, tools):
    file = tmp_path / "choices.txt"
    file.write_bytes(b"red small")
    responses = await asyncio.gather(
        call(tools, "edit", file, old_text="red", new_text="blue"),
        call(tools, "edit", file, old_text="small", new_text="large"),
    )
    assert not any(error for _, error in responses)
    assert file.read_bytes() == b"blue large"
    saves = await asyncio.gather(*(call(tools, "write", file, content=s) for s in ("A", "B")))
    assert sum(error for _, error in saves) == 1
    assert file.read_bytes() == (b"B" if saves[0][1] else b"A")


async def test_unrelated_files_unblocked_and_cancelled_caller_keeps_reservation(tmp_path, tools, monkeypatch):
    file = tmp_path / "recipe.txt"
    file.write_bytes(b"one two")
    start, finish = threading.Event(), threading.Event()
    original = tools._exec_edit_sync

    def slow_edit(*args, **kw):
        start.set()
        assert finish.wait(10)
        return original(*args, **kw)

    monkeypatch.setattr(tools, "_exec_edit_sync", slow_edit)
    pending = asyncio.create_task(call(tools, "edit", file, old_text="one", new_text="three"))
    try:
        assert await asyncio.to_thread(start.wait, 5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert (await call(tools, "write", file, content="lost"))[1]
        other = await asyncio.wait_for(call(tools, "write", tmp_path / "other", content="ok"), 5)
        assert not other[1]
    finally:
        finish.set()
    # Reads wait for the operation that was already in the worker thread.
    assert "three two" in (await asyncio.wait_for(call(tools, "read", file), 5))[0]


@pytest.mark.parametrize("exists", [False, True])
async def test_change_while_staging_does_not_clobber(tmp_path, tools, monkeypatch, exists):
    import tempfile

    file = tmp_path / "note"
    if exists:
        file.write_bytes(b"mine")
    original = tempfile.mkstemp

    def intervene(*args, **kwargs):
        handle, temp = original(*args, **kwargs)
        file.write_bytes(b"protected")
        return handle, temp

    monkeypatch.setattr(tempfile, "mkstemp", intervene)
    if exists:
        _, failed = await call(tools, "edit", file, old_text="mine", new_text="yours")
    else:
        _, failed = await call(tools, "write", file, content="mine")
    assert failed and file.read_bytes() == b"protected"
    assert not list(tmp_path.glob(".mesh-tmp-*"))


async def test_retargeted_symlink_requires_a_new_observation(tmp_path, tools):
    a, b, link = (tmp_path / name for name in ("a", "b", "link"))
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    try:
        link.symlink_to(a)
    except OSError:
        pytest.skip("no permission to create a symlink")
    assert not (await call(tools, "read", link))[1]
    link.unlink()
    link.symlink_to(b)
    assert (await call(tools, "write", link, content="new"))[1]
    assert a.read_bytes() == b.read_bytes() == b"same"
    assert not (await call(tools, "read", link))[1]
    assert not (await call(tools, "write", b, content="new"))[1]
    assert not (await call(tools, "edit", link, old_text="new", new_text="final"))[1]
    assert b.read_bytes() == b"final" and a.read_bytes() == b"same"


async def test_concurrent_publish_across_executors_only_one_wins(tmp_path, tools, monkeypatch):
    import hashlib

    file = tmp_path / "theme"
    other = ToolExecutor(out_dir=tmp_path / "second")
    file.write_text("blue")
    for ex in (tools, other):
        assert not (await call(ex, "read", file))[1]

    examined = threading.Barrier(2)
    original = hashlib.file_digest

    def synchronize(*args, **kwargs):
        digest = original(*args, **kwargs)
        examined.wait(timeout=5)
        return digest

    monkeypatch.setattr(hashlib, "file_digest", synchronize)
    results = await asyncio.gather(
        call(tools, "write", file, content="gray"),
        call(other, "write", file, content="pink"),
    )
    assert sum(error for _, error in results) == 1
    assert file.read_bytes() == (b"pink" if results[0][1] else b"gray")
    assert not list(tmp_path.glob(".mesh-tmp-*"))


async def test_failed_save_leaves_original_and_a_valid_revision(tmp_path, tools, monkeypatch):
    file = tmp_path / "invoice"
    file.write_bytes(b"original")
    assert not (await call(tools, "read", file))[1]

    def deny(*args):
        raise PermissionError("busy")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", deny)
        assert (await call(tools, "write", file, content="new"))[1]
    assert file.read_bytes() == b"original"
    assert not list(tmp_path.glob(".mesh-tmp-*"))
    assert not (await call(tools, "write", file, content="new"))[1]
    assert file.read_bytes() == b"new"


async def test_identical_save_keeps_file_identity_and_timestamp(tmp_path, tools):
    file = tmp_path / "settings"
    file.write_bytes(b"blue")
    before = file.stat()
    assert not (await call(tools, "read", file))[1]
    for kind, args in (("write", {"content": "blue"}), ("edit", {"old_text": "blue", "new_text": "blue"})):
        msg, error = await call(tools, kind, file, **args)
        assert not error and "unchanged" in msg.lower()
        assert os.path.samestat(before, file.stat()) and file.stat().st_mtime_ns == before.st_mtime_ns
    file.write_bytes(b"pink")
    assert (await call(tools, "write", file, content="blue"))[1]
    assert file.read_bytes() == b"pink"


def edit(file, old, new):
    return {"name": "edit", "arguments": {"path": str(file), "old_text": old, "new_text": new}}


async def turn(tmp_path, calls):
    import json
    from mesh_agent.agent import MeshAgent

    observations = []

    class Script:
        responses = 0

        async def complete(self, history):
            self.responses += 1
            if self.responses == 1:
                return {"tool_calls": [dict(call, id=f"id-{i}") for i, call in enumerate(calls)]}
            observations.extend(history[-1]["results"])
            return {"text": "Finished the test."}

    messages = []
    script = Script()
    agent = MeshAgent(llm=script, emit=messages.append, session_dir=tmp_path / "session")
    assert await agent.run("Update these local documents.", asyncio.Event(), max_turns=2)
    assert script.responses == 2
    ids = [f"id-{i}" for i in range(len(calls))]
    assert [r["id"] for r in observations] == ids
    session = [json.loads(line) for line in agent.session_file.read_text(encoding="utf8").splitlines()]
    for stream in (messages, session):
        for kind in ("tool_call", "tool_result"):
            observed = [m["tool_call_id"] for m in stream if m["type"] == kind]
            assert sorted(observed) == sorted(ids)
    return observations


async def test_one_atomic_publication_per_file_per_turn(tmp_path, monkeypatch):
    file = tmp_path / "menu.txt"
    other = tmp_path / "note.txt"
    file.write_bytes("A 雪\r\nB tea\r\nC rice\r\n".encode())
    other.write_bytes(b"one")
    publications = []
    original = os.replace

    def record(src, dst):
        publications.append(dst)
        return original(src, dst)

    monkeypatch.setattr(os, "replace", record)
    results = await turn(tmp_path, [
        edit(file, "C rice", "C rice and tea"),
        edit(other, "one", "two"),
        edit(file, "雪", "ice\ncream"),
        edit(file, "tea", "water"),
    ])
    assert all(not r["is_error"] for r in results)
    assert sorted(publications) == sorted([file.resolve(), other.resolve()])
    # LF-only input inherits the document's CRLF style, even within one line.
    assert file.read_bytes() == b"A ice\r\ncream\r\nB water\r\nC rice and tea\r\n"
    assert other.read_bytes() == b"two"


@pytest.mark.parametrize("conflict", ["overlap", "miss", "malformed", "write", "ambiguous", "dependent"])
async def test_invalid_group_rolls_back_only_its_own_document(tmp_path, conflict):
    file = tmp_path / "receipt"
    other = tmp_path / "label"
    file.write_bytes(b"apple peach peach")
    other.write_bytes(b"old")
    conflict_call = {
        "overlap": edit(file, "ple", "plum"),
        "miss": edit(file, "mango", "pear"),
        "malformed": edit(file, "peach peach", None),
        "write": {"name": "write", "arguments": {"path": str(file), "content": "oops"}},
        "ambiguous": edit(file, "peach", "lime"),
        "dependent": edit(file, "grape", "banana"),
    }[conflict]
    results = await turn(tmp_path, [edit(file, "apple", "grape"), conflict_call, edit(other, "old", "new")])
    assert [r["is_error"] for r in results] == [True, True, False]
    assert file.read_bytes() == b"apple peach peach"
    assert other.read_bytes() == b"new"
    assert not list(tmp_path.glob(".mesh-tmp-*"))


def test_grouping_defers_local_reads_and_excludes_unrelated_calls(tmp_path):
    from mesh_agent.local_files import local_change_sets

    file = tmp_path / "doc"
    remote = edit(file, "a", "b")
    remote["arguments"]["host"] = "example.invalid"
    plan = local_change_sets([
        edit(file, "c", "d"), remote,
        {"name": "read", "arguments": {"path": str(file)}},
        edit(tmp_path / "other", "x", "y"),
    ])
    assert set(plan) == {0, 2}
    assert plan[0] is plan[2]
    assert plan[0].mutations == [("edit", {"path": str(file), "old_text": "c", "new_text": "d"})]


@pytest.mark.parametrize("suffix", ["/", "/.", "/.."])
@pytest.mark.parametrize("kind", ["edit", "write"])
async def test_file_only_tools_reject_directory_suffixes(tmp_path, tools, suffix, kind):
    target = tmp_path / "details.md"
    target.write_bytes(b"keep")
    args = {"content": "lost"} if kind == "write" else {"old_text": "keep", "new_text": "lost"}
    assert (await call(tools, kind, str(target) + suffix, **args))[1]
    assert target.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "before, old, new, expected",
    [
        ("one\r\ntwo\r\n", "\ntwo", "", "one\r\n"),
        ("one\r\ntwo\r\n", "two", "first\nsecond", "one\r\nfirst\r\nsecond\r\n"),
        ("one\r\ntwo", "two", "α\nβ", "one\r\nα\r\nβ"),
        ("α\rb\rc", "b", "B\nC", "α\rB\rC\rc"),
        ("x\ny\r\nz\nA\r\n", "y\nz\nA", "Y\nZ\nA", "x\nY\r\nZ\nA\r\n"),
        ("x\ny\r\nz\nA\r\n", "y\r\nz\n", "Y\r\nZ\n", "x\nY\r\nZ\nA\r\n"),
        ("\ufeff🙂=1\r\n\u00e9=e\u0301", "\u00e9", "ø", "\ufeff🙂=1\r\nø=e\u0301"),
    ],
)
async def test_local_edit_preserves_physical_separators(tmp_path, tools, before, old, new, expected):
    path = tmp_path / "unicode.txt"
    path.write_bytes(before.encode())
    msg, error = await call(tools, "edit", path, old_text=old, new_text=new)
    assert not error, msg
    assert path.read_bytes() == expected.encode()
    if before == "α\rb\rc":
        assert "lines 2-3" in msg and "    2 | B\n    3 | C" in msg


@pytest.mark.parametrize(
    "before, old",
    [
        ("#### headline", "###"),
        ("pass\npass\npass\n", "pass\npass"),
        ("pass\r\npass\r\npass\r\n", "pass\npass"),
        ("first\r\nlast\nfirst\nlast", "first\nlast"),
        ("A\r\nB\r\nC", "\nB\r\n"),
        ("A\r\nB\r\nC", "B\r"),
    ],
)
async def test_ambiguous_or_split_newline_never_publishes(tmp_path, tools, before, old):
    path = tmp_path / "excerpt.md"
    path.write_bytes(before.encode())
    assert (await call(tools, "edit", path, old_text=old, new_text=""))[1]
    assert path.read_bytes() == before.encode()


@pytest.mark.parametrize("contents,lines", [("", 0), ("last", 1), ("one\ntwo\n", 2), ("A\r\nB\rC\fD", 3)])
async def test_write_reports_physical_records(tmp_path, tools, contents, lines):
    path = tmp_path / "report.txt"
    msg, error = await call(tools, "write", path, content=contents)
    assert not error and f"{lines} lines" in msg
    assert path.read_bytes() == contents.encode()


async def test_independent_swaps_and_ordered_hunks_share_one_snapshot(tmp_path):
    path = tmp_path / "toolbar.md"
    path.write_bytes(b"A: Open\r\nB: Save\r\nHeading: Draft")
    cascade = {"name": "edit", "arguments": {"path": str(path), "edits": [
        {"old_text": "Open", "new_text": "Save"},
        {"old_text": "Draft", "new_text": "Review\nHeader"},
        {"old_text": "Header", "new_text": "Final"},
    ]}}
    results = await turn(tmp_path, [cascade, edit(path, "Save", "Open")])
    assert all(not r["is_error"] for r in results)
    assert path.read_bytes() == b"A: Save\r\nB: Open\r\nHeading: Review\r\nFinal"
    assert "    4 | Final" in results[0]["content"]
    assert results[1]["content"] == results[0]["content"].splitlines()[0]


@pytest.mark.parametrize("spacing", [1, 12])
async def test_shared_preview_favors_final_changed_lines(tmp_path, spacing):
    path = tmp_path / "index.txt"
    rows = [f"value-{i:03}" for i in range(220)]
    path.write_bytes("\r\n".join(rows).encode())
    indices = list(range(4, 4 + 16 * spacing, spacing))
    calls = [edit(path, rows[i], f"final-{i:03}") for i in reversed(indices)]
    results = await turn(tmp_path, calls)
    assert all(not r["is_error"] for r in results)
    preview = results[0]["content"]
    assert "snippet truncated" not in preview
    for i in indices:
        assert f"{i+1:5d} | final-{i:03}" in preview
        assert rows[i] not in preview
    assert all("\n" not in result["content"] for result in results[1:])


async def test_long_insertion_shares_preview_with_later_edits(tmp_path):
    path = tmp_path / "source.md"
    path.write_bytes(b"top\nbody\nbottom")
    results = await turn(tmp_path, [
        edit(path, "top", "heading\n" + "section\n" * 60 + "end"),
        edit(path, "bottom", "footer"),
    ])
    preview = results[0]["content"]
    assert "    1 | heading" in preview and "   64 | footer" in preview
    assert "snippet truncated" in preview
    assert "section" not in preview
    assert path.read_text().count("section") == 60


async def test_read_waits_for_sibling_save_without_approving_a_stale_write(tmp_path, tools):
    from mesh_agent.local_files import local_change_sets

    file = tmp_path / "draft"
    file.write_bytes(b"v1")
    assert not (await call(tools, "read", file))[1]
    file.write_bytes(b"user")
    calls = [
        {"name": "read", "arguments": {"path": str(file)}},
        {"name": "write", "arguments": {"path": str(file), "content": "agent"}},
    ]
    group = local_change_sets(calls)
    results = await asyncio.gather(*(
        tools.execute_local_set(group[i], c["name"], c["arguments"], str(i)) for i, c in enumerate(calls)
    ))
    assert results[1][1] and "changed" in results[1][0]
    assert "user" in results[0][0] and not results[0][1]
    assert file.read_bytes() == b"user"
    assert not (await call(tools, "write", file, content="accepted"))[1]


async def test_restricted_tools_do_not_gain_write_access_through_batch(tmp_path):
    from mesh_agent.local_files import local_change_sets

    file = tmp_path / "list"
    file.write_bytes(b"A B")
    group = [edit(file, "A", "a"), edit(file, "B", "b")]
    restricted = ToolExecutor(out_dir=tmp_path / "out", allowed_tools={"read"})
    assert local_change_sets(group, restricted.allowed_tools) == {}
    foreign = local_change_sets(group)[0]
    _, failed = await restricted.execute_local_set(foreign, "edit", group[0]["arguments"], "err")
    assert failed and file.read_bytes() == b"A B"


@pytest.mark.parametrize("cancel", [False, True])
async def test_undelivered_read_cannot_refresh_an_old_revision(tmp_path, tools, monkeypatch, cancel):
    file = tmp_path / "review.txt"
    file.write_bytes(b"draft")
    assert not (await call(tools, "read", file))[1]
    file.write_bytes(b"owner update")
    entered, release = threading.Event(), threading.Event()

    def render(text, tag):
        if not cancel:
            raise OSError("out of storage")
        entered.set()
        assert release.wait(5)
        return text

    monkeypatch.setattr(tools, "spill_if_needed", render)
    pending = asyncio.create_task(call(tools, "read", file))
    if cancel:
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        finally:
            release.set()
        await tools.close()
    else:
        assert (await pending)[1]
    message, failed = await call(tools, "write", file, content="stale draft")
    assert failed and "changed" in message
    assert file.read_bytes() == b"owner update"


async def test_first_whole_file_save_detects_same_size_external_change(tmp_path, tools, monkeypatch):
    import tempfile

    file = tmp_path / "palette"
    file.write_bytes(b"red")
    before = file.stat()
    mkstemp = tempfile.mkstemp

    def intervene(*args, **kwargs):
        fd, temp = mkstemp(*args, **kwargs)
        file.write_bytes(b"tan")
        os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
        return fd, temp

    monkeypatch.setattr(tempfile, "mkstemp", intervene)
    _, failed = await call(tools, "write", file, content="navy blue")
    assert failed and file.read_bytes() == b"tan"
    assert not list(tmp_path.glob(".mesh-tmp-*"))


async def test_retargeted_path_while_queued_is_not_edited(tmp_path, tools):
    a, b, link = (tmp_path / name for name in ("A", "B", "alias"))
    a.write_bytes(b"red")
    b.write_bytes(b"red")
    try:
        link.symlink_to(a)
    except OSError:
        pytest.skip("no permission to create a symlink")
    lock = tools._local._locks.setdefault(a.resolve(), asyncio.Lock())
    async with lock:
        pending = asyncio.create_task(call(tools, "edit", link, old_text="red", new_text="blue"))
        await asyncio.sleep(0)
        assert not pending.done()
        link.unlink()
        link.symlink_to(b)
    assert (await pending)[1]
    assert a.read_bytes() == b.read_bytes() == b"red"


@pytest.mark.skipif(os.name == "nt", reason="Windows creates files by rename")
async def test_published_creation_reports_cleanup_warning(tmp_path, tools, monkeypatch):
    from pathlib import Path

    file = tmp_path / "new"
    real_unlink = Path.unlink

    def deny(path, *args, **kwargs):
        if path.name.startswith(".mesh-tmp-"):
            raise PermissionError("busy")
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", deny)
        msg, failed = await call(tools, "write", file, content="placed")
    assert not failed and "cleanup failed" in msg and file.read_bytes() == b"placed"
    assert not (await call(tools, "edit", file, old_text="placed", new_text="done"))[1]
    assert file.read_bytes() == b"done"


@pytest.mark.skipif(sys.platform not in ("win32", "linux", "darwin"), reason="needs exclusive rename")
@pytest.mark.parametrize("racing_create", [False, True])
async def test_create_on_volume_without_hard_links(tmp_path, tools, monkeypatch, racing_create):
    from mesh_agent import local_files

    file = tmp_path / "a directory" / "café.txt"
    original = local_files._rename_exclusive
    moves = []

    def unavailable(*args):
        if os.name == "nt":
            pytest.fail("Windows should not need hard links")
        raise OSError(errno.EOPNOTSUPP, "no links here")

    def rename(temp, target):
        moves.append(target)
        if racing_create:
            file.write_bytes(b"other editor")
        original(temp, target)

    monkeypatch.setattr(os, "link", unavailable)
    monkeypatch.setattr(local_files, "_rename_exclusive", rename)
    message, failed = await call(tools, "write", file, content="ready")
    assert failed == racing_create, message
    assert moves == [file.resolve()]
    assert file.read_bytes() == (b"other editor" if racing_create else b"ready")
    assert not list(file.parent.glob(".mesh-tmp-*"))


async def test_failed_exclusive_publication_cleans_up(tmp_path, tools, monkeypatch):
    from mesh_agent import local_files

    def unavailable(*args):
        raise OSError(errno.ENOTSUP, "not supported")

    monkeypatch.setattr(os, "link", unavailable)
    monkeypatch.setattr(local_files, "_rename_exclusive", unavailable)
    file = tmp_path / "new.txt"
    _, failed = await call(tools, "write", file, content="something")
    assert failed and not file.exists()
    assert not list(tmp_path.glob(".mesh-tmp-*"))


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing and read-only semantics")
async def test_locked_and_readonly_files_keep_data_and_revision(tmp_path, tools):
    file = tmp_path / "notes.txt"
    file.write_bytes(b"unchanged")
    assert not (await call(tools, "read", file))[1]
    with file.open("rb") as reader:
        assert (await call(tools, "write", file, content="new"))[1]
        assert reader.read() == file.read_bytes() == b"unchanged"
    file.chmod(stat.S_IREAD)
    try:
        assert (await call(tools, "write", file, content="new"))[1]
        assert file.read_bytes() == b"unchanged"
        assert not list(tmp_path.glob(".mesh-tmp-*"))
    finally:
        file.chmod(stat.S_IWRITE | stat.S_IREAD)
    assert not (await call(tools, "write", file, content="new"))[1]
    assert file.read_bytes() == b"new"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
async def test_symlink_keeps_target_permissions_and_owner(tmp_path, tools):
    file, link = tmp_path / "actual", tmp_path / "alias"
    file.write_bytes(b"first")
    file.chmod(0o751)
    link.symlink_to(file.name)
    before = file.stat()
    assert not (await call(tools, "edit", link, old_text="first", new_text="second"))[1]
    assert not (await call(tools, "write", link, content="final"))[1]
    assert link.is_symlink() and file.read_bytes() == b"final"
    after = file.stat()
    assert stat.S_IMODE(after.st_mode) == 0o751
    assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership")
async def test_owner_change_failure_stops_replacement(tmp_path, tools, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    file = tmp_path / "original"
    file.write_bytes(b"first")
    real_stat = os.stat
    requested = []

    def other_owner(path, *args, **kwargs):
        state = real_stat(path, *args, **kwargs)
        if isinstance(path, str) and Path(path).name.startswith(".mesh-tmp-"):
            return SimpleNamespace(st_uid=state.st_uid + 1, st_gid=state.st_gid)
        return state

    def denied(path, uid, gid):
        requested.append((uid, gid))
        raise PermissionError("cannot preserve ownership")

    with monkeypatch.context() as m:
        m.setattr(os, "stat", other_owner)
        m.setattr(os, "chown", denied)
        _, failed = await call(tools, "write", file, content="updated")
    assert requested == [(file.stat().st_uid, file.stat().st_gid)]
    assert failed and file.read_bytes() == b"first"
    assert not list(tmp_path.glob(".mesh-tmp-*"))


async def test_read_preserves_rc3_line_cap(tmp_path, tools):
    file = tmp_path / "record"
    content = "a" * 3000 + "end"
    file.write_bytes(content.encode())
    message, failed = await call(tools, "read", file)
    assert not failed and "line truncated: 3003 chars" in message and content not in message


@pytest.mark.parametrize("exists", [False, True])
def test_darwin_exclusive_rename_binding(tmp_path, monkeypatch, exists):
    """Check argument order, exclusivity and errno mapping without pretending to run APFS."""
    import ctypes
    from types import SimpleNamespace
    from mesh_agent import local_files

    temp = str(tmp_path / "temp")
    target = tmp_path / "café.txt"
    seen = []

    def renamex_np(src, dst, flags):
        seen.append((src, dst, flags))
        return -1 if exists else 0

    def library(name, *, use_errno):
        assert name is None and use_errno
        return SimpleNamespace(renamex_np=renamex_np)

    monkeypatch.setattr(ctypes, "CDLL", library)
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.EEXIST)
    monkeypatch.setattr(local_files, "os", SimpleNamespace(name="posix", fsencode=os.fsencode, strerror=os.strerror))
    monkeypatch.setattr(local_files, "sys", SimpleNamespace(platform="darwin"))
    if exists:
        with pytest.raises(FileExistsError):
            local_files._rename_exclusive(temp, target)
    else:
        local_files._rename_exclusive(temp, target)
    assert seen == [(os.fsencode(temp), os.fsencode(target), 4)]
