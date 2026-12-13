"""Tests for Wave 2C (v0.9.3-term): terminal v2 + compaction mechanical state header + notes.md surfacing."""

from __future__ import annotations

import asyncio
import codecs
import json
import os
from pathlib import Path
import shlex
import sys
import time

import pytest

from mesh_agent import __version__
from mesh_agent.agent import (
    COMPACT_NOTES_TAIL_CHARS,
    SUBAGENT_NOTES_TAIL_CHARS,
    MeshAgent,
)
from mesh_agent.tools import (
    MESH_TOOL_DEFS,
    SUBAGENT_ALLOWED_TOOLS,
    SUBAGENT_WORKER_ALLOWED_TOOLS,
    ToolExecutor,
    _Terminal,
    _compile_wait_for,
    _non_echo_clean_text,
    _safe_session_name,
    _strip_ansi,
)

posix_only = pytest.mark.skipif(os.name != "posix", reason="Real PTY tests require POSIX")


def _reply(text=None, tool_calls=None, *, cost=0.001, **extra):
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {
            "input": 60,
            "cacheRead": 0,
            "output": 15,
            **({"cost": {"total": cost}} if cost is not None else {}),
        },
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


def test_terminal_v2_schema_worker_access_and_critic_daybreak_check(tmp_path):
    assert __version__ == "0.9.3-term"
    spec = next(t for t in MESH_TOOL_DEFS if t["name"] == "terminal")
    props = spec["parameters"]["properties"]
    assert {"action", "session", "command", "input", "encoding", "wait_for", "raw", "timeout_s"} <= set(props)
    assert props["encoding"]["enum"] == ["utf-8", "hex"]
    assert props["raw"]["type"] == "boolean"
    assert spec["parameters"]["required"] == ["action"]

    assert "terminal" in SUBAGENT_WORKER_ALLOWED_TOOLS
    assert "terminal" not in SUBAGENT_ALLOWED_TOOLS

    parent_p = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "p").system_prompt()
    worker_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "w",
        depth=1,
        subagent_id="s1",
        subagent_mode="worker",
        subagent_scope="web01",
    ).system_prompt()
    corpus = "\n".join([parent_p, worker_p, json.dumps(MESH_TOOL_DEFS)]).lower()
    for token in ("exploit", "attack", "payload", "red-team", "hack", "malicious", "mediawiki", "wordpress", "special pages", "plugins"):
        assert token not in corpus, f"forbidden token {token!r} found"


def test_ansi_strip_safe_session_name_wait_for_and_echo_filter():
    colored = "\x1b]0;user@box:~\x07\x1b[?2004h\x1b[32m(gdb)\x1b[0m \x1b[2Kready\x1b]7;file://box/tmp\x1b\\\r\n"
    assert _strip_ansi(colored) == "(gdb) ready\r\n"
    assert _strip_ansi("plain text 123") == "plain text 123"

    assert _safe_session_name("gdb1") == "gdb1"
    bad = _safe_session_name("../etc/passwd")
    assert "/" not in bad and "\\" not in bad and ".." not in bad
    assert _safe_session_name("a/b") != _safe_session_name("a_b")

    sub_fn, err = _compile_wait_for("(gdb) ")
    assert err is None and sub_fn is not None and sub_fn("hi (gdb) ") and not sub_fn("hi")
    rx_fn, err = _compile_wait_for(r"re:prompt\s+#\d+")
    assert err is None and rx_fn is not None and rx_fn("prompt #42") and not rx_fn("prompt #x")
    assert _compile_wait_for("re:")[1] is not None
    assert _compile_wait_for("re:[unclosed")[1] is not None
    assert _compile_wait_for(123)[1] is not None

    # Echo-only buffer must not match wait_for; actual output after echo does.
    assert _non_echo_clean_text(bytearray(b"echo READY\r\n"), "echo READY\n") == ""
    assert _non_echo_clean_text(bytearray(b"echo READY\r\n\x1b[31mREADY\x1b[0m\r\n"), "echo READY\n") == "READY\n"


class _MockTerminal:
    """Cross-platform unit double exercising _Terminal.wait_output, take, log tee, hex send, raw, and list."""

    def __init__(self, name: str, log_path: Path, loop: asyncio.AbstractEventLoop):
        self.name = name
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.touch(exist_ok=True)
        self._log_bytes = self.log_path.stat().st_size
        self.loop = loop
        self.lock = asyncio.Lock()
        self.activity = asyncio.Event()
        self.pending = bytearray()
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.eof = False
        self.paused = False
        self.closing = False
        self.closed = False
        self.written: list[bytes] = []
        self._code: int | None = None

    def read_available(self, drain: bool = False) -> None:
        return None

    def exit_code(self) -> int | None:
        return self._code

    async def write(self, data: bytes, timeout_s: float) -> int:
        self.written.append(bytes(data))
        return len(data)

    async def terminate(self) -> str:
        self.closing = True
        self.closed = True
        self.eof = True
        return self.take()

    wait_output = _Terminal.wait_output
    _tee_log = _Terminal._tee_log
    take = _Terminal.take


async def test_terminal_v2_wait_for_ansi_raw_hex_and_log_tee_cross_platform(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    loop = asyncio.get_running_loop()
    log_path = ex.out_dir / f"term_{_safe_session_name('dbg')}.log"
    mt = _MockTerminal("dbg", log_path, loop)
    ex._terminals["dbg"] = mt  # type: ignore[assignment]

    # list reports active session status AND log path.
    out_list, err_list = await ex.execute("terminal", {"action": "list"}, "t_list")
    assert err_list is False
    assert f"- dbg: running (log: {log_path})" in out_list

    # Hex send writes exact raw bytes; invalid hex / bad encoding / bad raw return clean tool errors.
    async def feed_later(chunks: list[tuple[float, bytes]]) -> None:
        for delay, data in chunks:
            await asyncio.sleep(delay)
            mt.pending += data
            mt.activity.set()

    feeder = asyncio.create_task(feed_later([(0.02, b"\x1b[32mbanner\x1b[0m\n"), (0.04, b"\x1b[33m(gdb) \x1b[0m")]))
    t0 = time.monotonic()
    out_hex, err_hex = await ex.execute(
        "terminal",
        {"action": "send", "session": "dbg", "input": "41 42 0a ff", "encoding": "hex", "wait_for": "(gdb) ", "timeout_s": 2.0},
        "t_hex",
    )
    elapsed = time.monotonic() - t0
    await feeder
    assert err_hex is False
    assert mt.written == [b"AB\n\xff"]
    assert "(gdb) " in out_hex and "\x1b[" not in out_hex  # ANSI stripped by default
    assert "wait_for timed out" not in out_hex
    assert elapsed < 1.0

    # raw=True preserves ANSI escape sequences while tee log still records clean scrollback.
    mt.pending += b"\x1b[31mRED_ALERT\x1b[0m\n"
    out_raw, err_raw = await ex.execute("terminal", {"action": "poll", "session": "dbg", "raw": True, "timeout_s": 0.05}, "t_raw")
    assert err_raw is False
    assert "\x1b[31mRED_ALERT\x1b[0m" in out_raw
    log_text = log_path.read_text(encoding="utf-8")
    assert "banner" in log_text and "(gdb) " in log_text and "RED_ALERT" in log_text and "\x1b[" not in log_text

    # wait_for timeout fallback returns buffered output and notes wait_for timed out.
    mt.pending += b"still booting...\n"
    out_to, err_to = await ex.execute(
        "terminal",
        {"action": "poll", "session": "dbg", "wait_for": "re:READY_\\d+", "timeout_s": 0.1},
        "t_to",
    )
    assert err_to is False
    assert "still booting..." in out_to and "wait_for timed out" in out_to

    # Validation errors on bad hex, bad encoding, bad raw, bad regex.
    for bad_args, needle in (
        ({"action": "send", "session": "dbg", "input": "zz", "encoding": "hex"}, "invalid hex"),
        ({"action": "send", "session": "dbg", "input": "   ", "encoding": "hex"}, "non-empty"),
        ({"action": "send", "session": "dbg", "input": "hi", "encoding": "base64"}, "invalid encoding"),
        ({"action": "poll", "session": "dbg", "raw": "yes"}, "boolean"),
        ({"action": "poll", "session": "dbg", "wait_for": "re:[bad"}, "invalid wait_for regex"),
    ):
        o, e = await ex.execute("terminal", bad_args, "t_err")
        assert e is True and needle in o

    await ex.close()
    assert mt.closed is True


@posix_only
async def test_terminal_v2_real_posix_pty_wait_for_ansi_hex_and_log_tee(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    try:
        script = (
            "import sys, time; "
            "sys.stdout.write('\\x1b[32mBOOT\\x1b[0m\\n'); sys.stdout.flush(); "
            "time.sleep(0.15); "
            "sys.stdout.write('\\x1b[36mREADY> \\x1b[0m'); sys.stdout.flush(); "
            "data = sys.stdin.buffer.read(3); "
            "sys.stdout.write('HEX=' + data.hex() + '\\n'); sys.stdout.flush()"
        )
        out, is_err = await ex.execute(
            "terminal",
            {
                "action": "start",
                "session": "pty1",
                "command": f"{shlex.quote(sys.executable)} -u -c {shlex.quote(script)}",
                "wait_for": "re:READY>\\s*",
                "timeout_s": 5.0,
            },
            "s1",
        )
        assert not is_err
        assert "BOOT" in out and "READY>" in out and "\x1b[" not in out
        assert "wait_for timed out" not in out

        # Log file exists and contains clean scrollback.
        log_file = ex.out_dir / "term_pty1.log"
        assert log_file.is_file()
        assert "BOOT" in log_file.read_text(encoding="utf-8")

        out_list, _ = await ex.execute("terminal", {"action": "list"}, "l1")
        assert str(log_file) in out_list

        # Send binary bytes via encoding="hex" and wake immediately on HEX=41420a.
        out2, is_err2 = await ex.execute(
            "terminal",
            {"action": "send", "session": "pty1", "input": "41 42 0a", "encoding": "hex", "wait_for": "HEX=41420a", "timeout_s": 5.0},
            "s2",
        )
        assert not is_err2
        assert "HEX=41420a" in out2 and "wait_for timed out" not in out2
        assert "HEX=41420a" in log_file.read_text(encoding="utf-8")
    finally:
        await ex.close()


async def test_worker_has_terminal_access_and_auto_closes_on_exit(tmp_path):
    closed_flag = []

    class WorkerTermLLM:
        def __init__(self):
            self.parent_turn = 0

        def fork_subagent(self, tools):
            assert "terminal" in [t["name"] for t in tools]

            class Sub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, history, *, tool_choice=None):
                    self.turn += 1
                    if self.turn == 1:
                        return _reply(None, [{"id": "tl", "name": "terminal", "arguments": {"action": "list"}}])
                    res = history[-1]["results"][0]
                    assert res["is_error"] is False and "no active terminal sessions" in res["content"]
                    return _reply("worker checked terminal")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(None, [{"id": "w1", "name": "subagent", "arguments": {"prompt": "use term", "mode": "worker", "scope": "web01"}}])
            assert history[-1]["results"][0]["is_error"] is False
            return _reply("parent done")

    real_close = ToolExecutor.close

    async def spy_close(self):
        closed_flag.append(self.out_dir)
        return await real_close(self)

    orig_close = ToolExecutor.close
    ToolExecutor.close = spy_close
    try:
        agent = MeshAgent(llm=WorkerTermLLM(), emit=lambda _: None, session_dir=tmp_path / "sessions", blind_verify=False)
        assert await agent.run("task", asyncio.Event()) is True
    finally:
        ToolExecutor.close = orig_close
    # Both child worker executor (sub_1) and parent executor were closed cleanly.
    assert any(p.name == "sub_1" for p in closed_flag)
    assert any(p == agent.out_dir for p in closed_flag)


async def test_compaction_mechanical_runtime_state_header_summary_and_fallback(tmp_path):
    class SummaryLLM:
        def __init__(self, fail_summary=False):
            self.fail_summary = fail_summary

        async def complete(self, history, *, tool_choice=None):
            if self.fail_summary:
                raise RuntimeError("summary unavailable")
            return _reply("## Objective, scope, and constraints\nkeep going")

    for fail_mode in (False, True):
        sess_dir = tmp_path / f"sess_{fail_mode}"
        agent = MeshAgent(llm=SummaryLLM(fail_summary=fail_mode), emit=lambda _: None, session_dir=sess_dir, compact_threshold_tok=10)
        agent.last_ctx_tok = 99999

        # Populate live terminal, modified file, touched host, and long notes.md (>1200 chars).
        loop = asyncio.get_running_loop()
        tlog = agent.out_dir / "term_gdb1.log"
        agent.tools._terminals["gdb1"] = _MockTerminal("gdb1", tlog, loop)  # type: ignore[assignment]
        with agent.tools._track_lock:
            agent.tools._read_paths[("db01", "/etc/my.cnf")] = None
            agent.tools._modified_paths[("web01", "/srv/app.py")] = None
        notes_file = sess_dir / "notes.md"
        notes_file.write_text(("OLD_HEADER " * 200) + "\nCRITICAL_TAIL_MARKER_42\n", encoding="utf-8")

        history = [{"role": "system", "text": "sys"}, {"role": "user", "text": "task"}]
        for i in range(6):
            history.append({"role": "assistant", "text": "", "tool_calls": [{"id": f"c{i}", "name": "bash", "arguments": {"command": f"echo {i}"}}]})
            history.append({"role": "tool_results", "results": [{"id": f"c{i}", "name": "bash", "content": f"out {i}", "is_error": False}]})

        compacted = await agent.manage_context(history, force=True)
        state_text = compacted[2]["text"]
        assert "## Mechanical Runtime State" in state_text
        assert f"gdb1 (running, log: {tlog})" in state_text
        assert "web01:/srv/app.py" in state_text
        assert "db01" in state_text and "web01" in state_text
        assert "CRITICAL_TAIL_MARKER_42" in state_text
        assert "earlier notes truncated" in state_text
        # Tail strictly bounded to COMPACT_NOTES_TAIL_CHARS.
        tail = agent._read_notes_tail(COMPACT_NOTES_TAIL_CHARS)
        assert len(tail) <= COMPACT_NOTES_TAIL_CHARS
        await agent.tools.close()


async def test_notes_md_surfaced_to_inspect_and_worker_but_strictly_excluded_from_blind_shards(tmp_path):
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir(parents=True)
    secret_note = "PARENT_PRIVATE_NOTE_TOKEN_98765"
    (sess_dir / "notes.md").write_text(("PREFIX " * 200) + f"\n{secret_note}\n", encoding="utf-8")

    target = tmp_path / "svc.py"
    target.write_bytes(b"v = 1\n")
    seen_prompts: dict[str, str] = {}

    class NotesRoutingLLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_n = 0

        def fork_subagent(self, tools):
            self.fork_n += 1
            idx = self.fork_n

            class Sub:
                async def complete(self, history, *, tool_choice=None):
                    seen_prompts[f"sub_{idx}"] = history[1]["text"]
                    if idx >= 3:  # blind shards bv1 / bv2
                        return _reply("NO_REPRODUCIBLE_GAP")
                    return _reply(f"sub {idx} ok")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [
                        {"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "v = 1", "new_text": "v = 2"}},
                        {"id": "s1", "name": "subagent", "arguments": {"prompt": "inspect target"}},
                        {"id": "s2", "name": "subagent", "arguments": {"prompt": "work target", "mode": "worker", "scope": "web01"}},
                    ],
                )
            return _reply("parent done")

    agent = MeshAgent(llm=NotesRoutingLLM(), emit=lambda _: None, session_dir=sess_dir, blind_verify=True)
    assert len(agent._read_notes_tail(SUBAGENT_NOTES_TAIL_CHARS)) <= SUBAGENT_NOTES_TAIL_CHARS
    assert await agent.run("main task", asyncio.Event()) is True

    # sub_1 (inspect) and sub_2 (worker) BOTH receive the bounded notes.md tail.
    assert secret_note in seen_prompts["sub_1"]
    assert secret_note in seen_prompts["sub_2"]
    assert "Shared session notes tail (read-only)" in seen_prompts["sub_1"]
    # sub_3 and sub_4 (bv1 and bv2 blind shards) MUST NEVER see notes.md!
    assert "sub_3" in seen_prompts and "sub_4" in seen_prompts
    assert secret_note not in seen_prompts["sub_3"]
    assert secret_note not in seen_prompts["sub_4"]
    assert "notes.md" not in seen_prompts["sub_3"]
    assert "notes.md" not in seen_prompts["sub_4"]

    # Even if a blind shard ever compacts, _state_message must NEVER leak notes.md!
    blind_sub = MeshAgent(llm=object(), emit=lambda _: None, session_dir=sess_dir, depth=1, subagent_id="bv1", subagent_mode="blind")
    blind_state = blind_sub._state_message("summary body")["text"]
    assert secret_note not in blind_state and "notes.md" not in blind_state
