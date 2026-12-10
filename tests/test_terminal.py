import asyncio
import os
import re
import shlex
import sys
import time

import pytest

from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor

posix_only = pytest.mark.skipif(os.name != "posix", reason="PTY sessions require POSIX")
BASH = "bash --norc --noprofile"


@pytest.fixture
async def ex(tmp_path):
    executor = ToolExecutor(out_dir=tmp_path / "out")
    yield executor
    await executor.close()


async def term(ex, action, session="s", **kw):
    return await ex.execute("terminal", {"action": action, "session": session, **kw}, "t")


async def read_until(ex, session, needle, seen="", limit=10.0):
    """Accumulate poll output until needle shows up (or the session exits / limit elapses)."""
    end = time.monotonic() + limit
    while needle not in seen and time.monotonic() < end:
        out, is_err = await term(ex, "poll", session, timeout_s=0.5)
        assert not is_err, out
        seen += out
        if "exited with code" in out:
            break
    return seen


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


async def wait_dead(pid, limit=3.0):
    end = time.monotonic() + limit
    while alive(pid) and time.monotonic() < end:
        await asyncio.sleep(0.02)
    return not alive(pid)


def test_terminal_tool_is_declared():
    spec = next(t for t in MESH_TOOL_DEFS if t["name"] == "terminal")
    props = spec["parameters"]["properties"]
    assert props["action"]["enum"] == ["start", "send", "poll", "stop"]
    assert spec["parameters"]["required"] == ["action", "session"]
    assert {"command", "input", "timeout_s"} <= set(props)


# 7. invalid usage returns tool errors without raising


@pytest.mark.parametrize(
    "args",
    [
        {"action": "explode", "session": "s"},
        {"session": "s"},
        {"action": "poll", "session": ""},
        {"action": "poll", "session": "   "},
        {"action": "poll"},
        {"action": "poll", "session": "nope"},
        {"action": "send", "session": "nope", "input": "x"},
        {"action": "poll", "session": "s", "timeout_s": "soon"},
    ],
)
async def test_invalid_usage_is_a_tool_error(ex, args):
    out, is_err = await ex.execute("terminal", args, "t")
    assert is_err and out.startswith("error:")


async def test_stop_unknown_session_is_idempotent(ex):
    out, is_err = await term(ex, "stop", "never-started")
    assert not is_err
    assert await term(ex, "stop", "never-started") == (out, False)


@pytest.mark.skipif(os.name == "posix", reason="only checks the non-POSIX refusal")
async def test_start_is_refused_without_posix(ex):
    out, is_err = await term(ex, "start")
    assert is_err and "POSIX" in out


@posix_only
async def test_send_requires_input_and_duplicate_start_is_error(ex):
    await term(ex, "start", command="sleep 30", timeout_s=0.1)
    out, is_err = await term(ex, "send")
    assert is_err and "input" in out
    out, is_err = await term(ex, "start", command="sleep 30", timeout_s=0.1)
    assert is_err and "already exists" in out
    out, is_err = await term(ex, "poll", timeout_s=0)
    assert not is_err and "running" in out


@posix_only
async def test_concurrent_duplicate_starts_create_one_session(ex):
    results = await asyncio.gather(
        term(ex, "start", command="sleep 30", timeout_s=0.1),
        term(ex, "start", command="sleep 30", timeout_s=0.1),
    )
    assert [is_error for _, is_error in results].count(False) == 1
    assert [is_error for _, is_error in results].count(True) == 1
    assert "already exists" in next(out for out, is_error in results if is_error)
    out, is_error = await term(ex, "poll", timeout_s=0)
    assert not is_error and "running" in out


@posix_only
async def test_start_of_missing_program_reports_exit_not_exception(ex):
    out, is_err = await term(ex, "start", command="definitely-not-a-real-program-xyz", timeout_s=3)
    assert not is_err
    assert "exited with code 127" in out


# 1. persistent state


@posix_only
async def test_shell_state_persists_across_calls(ex, tmp_path):
    work = os.path.realpath(tmp_path)
    out, is_err = await term(ex, "start", command=BASH)
    assert not is_err and "running" in out
    seen = out
    out, _ = await term(ex, "send", input=f"export MESH_T=kept; cd {shlex.quote(work)}\n")
    seen += out
    out, _ = await term(ex, "send", input='echo "state:$MESH_T:$(pwd -P)"\n')
    seen += out
    seen = await read_until(ex, "s", f"state:kept:{work}", seen)
    assert f"state:kept:{work}" in seen


# 2. PTY and interactive input


@posix_only
async def test_child_sees_a_tty_and_interactive_input_works(ex):
    script = (
        "import sys; print('tty', sys.stdin.isatty(), sys.stdout.isatty()); "
        "name = input('name? '); print('hello ' + name)"
    )
    out, _ = await term(ex, "start", command=f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", timeout_s=5)
    seen = await read_until(ex, "s", "name? ", out)
    assert "tty True True" in seen and "name? " in seen
    out, is_err = await term(ex, "send", input="bob\n", timeout_s=5)
    assert not is_err
    seen = await read_until(ex, "s", "exited with code 0", out)
    assert "hello bob" in seen


@posix_only
async def test_send_does_not_append_newline(ex):
    await term(ex, "start", command="cat", timeout_s=0.2)
    out, _ = await term(ex, "send", input="partial", timeout_s=2)
    assert "partial" in out  # terminal echo
    out, _ = await term(ex, "poll", timeout_s=0.3)
    assert "partial" not in out  # not echoed again, and cat has not received a line yet


# 3. no duplication, exit reported


@posix_only
async def test_poll_output_is_not_duplicated_and_exit_is_reported(ex):
    out, _ = await term(ex, "start", command="echo first; sleep 0.4; echo second; exit 3", timeout_s=5)
    seen = await read_until(ex, "s", "exited with code 3", out)
    assert seen.count("first") == 1 and seen.count("second") == 1
    assert "exited with code 3" in seen
    out, is_err = await term(ex, "poll", timeout_s=0)
    assert not is_err and "first" not in out and "second" not in out and "exited with code 3" in out
    out, is_err = await term(ex, "send", input="x\n")
    assert is_err and "exited" in out


@posix_only
async def test_send_returns_only_new_output(ex):
    out, _ = await term(ex, "start", command="cat", timeout_s=0.2)
    out1, _ = await term(ex, "send", input="alpha\n", timeout_s=3)
    assert "alpha" in out1
    out2, _ = await term(ex, "send", input="beta\n", timeout_s=3)
    assert "beta" in out2 and "alpha" not in out2


@posix_only
async def test_idle_verbose_process_has_bounded_backlog(ex):
    from mesh_agent.tools import _TERMINAL_BACKLOG

    await term(ex, "start", command="yes verbose-line", timeout_s=0.2)
    await asyncio.sleep(0.3)
    assert len(ex._terminals["s"].pending) <= _TERMINAL_BACKLOG + 65536
    out, is_err = await term(ex, "poll", timeout_s=0.2)
    assert not is_err and "spilled" in out


# 4. stop / close


@posix_only
async def test_stop_kills_whole_process_group_and_is_idempotent(ex):
    out, _ = await term(ex, "start", command="sleep 60 & echo child=$!; echo leader=$$; wait", timeout_s=3)
    seen = await read_until(ex, "s", "leader=", out)
    child = int(re.search(r"child=(\d+)", seen).group(1))
    leader = int(re.search(r"leader=(\d+)", seen).group(1))
    assert alive(child) and alive(leader)
    out, is_err = await term(ex, "stop")
    assert not is_err and "stopped" in out
    assert await wait_dead(leader) and await wait_dead(child)
    assert await term(ex, "stop") == ("session s not found (already stopped)", False)
    out, is_err = await term(ex, "poll")
    assert is_err
    out, is_err = await term(ex, "start", command="echo again", timeout_s=3)  # name is reusable
    assert not is_err and "again" in out


@posix_only
async def test_stop_returns_final_output(ex):
    await term(ex, "start", session="t2", command="trap 'echo bye; exit' HUP TERM; echo up; while :; do sleep 0.05; done", timeout_s=2)
    out, is_err = await term(ex, "stop", "t2")
    assert not is_err and "bye" in out


@posix_only
async def test_close_stops_every_session_and_is_idempotent(ex):
    pids = []
    for name in ("a", "b"):
        out, _ = await term(ex, "start", name, command="echo pid=$$; exec sleep 60", timeout_s=3)
        seen = await read_until(ex, name, "pid=", out)
        pids.append(int(re.search(r"pid=(\d+)", seen).group(1)))
    assert all(alive(p) for p in pids)
    await ex.close()
    await ex.close()
    assert all([await wait_dead(p) for p in pids])
    assert ex._terminals == {}
    out, is_err = await term(ex, "poll", "a")
    assert is_err


@posix_only
async def test_close_ends_a_poll_that_is_waiting(ex):
    await term(ex, "start", command="sleep 60", timeout_s=0.1)
    waiting = asyncio.create_task(term(ex, "poll", timeout_s=30))
    await asyncio.sleep(0.2)
    started = time.monotonic()
    await ex.close()
    await asyncio.wait_for(waiting, timeout=5)
    assert time.monotonic() - started < 5


@posix_only
async def test_cancelled_poll_leaves_session_usable_and_close_cleans_up(ex):
    out, _ = await term(ex, "start", command="echo pid=$$; exec sleep 60", timeout_s=3)
    pid = int(re.search(r"pid=(\d+)", await read_until(ex, "s", "pid=", out)).group(1))
    waiting = asyncio.create_task(term(ex, "poll", timeout_s=30))
    await asyncio.sleep(0.1)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    out, is_err = await term(ex, "poll", timeout_s=0)
    assert not is_err and "running" in out
    await ex.close()
    assert await wait_dead(pid)


# 5. same-session serialization


@posix_only
async def test_same_session_calls_are_serialized(ex):
    await term(ex, "start", command="sleep 30", timeout_s=0.1)
    order = []

    async def call(label, **kw):
        result = await term(ex, "poll", **kw)
        order.append(label)
        return result

    slow = asyncio.create_task(call("slow", timeout_s=0.6))
    await asyncio.sleep(0.1)
    fast = asyncio.create_task(call("fast", timeout_s=0))
    await asyncio.gather(slow, fast)
    assert order == ["slow", "fast"]


@posix_only
async def test_concurrent_sends_do_not_steal_or_interleave_output(ex):
    await term(ex, "start", command="cat", timeout_s=0.2)
    first, second = await asyncio.gather(
        term(ex, "send", input="one\n", timeout_s=2),
        term(ex, "send", input="two\n", timeout_s=2),
    )
    assert "one" in first[0] and "two" not in first[0]
    assert "two" in second[0]


@posix_only
async def test_different_sessions_do_not_block_each_other(ex):
    await term(ex, "start", "a", command="sleep 30", timeout_s=0.1)
    await term(ex, "start", "b", command="sleep 30", timeout_s=0.1)
    slow = asyncio.create_task(term(ex, "poll", "a", timeout_s=2))
    await asyncio.sleep(0.1)
    started = time.monotonic()
    await term(ex, "poll", "b", timeout_s=0)
    assert time.monotonic() - started < 1
    slow.cancel()
    await asyncio.gather(slow, return_exceptions=True)


# 6. bash timeout cap removed


async def test_bash_timeout_above_600_is_honored(ex, monkeypatch):
    seen = []
    real_wait_for = asyncio.wait_for

    async def recording_wait_for(aw, timeout=None):
        seen.append(timeout)
        return await real_wait_for(aw, timeout)

    monkeypatch.setattr("mesh_agent.tools.asyncio.wait_for", recording_wait_for)
    await ex.exec_bash("echo ok", 1200, "t")
    assert 1200 in seen


async def test_bash_default_timeout_is_still_120(ex, monkeypatch):
    seen = []
    real_wait_for = asyncio.wait_for

    async def recording_wait_for(aw, timeout=None):
        seen.append(timeout)
        return await real_wait_for(aw, timeout)

    monkeypatch.setattr("mesh_agent.tools.asyncio.wait_for", recording_wait_for)
    await ex.execute("bash", {"command": "echo ok"}, "t")
    assert 120 in seen
