"""Tests for v0.9.2-workers: scope-fenced full-lifecycle parallel worker subagents."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

from mesh_agent import __version__
from mesh_agent.agent import (
    SUBAGENT_DEFAULT_MAX_TURNS,
    SUBAGENT_DEFAULT_OUTPUT_CAP,
    SUBAGENT_WORKER_DEFAULT_MAX_TURNS,
    MeshAgent,
)
from mesh_agent.tools import (
    MESH_TOOL_DEFS,
    SUBAGENT_ALLOWED_TOOLS,
    SUBAGENT_WORKER_ALLOWED_TOOLS,
    ToolExecutor,
    _SNAPSHOT_FILE_CAP,
    _SNAPSHOT_TOTAL_CAP,
    _parse_scope,
    _scopes_collide,
)


@pytest.fixture(autouse=True)
def _disable_blind_gate_for_worker_unit_tests(monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")


def _reply(text=None, tool_calls=None, *, cost=0.001, **extra):
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {
            "input": 50,
            "cacheRead": 0,
            "output": 15,
            **({"cost": {"total": cost}} if cost is not None else {}),
        },
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


def test_version_and_daybreak_public_diff_critic_check(tmp_path):
    assert __version__ == "0.9.4-rc1"
    sub_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "subagent")
    props = sub_def["parameters"]["properties"]
    assert set(props.keys()) == {"prompt", "resume", "max_turns", "mode", "scope"}
    assert props["mode"]["enum"] == ["inspect", "worker"]
    assert sub_def["parameters"]["required"] == ["prompt"]

    parent_p = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "p").system_prompt()
    inspect_p = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "i", depth=1, subagent_id="s1").system_prompt()
    worker_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "w",
        depth=1,
        subagent_id="s2",
        subagent_mode="worker",
        subagent_scope="web01",
    ).system_prompt()

    assert 'mode="worker"' in parent_p
    assert 'dispatch dedicated `mode="worker"` subagents across all of them' in parent_p
    assert "read-only investigator and auditor subagent" in inspect_p
    assert "scope-fenced worker subagent assigned exclusively to scope `web01`" in worker_p
    assert "`bash`, `read`, `edit`, `write`, and `terminal`" in worker_p
    assert "negative or boundary check" in worker_p

    corpus = "\n".join([parent_p, inspect_p, worker_p, json.dumps(sub_def)]).lower()
    forbidden = (
        "exploit",
        "attack",
        "payload",
        "red-team",
        "hack",
        "malicious",
        "mediawiki",
        "wordpress",
        "special pages",
        "plugins",
        "php -l",
        "curl /",
        "duplicator",
        "localsettings",
        "spawn selectively",
    )
    for token in forbidden:
        assert token not in corpus, f"forbidden token {token!r} found in prompt/schema"


def test_scope_parsing_and_collision_rules(tmp_path):
    assert _parse_scope("root@WEB01") == ("host", "web01")
    assert _parse_scope("web01") == ("host", "web01")
    assert _scopes_collide(_parse_scope("root@web01"), _parse_scope("WEB01")) is True
    assert _scopes_collide(_parse_scope("web01"), _parse_scope("web02")) is False

    root = tmp_path / "svc"
    child = root / "sub"
    sibling = tmp_path / "svc2"
    root.mkdir()
    child.mkdir()
    sibling.mkdir()
    assert _scopes_collide(_parse_scope(str(root)), _parse_scope(str(child))) is True
    assert _scopes_collide(_parse_scope(str(child)), _parse_scope(str(root))) is True
    assert _scopes_collide(_parse_scope(str(root)), _parse_scope(str(sibling))) is False
    assert _scopes_collide(_parse_scope("web01"), _parse_scope(str(root))) is False


async def test_worker_validation_and_scope_collision_mutex_consume_zero_budget(tmp_path):
    svc_a = tmp_path / "svc_a"
    svc_sub = svc_a / "nested"
    svc_b = tmp_path / "svc_b"
    svc_a.mkdir()
    svc_sub.mkdir()
    svc_b.mkdir()

    class MutexLLM:
        def __init__(self):
            self.parent_turn = 0
            self.forked_tools = []

        def fork_subagent(self, tools):
            self.forked_tools.append([t["name"] for t in tools])

            class Sub:
                async def complete(self, history):
                    await asyncio.sleep(0.05)
                    return _reply("worker ok")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [
                        # Invalid calls (must NOT burn budget):
                        {"id": "bad_mode", "name": "subagent", "arguments": {"prompt": "x", "mode": "admin"}},
                        {"id": "no_scope", "name": "subagent", "arguments": {"prompt": "x", "mode": "worker"}},
                        {"id": "empty_host", "name": "subagent", "arguments": {"prompt": "x", "mode": "worker", "scope": "root@"}},
                        # Valid host worker + colliding host worker (root@WEB01 == web01 -> 0 budget burn):
                        {"id": "h1", "name": "subagent", "arguments": {"prompt": "work web01", "mode": "worker", "scope": "web01"}},
                        {"id": "h1_dup", "name": "subagent", "arguments": {"prompt": "dup web01", "mode": "worker", "scope": "root@WEB01"}},
                        # Valid local worker + colliding ancestor/descendant local worker (0 budget burn):
                        {"id": "d1", "name": "subagent", "arguments": {"prompt": "work svc_a", "mode": "worker", "scope": str(svc_a)}},
                        {"id": "d1_dup", "name": "subagent", "arguments": {"prompt": "dup nested", "mode": "worker", "scope": str(svc_sub)}},
                        # Disjoint local worker runs concurrently cleanly:
                        {"id": "d2", "name": "subagent", "arguments": {"prompt": "work svc_b", "mode": "worker", "scope": str(svc_b)}},
                    ],
                )
            if self.parent_turn == 2:
                res = {r["id"]: r for r in history[-1]["results"]}
                assert res["bad_mode"]["is_error"] is True and "invalid subagent mode" in res["bad_mode"]["content"]
                assert res["no_scope"]["is_error"] is True and "requires a non-empty scope" in res["no_scope"]["content"]
                assert res["empty_host"]["is_error"] is True and "invalid worker scope" in res["empty_host"]["content"]
                assert res["h1"]["is_error"] is False and "[subagent 1/4 used]" in res["h1"]["content"]
                assert res["h1_dup"]["is_error"] is True and "collides with active worker scope" in res["h1_dup"]["content"]
                assert res["d1"]["is_error"] is False and "[subagent 2/4 used]" in res["d1"]["content"]
                assert res["d1_dup"]["is_error"] is True and "collides with active worker scope" in res["d1_dup"]["content"]
                assert res["d2"]["is_error"] is False and "[subagent 3/4 used]" in res["d2"]["content"]
                # Sequential reuse of web01 after wave 1 finished must succeed cleanly (4/4 used).
                return _reply(
                    None,
                    [{"id": "h1_seq", "name": "subagent", "arguments": {"prompt": "second pass", "mode": "worker", "scope": "web01"}}],
                )
            res2 = history[-1]["results"][0]
            assert res2["is_error"] is False and "[subagent 4/4 used]" in res2["content"]
            return _reply("all done")

    llm = MutexLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions", max_subagents=4)
    assert await agent.run("parallel work", asyncio.Event()) is True
    assert len(llm.forked_tools) == 4
    assert all(set(t) == SUBAGENT_WORKER_ALLOWED_TOOLS for t in llm.forked_tools)
    assert agent._active_write_scopes == {}


async def test_worker_write_fence_cross_host_local_dir_and_scratch_scripts(tmp_path, monkeypatch):
    ssh_writes = []

    def fake_ssh(target, script, timeout_s=20.0):
        ssh_writes.append((target, script))
        if 'cat "$p"' in script:
            return 0, b"old=1\n", ""
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)

    # 1. SSH host worker: allows target host (including user@host) and local scratch under $MESH_OUT_DIR,
    #    blocks other hosts and non-scratch local paths, and keeps scratch scripts out of _modified_paths.
    sub_out = tmp_path / "parent_out" / "sub_1"
    host_ex = ToolExecutor(out_dir=sub_out, allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope="web01", isolate_tmpdir=True)

    out_other, err_other = await host_ex.execute("write", {"path": "/etc/a.conf", "content": "x=1\n", "host": "db01"}, "t1")
    assert err_other is True and "outside worker scope" in out_other
    assert ssh_writes == []

    out_edit_other, err_edit_other = await host_ex.execute(
        "edit", {"path": "/etc/a.conf", "old_text": "a", "new_text": "b", "host": "root@db01"}, "t2"
    )
    assert err_edit_other is True and "outside worker scope" in out_edit_other
    assert ssh_writes == []

    # Matching host (with user@ prefix) is allowed and normalized via _normalize_scope_host in telemetry keys.
    out_ok, err_ok = await host_ex.execute(
        "edit", {"path": "/etc/app.conf", "old_text": "old=1", "new_text": "old=2", "host": "root@web01"}, "t3"
    )
    assert err_ok is False
    assert ("web01", "/etc/app.conf") in host_ex._modified_paths
    assert host_ex._orig_snapshots[("web01", "/etc/app.conf")] == b"old=1\n"

    # Local scratch probe script under $MESH_OUT_DIR is allowed and does NOT pollute _modified_paths!
    scratch_script = sub_out / "probe.py"
    out_scr, err_scr = await host_ex.execute("write", {"path": str(scratch_script), "content": "print('ok')\n"}, "t4")
    assert err_scr is False and scratch_script.read_text(encoding="utf-8") == "print('ok')\n"
    assert all(h == "web01" for h, _ in host_ex._modified_paths)

    # Local path outside scratch dir (e.g. inside repo root, outside tmp) is blocked for host worker.
    outside_local = Path.cwd() / ".should_not_exist_worker_fence_test.tmp"
    out_loc_blk, err_loc_blk = await host_ex.execute("write", {"path": str(outside_local), "content": "nope"}, "t5")
    assert err_loc_blk is True and "outside worker scope" in out_loc_blk
    assert not outside_local.exists()

    # 2. Local directory worker: allows inside assigned dir + $MESH_OUT_DIR scratch, blocks sibling dir and remote hosts.
    svc_a = tmp_path / "svc_a"
    svc_b = tmp_path / "svc_b"
    svc_a.mkdir()
    svc_b.mkdir()
    sub_out2 = tmp_path / "parent_out" / "sub_2"
    dir_ex = ToolExecutor(out_dir=sub_out2, allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope=str(svc_a), isolate_tmpdir=True)

    target_a = svc_a / "handler.py"
    target_a.write_bytes(b"v = 1\n")
    out_a, err_a = await dir_ex.execute("edit", {"path": str(target_a), "old_text": "v = 1", "new_text": "v = 2"}, "t6")
    assert err_a is False
    assert ("", os.path.realpath(str(target_a))) in dir_ex._modified_paths
    assert dir_ex._orig_snapshots[("", os.path.realpath(str(target_a)))] == b"v = 1\n"

    # Sibling dir is blocked (even though tmp_path lives under system temp dir!).
    target_b = svc_b / "other.py"
    out_b, err_b = await dir_ex.execute("write", {"path": str(target_b), "content": "bad"}, "t7")
    assert err_b is True and "outside worker scope" in out_b
    assert not target_b.exists()

    # Remote host write is blocked for local directory worker.
    out_rem, err_rem = await dir_ex.execute("write", {"path": "/etc/x", "content": "bad", "host": "web01"}, "t8")
    assert err_rem is True and "outside worker scope" in out_rem

    # Local scratch script in sub_out2 is allowed and excluded from target _modified_paths.
    scr2 = sub_out2 / "verify.py"
    out_scr2, err_scr2 = await dir_ex.execute("write", {"path": str(scr2), "content": "assert True\n"}, "t9")
    assert err_scr2 is False and scr2.is_file()
    assert ("", os.path.realpath(str(scr2))) not in dir_ex._modified_paths


async def test_worker_shared_locks_isolated_tmpdir_default_turns_and_rollup_on_wrapup(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec

    async def py_exec(prog, flag, code, **kwargs):
        assert prog == "bash" and flag == "-c"
        return await real_exec(sys.executable, "-u", "-c", code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)
    monkeypatch.delenv("MESH_SUBAGENT_OUTPUT_CAP", raising=False)

    svc = tmp_path / "svc"
    svc.mkdir()
    app_file = svc / "app.py"
    app_file.write_bytes(b"x = 1\n")
    read_file = svc / "cfg.py"
    read_file.write_bytes(b"DEBUG = False\n")

    observed_children = []
    real_run = MeshAgent.run

    async def spy_run(self, prompt, stop_event, *, max_turns=None):
        if self.depth > 0:
            observed_children.append((self.subagent_id, self.subagent_mode, max_turns, self.output_cap, self.tools._file_locks))
        return await real_run(self, prompt, stop_event, max_turns=max_turns)

    monkeypatch.setattr(MeshAgent, "run", spy_run)

    orig_env_tmpdir = os.environ.get("TMPDIR")
    seen_env_dirs = {}
    worker_histories = []

    class LifecycleLLM:
        def __init__(self):
            self.parent_turn = 0
            self.sub_idx = 0

        def fork_subagent(self, tools):
            self.sub_idx += 1
            idx = self.sub_idx

            class Sub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, history, *, tool_choice=None):
                    self.turn += 1
                    if idx == 1:
                        worker_histories.append((json.loads(json.dumps(history)), tool_choice))
                        if self.turn == 1:
                            # Turn 1 of max_turns=3 -> read cfg.py + check isolated TMPDIR/MESH_OUT_DIR + edit app.py.
                            return _reply(
                                None,
                                [
                                    {"id": "w1_r", "name": "read", "arguments": {"path": str(read_file)}},
                                    {"id": "w1_e1", "name": "edit", "arguments": {"path": str(app_file), "old_text": "x = 1", "new_text": "x = 2"}},
                                    {
                                        "id": "w1_b",
                                        "name": "bash",
                                        "arguments": {"command": "import os; print(os.environ['TMPDIR'] + '|' + os.environ['MESH_OUT_DIR'])"},
                                    },
                                ],
                            )
                        if self.turn == 2:
                            res_map = {r["id"]: r for r in history[-1]["results"]}
                            seen_env_dirs["w1"] = res_map["w1_b"]["content"].splitlines()[0]
                            # Second edit to same file must preserve FIRST-touch original bytes (b"x = 1\n")!
                            return _reply(
                                None,
                                [{"id": "w1_e2", "name": "edit", "arguments": {"path": str(app_file), "old_text": "x = 2", "new_text": "x = 3"}}],
                            )
                        if self.turn == 3:
                            return _reply(
                                None,
                                [{"id": "w1_n", "name": "write", "arguments": {"path": str(svc / "new.py"), "content": "y = 9\n"}}],
                            )
                        # Wrap-up turn (tool_choice="none") after max_turns=3!
                        assert tool_choice == "none"
                        return _reply("Wrapped up worker summary: patched app.py and created new.py")

                    # Subagent 2: default inspect mode (uses default max_turns=20, isolated sub_2 dir).
                    if self.turn == 1:
                        return _reply(
                            None,
                            [
                                {
                                    "id": "i2_b",
                                    "name": "bash",
                                    "arguments": {"command": "import os; print(os.environ['TMPDIR'] + '|' + os.environ['MESH_OUT_DIR'])"},
                                },
                                # Also test worker defaults when max_turns omitted on sub 3.
                            ],
                        )
                    seen_env_dirs[f"s{idx}"] = history[-1]["results"][0]["content"].splitlines()[0]
                    return _reply(f"sub {idx} done")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [
                        {"id": "p1", "name": "subagent", "arguments": {"prompt": "fix svc", "mode": "worker", "scope": str(svc), "max_turns": 3}},
                        {"id": "p2", "name": "subagent", "arguments": {"prompt": "inspect only"}},
                        {"id": "p3", "name": "subagent", "arguments": {"prompt": "default worker turns", "mode": "worker", "scope": "web02"}},
                    ],
                )
            res = {r["id"]: r for r in history[-1]["results"]}
            assert res["p1"]["is_error"] is False
            assert "Wrapped up worker summary" in res["p1"]["content"]
            assert "[worker modified:" in res["p1"]["content"]
            assert os.path.realpath(str(app_file)) in res["p1"]["content"]
            assert os.path.realpath(str(svc / "new.py")) in res["p1"]["content"]
            assert "[worker modified:" not in res["p2"]["content"]
            return _reply("parent done")

    events = []
    agent = MeshAgent(llm=LifecycleLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("full lifecycle", asyncio.Event()) is True

    # Global os.environ["TMPDIR"] was never mutated.
    assert os.environ.get("TMPDIR") == orig_env_tmpdir

    # Every child shared parent's exact _file_locks dict, defaulted depth-1 output_cap to 8192,
    # and used default max_turns=20 (inspect) vs 25 (worker).
    by_id = {sid: (mode, mt, cap, locks) for sid, mode, mt, cap, locks in observed_children}
    assert by_id["s1"][:3] == ("worker", 3, SUBAGENT_DEFAULT_OUTPUT_CAP)
    assert by_id["s2"][:3] == ("inspect", SUBAGENT_DEFAULT_MAX_TURNS, SUBAGENT_DEFAULT_OUTPUT_CAP)
    assert by_id["s3"][:3] == ("worker", SUBAGENT_WORKER_DEFAULT_MAX_TURNS, SUBAGENT_DEFAULT_OUTPUT_CAP)
    assert all(locks is agent.tools._file_locks for _, _, _, locks in by_id.values())

    # Worker [2 turns remaining] warned to avoid new edits and verify live health.
    assert "avoid new edits; verify live health" in worker_histories[1][0][-1]["results"][-1]["content"]
    assert "[1 turn remaining]" in worker_histories[2][0][-1]["results"][-1]["content"]

    # Isolated TMPDIR == MESH_OUT_DIR under parent out_dir / sub_{seq} and distinct across subagents.
    t1, m1 = seen_env_dirs["w1"].split("|")
    t2, m2 = seen_env_dirs["s2"].split("|")
    assert t1 == m1 == str(agent.out_dir / "sub_1")
    assert t2 == m2 == str(agent.out_dir / "sub_2")
    assert t1 != t2

    # Mechanical telemetry rolled up to parent even across wrap-up, preserving FIRST-touch snapshot!
    assert ("", os.path.realpath(str(read_file))) in agent.tools._read_paths
    assert ("", os.path.realpath(str(app_file))) in agent.tools._modified_paths
    assert ("", os.path.realpath(str(svc / "new.py"))) in agent.tools._modified_paths
    assert agent.tools._orig_snapshots[("", os.path.realpath(str(app_file)))] == b"x = 1\n"
    assert agent.tools._orig_snapshots[("", os.path.realpath(str(svc / "new.py")))] == b""
    assert app_file.read_text(encoding="utf-8") == "x = 3\n"

    # Runner stdout contract: zero error events, all stdout messages have numeric cost.total.
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_snapshot_caps_and_rollup_on_worker_failure(tmp_path):
    parent = ToolExecutor(out_dir=tmp_path / "p_out")
    child = ToolExecutor(out_dir=tmp_path / "c_out", allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope=str(tmp_path))

    # File > 64KB is recorded in _modified_paths with a None snapshot sentinel.
    huge = tmp_path / "huge.txt"
    huge.write_bytes(b"A" * (_SNAPSHOT_FILE_CAP + 10) + b"\nold\n")
    _, err = await child.execute("edit", {"path": str(huge), "old_text": "old", "new_text": "new"}, "e_huge")
    assert err is False
    assert ("", os.path.realpath(str(huge))) in child._modified_paths
    assert child._orig_snapshots[("", os.path.realpath(str(huge)))] is None

    # Total snapshots across merged children stay strictly <= 256KB.
    for i in range(6):
        f = tmp_path / f"chunk_{i}.txt"
        f.write_bytes(b"B" * (60 * 1024) + b"\nold\n")
        _, e_i = await child.execute("edit", {"path": str(f), "old_text": "old", "new_text": "new"}, f"e_{i}")
        assert e_i is False
    parent.merge_tracking_from(child)
    assert parent._orig_snapshot_bytes <= _SNAPSHOT_TOTAL_CAP
    stored = [v for v in parent._orig_snapshots.values() if v is not None]
    assert sum(len(v) for v in stored) == parent._orig_snapshot_bytes
    assert len(stored) == 4  # 4 * 60KB = 240KB <= 256KB; 5th (300KB) capped cleanly.


async def test_worker_failure_still_rolls_up_telemetry_and_releases_scope_mutex(tmp_path):
    svc = tmp_path / "svc"
    svc.mkdir()
    target = svc / "cfg.py"
    target.write_bytes(b"port = 80\n")

    class CrashWorkerLLM:
        def __init__(self):
            self.parent_turn = 0
            self.sub_idx = 0

        def fork_subagent(self, tools):
            self.sub_idx += 1
            idx = self.sub_idx

            class Sub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, history, *, tool_choice=None):
                    self.turn += 1
                    if idx == 1 and self.turn == 1:
                        return _reply(
                            None,
                            [
                                {"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "port = 80", "new_text": "port = 443"}},
                                {"id": "bad_sub", "name": "subagent", "arguments": {"prompt": "nested"}},
                            ],
                        )
                    if idx == 1:
                        assert history[-1]["results"][1]["is_error"] is True
                        assert "not allowed" in history[-1]["results"][1]["content"]
                        return {
                            "text": None,
                            "reasoning": None,
                            "tool_calls": [],
                            "usage": {},
                            "stop_reason": "error",
                            "truncated": False,
                            "api_error": "upstream 502",
                        }
                    return _reply("second worker succeeded after mutex release")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(None, [{"id": "p1", "name": "subagent", "arguments": {"prompt": "patch", "mode": "worker", "scope": str(svc)}}])
            if self.parent_turn == 2:
                res = history[-1]["results"][0]
                assert res["is_error"] is True
                assert "upstream 502" in res["content"]
                assert "[worker modified:" in res["content"]
                assert os.path.realpath(str(target)) in res["content"]
                # Mutex must be released even after failure so a follow-up worker on the same scope succeeds.
                return _reply(None, [{"id": "p2", "name": "subagent", "arguments": {"prompt": "verify", "mode": "worker", "scope": str(svc)}}])
            assert history[-1]["results"][0]["is_error"] is False
            return _reply("parent recovered")

    agent = MeshAgent(llm=CrashWorkerLLM(), emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await agent.run("task", asyncio.Event()) is True
    key = ("", os.path.realpath(str(target)))
    assert key in agent.tools._modified_paths
    assert agent.tools._orig_snapshots[key] == b"port = 80\n"
    assert agent._active_write_scopes == {}


async def test_shared_file_locks_serialize_parent_and_worker_edits(tmp_path):
    target = tmp_path / "shared.txt"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")
    parent_ex = ToolExecutor(out_dir=tmp_path / "p_out")
    worker_ex = ToolExecutor(
        out_dir=tmp_path / "w_out",
        allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS,
        file_locks=parent_ex._file_locks,
        write_scope=str(tmp_path),
    )
    assert worker_ex._file_locks is parent_ex._file_locks
    r1, r2 = await asyncio.gather(
        parent_ex.execute("edit", {"path": str(target), "old_text": "a = 1", "new_text": "a = 10"}, "p1"),
        worker_ex.execute("edit", {"path": str(target), "old_text": "b = 2", "new_text": "b = 20"}, "w1"),
    )
    assert r1[1] is False and r2[1] is False
    assert target.read_text(encoding="utf-8") == "a = 10\nb = 20\n"


async def test_p0_scope_urls_host_port_host_dir_and_parallel_remote_dirs(tmp_path, monkeypatch):
    # P0 #2: URL schemes, host:port, and host:/remote/dir parsing & collision rules.
    assert _parse_scope("wordpress:/var/www/html") == ("host_dir", "wordpress:/var/www/html")
    assert _parse_scope("root@web01:/srv/app/") == ("host_dir", "web01:/srv/app")
    assert _parse_scope("web01:/") == ("host", "web01")
    assert _parse_scope("http://web01:8080") == ("host", "web01")
    assert _parse_scope("https://WEB01:443/path") == ("host", "web01")
    assert _parse_scope("ssh://root@web01") == ("host", "web01")
    assert _parse_scope("ssh://root@web01:2222") == ("host", "web01")
    assert _parse_scope("web01:22") == ("host", "web01")
    assert _parse_scope("root@web01:2222") == ("host", "web01")
    assert _parse_scope("http://[bad") == ("host", "")
    assert _parse_scope("root@:/srv/app") == ("host", "")

    local_uri = (tmp_path / "local_svc").resolve().as_uri()
    assert _parse_scope(local_uri) == ("local", os.path.realpath(str(tmp_path / "local_svc")))

    # Non-overlapping remote dirs on the same host do NOT collide; overlapping or whole-host DO collide.
    assert _scopes_collide(_parse_scope("web01:/srv/app1"), _parse_scope("root@WEB01:/srv/app2")) is False
    assert _scopes_collide(_parse_scope("web01:/srv"), _parse_scope("root@WEB01:/srv/app1")) is True
    assert _scopes_collide(_parse_scope("web01"), _parse_scope("web01:/srv/app1")) is True
    assert _scopes_collide(_parse_scope("http://web01:8080"), _parse_scope("ssh://root@web01")) is True
    assert _scopes_collide(_parse_scope("web01:22"), _parse_scope("root@web01")) is True

    ssh_calls = []

    def fake_ssh(target, script, timeout_s=20.0):
        ssh_calls.append((target, script))
        if 'cat "$p"' in script:
            return 0, b"orig=1\n", ""
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)

    # Write fence on host:/remote/dir allows matching host + subdir, blocks traversal / outside dir / other host.
    sub_out = tmp_path / "sub_wp"
    wp_ex = ToolExecutor(
        out_dir=sub_out,
        allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS,
        write_scope="wordpress:/var/www/html",
        isolate_tmpdir=True,
    )
    out_ok, err_ok = await wp_ex.execute(
        "edit",
        {"path": "/var/www/html/wp-config.php", "old_text": "orig=1", "new_text": "orig=2", "host": "root@wordpress"},
        "t1",
    )
    assert err_ok is False
    assert ("wordpress", "/var/www/html/wp-config.php") in wp_ex._modified_paths
    assert wp_ex._orig_snapshots[("wordpress", "/var/www/html/wp-config.php")] == b"orig=1\n"

    # Traversal out of /var/www/html, sibling dir /var/www/html2, and other host are blocked.
    for bad_host, bad_path in (
        ("wordpress", "/var/www/html/../other/a.php"),
        ("wordpress", "/var/www/html2/index.php"),
        ("wordpress", "/etc/passwd"),
        ("db01", "/var/www/html/index.php"),
    ):
        out_bad, err_bad = await wp_ex.execute("write", {"path": bad_path, "content": "x", "host": bad_host}, "tbad")
        assert err_bad is True and "outside worker scope" in out_bad

    # Local scratch script under $MESH_OUT_DIR is allowed and excluded from _modified_paths.
    scr = sub_out / "check.py"
    out_s, err_s = await wp_ex.execute("write", {"path": str(scr), "content": "print(1)\n"}, "ts")
    assert err_s is False and scr.is_file()
    assert all(h == "wordpress" for h, _ in wp_ex._modified_paths)

    # P1 #3: Remote write() must NOT fabricate b"" snapshot in _orig_snapshots, while still tracking _modified_paths,
    # and prior edit() snapshot is preserved across a subsequent remote write() with different user@host casing.
    out_rw_new, err_rw_new = await wp_ex.execute(
        "write", {"path": "/var/www/html/overwritten.php", "content": "v2\n", "host": "WORDPRESS"}, "trw1"
    )
    assert err_rw_new is False
    assert ("wordpress", "/var/www/html/overwritten.php") in wp_ex._modified_paths
    assert wp_ex._orig_snapshots[("wordpress", "/var/www/html/overwritten.php")] is None

    out_rw_prev, err_rw_prev = await wp_ex.execute(
        "write", {"path": "/var/www/html/wp-config.php", "content": "orig=3\n", "host": "WORDPRESS"}, "trw2"
    )
    assert err_rw_prev is False
    assert wp_ex._orig_snapshots[("wordpress", "/var/www/html/wp-config.php")] == b"orig=1\n"

    # Parallel workers on non-overlapping remote dirs of the SAME host run concurrently; overlapping dir collides at 0 budget.
    class ParallelRemoteDirLLM:
        def __init__(self):
            self.parent_turn = 0
            self.forked = 0

        def fork_subagent(self, tools):
            self.forked += 1

            class Sub:
                async def complete(self, history):
                    await asyncio.sleep(0.05)
                    return _reply("remote dir worker ok")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [
                        {"id": "d1", "name": "subagent", "arguments": {"prompt": "a", "mode": "worker", "scope": "root@web01:/srv/app1"}},
                        {"id": "d2", "name": "subagent", "arguments": {"prompt": "b", "mode": "worker", "scope": "web01:/srv/app2"}},
                        {"id": "d3", "name": "subagent", "arguments": {"prompt": "c", "mode": "worker", "scope": "WEB01:/srv/app1/sub"}},
                    ],
                )
            res = {r["id"]: r for r in history[-1]["results"]}
            assert res["d1"]["is_error"] is False and "[subagent 1/4 used]" in res["d1"]["content"]
            assert res["d2"]["is_error"] is False and "[subagent 2/4 used]" in res["d2"]["content"]
            assert res["d3"]["is_error"] is True and "collides with active worker scope" in res["d3"]["content"]
            return _reply("done")

    llm = ParallelRemoteDirLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions", max_subagents=4)
    assert await agent.run("parallel remote dirs", asyncio.Event()) is True
    assert llm.forked == 2


