"""End-to-end integration tests for unified v0.9.3-rc1 (Wave 2A + 2B + 2C)."""

from __future__ import annotations

import asyncio
import os
import subprocess

from mesh_agent import __version__
from mesh_agent.agent import BLIND_CLEAN_TOKEN, MeshAgent
from mesh_agent.tools import (
    SUBAGENT_ALLOWED_TOOLS,
    SUBAGENT_WORKER_ALLOWED_TOOLS,
    ToolExecutor,
)


def _reply(text=None, tool_calls=None, *, cost=0.002, **extra):
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {"input": 100, "cacheRead": 0, "output": 20, "cost": {"total": cost}},
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


async def test_v093_rc1_compaction_header_includes_bash_and_search_touched_hosts(tmp_path, monkeypatch):
    monkeypatch.setattr("mesh_agent.tools._ssh_run", lambda target, script, timeout_s=20.0: (0, b"ok\n", ""))
    agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "sessions")

    _, e1 = await agent.tools.execute("bash", {"command": "hostname", "host": "root@APP01"}, "b1")
    assert not e1
    _, e2 = await agent.tools.execute("search", {"mode": "files", "path": "/srv", "host": "db02"}, "s1")
    assert not e2

    header = agent._runtime_state_header()
    assert "- Touched hosts: app01, db02" in header
    state_msg = agent._state_message("summary body")
    assert "- Touched hosts: app01, db02" in state_msg["text"]


async def test_v093_rc1_revert_after_cycle1_triggers_cycle2_delta_recheck(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.setenv("MESH_BLIND_MAX_CYCLES", "2")

    assert __version__ == "0.9.3-rc2"
    target = tmp_path / "handler.py"
    target.write_text("def ok():\n    return 1\n", encoding="utf-8")

    shard_prompts: list[str] = []

    class RevertCycle2LLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            names = {t["name"] for t in tools}
            assert names == set(SUBAGENT_ALLOWED_TOOLS) == {"bash", "read", "search"}

            class Sub:
                async def complete(self, history, *, tool_choice=None):
                    shard_prompts.append(history[1]["text"])
                    if len(shard_prompts) == 1:
                        return _reply(f"Gap in {target}:2 - return 2 broke caller")
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history, *, tool_choice=None):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(None, [{"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "return 1", "new_text": "return 2"}}])
            if self.parent_turn == 2:
                return _reply("candidate done")
            if self.parent_turn == 3:
                # Parent reverts using edit(revert=True) after Cycle 1 findings -> must trigger Cycle-2 bv1_c2!
                return _reply(None, [{"id": "rev1", "name": "edit", "arguments": {"path": str(target), "revert": True}}])
            return _reply("reverted and done")

    agent = MeshAgent(llm=RevertCycle2LLM(), emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await agent.run("Update handler safely", asyncio.Event()) is True
    assert target.read_text(encoding="utf-8") == "def ok():\n    return 1\n"
    # Cycle 1 ran bv1 + bv2 (2 shards), then post-revert Cycle 2 ran bv1_c2 (3rd shard) cleanly!
    assert len(shard_prompts) == 3
    assert "Blind Post-Fix Re-Verification" in shard_prompts[2]
    assert "`bash`, `read`, and `search` only" in shard_prompts[2]
    assert os.path.realpath(str(target)) in shard_prompts[2]


async def test_v093_rc1_remote_search_rg_branch_and_syntax_abspath(tmp_path, monkeypatch):
    # (a) Remote search rg branch pipes through `rg --color=never -e`, preserving Rust regexes (no POSIX ERE downgrade).
    captured_scripts: list[str] = []

    def fake_ssh(target, script, timeout_s=20.0):
        captured_scripts.append(script)
        return 0, b"/srv/app.py:1:def foo():\n", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, err = await ex.execute("search", {"mode": "symbols", "pattern": r"foo\d*", "path": "/srv", "host": "web01"}, "s1")
    assert not err and "def foo" in out
    assert "rg --color=never -e" in captured_scripts[0]

    # (b) External syntax linter receives os.path.abspath(path_str) (safe for leading-dash filenames).
    seen_cmd: list[list[str]] = []
    dash_file = tmp_path / "-weird.sh"
    dash_file.write_text("echo ok\n", encoding="utf-8")

    monkeypatch.setattr("shutil.which", lambda prog: "/usr/bin/bash" if prog == "bash" else None)

    def fake_run(cmd, **kwargs):
        seen_cmd.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr("subprocess.run", fake_run)
    assert ToolExecutor._check_syntax_hint(str(dash_file), "echo ok\n", None) is None
    assert len(seen_cmd) == 1
    assert os.path.isabs(seen_cmd[0][2])
    assert SUBAGENT_WORKER_ALLOWED_TOOLS == frozenset({"bash", "read", "search", "edit", "write", "terminal"})
