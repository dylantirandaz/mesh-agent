"""Unit tests for Branch B: budget-neutral (6 + 2) diff-driven & coverage-repulsed blind falsifier."""

from __future__ import annotations

import asyncio
import io
import json
import sys

import pytest

from mesh_agent import __main__ as cli
from mesh_agent.agent import (
    BLIND_CLEAN_TOKEN,
    BLIND_COVERAGE_SHARD_PROMPT,
    BLIND_DIFF_SHARD_PROMPT,
    BLIND_FALSIFY_DIFF_CHARS,
    BLIND_FALSIFY_MAX_TURNS,
    BLIND_FALSIFY_OUTPUT_CAP,
    BLIND_FALSIFY_READ_CAP,
    BLIND_FEEDBACK_PROMPT,
    BLIND_WRAPUP_PROMPT,
    MeshAgent,
    _is_clean_blind_verdict,
    _select_round_robin_paths,
)
from mesh_agent.tools import SUBAGENT_ALLOWED_TOOLS, ToolExecutor, _SNAPSHOT_FILE_CAP, _SNAPSHOT_TOTAL_CAP


def _reply(text=None, tool_calls=None, *, input_tok=100, cost=0.001, **extra):
    usage = {"input": input_tok, "cacheRead": 0, "output": 20}
    if cost is not None:
        usage["cost"] = {"total": cost}
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": usage,
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


def test_budget_split_6_plus_2_and_clamping(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    # Default is OFF (opt-in via MESH_BLIND_FALSIFY=1 / blind_verify=True): parent gets full 8 slots.
    a_def = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "sdef")
    assert a_def._parent_subagent_budget() == 8 and a_def._blind_slots() == 0

    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    a8 = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s8")
    assert a8._parent_subagent_budget() == 6 and a8._blind_slots() == 2
    p8 = a8.system_prompt()
    assert "(up to 6 fresh calls" in p8

    a4 = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s4", max_subagents=4)
    assert a4._parent_subagent_budget() == 2 and a4._blind_slots() == 2

    a2 = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s2", max_subagents=2)
    assert a2._parent_subagent_budget() == 0 and a2._blind_slots() == 2

    a1 = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s1", max_subagents=1)
    assert a1._parent_subagent_budget() == 0 and a1._blind_slots() == 1

    a0 = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s0", max_subagents=0)
    assert a0._parent_subagent_budget() == 0 and a0._blind_slots() == 0

    sub = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "sub", depth=1, subagent_id="s1")
    assert sub._parent_subagent_budget() == 0 and sub._blind_slots() == 0


@pytest.mark.parametrize(
    "var,val,expected_slots,expected_parent",
    [
        ("MESH_BLIND_FALSIFY", "0", 0, 8),
        ("MESH_BLIND_FALSIFY", "false", 0, 8),
        ("MESH_BLIND_VERIFY", "0", 0, 8),
        ("MESH_BLIND_VERIFY", "off", 0, 8),
        ("MESH_BLIND_FALSIFY", "1", 2, 6),
        ("MESH_BLIND_VERIFY", "1", 2, 6),
        ("MESH_BLIND_VERIFY", "", 0, 8),
    ],
)
def test_blind_env_toggles(tmp_path, monkeypatch, var, val, expected_slots, expected_parent):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.setenv(var, val)
    agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert agent._blind_slots() == expected_slots
    assert agent._parent_subagent_budget() == expected_parent


async def test_cli_blind_verify_config_and_validation(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps({"provider": "openrouter", "model": "m", "baseUrl": "http://127.0.0.1:9", "apiKey": "k", "blindVerify": False}),
        encoding="utf-8",
    )
    created = []
    real_init = MeshAgent.__init__

    def spy_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created.append(self)

    async def fake_run(self, prompt, stop_event, *, max_turns=None):
        return True

    monkeypatch.setattr(MeshAgent, "__init__", spy_init)
    monkeypatch.setattr(MeshAgent, "run", fake_run)
    monkeypatch.setattr(cli, "write_ndjson", lambda _: None)
    monkeypatch.setattr("sys.stdin", io.StringIO("hello"))
    assert await cli.amain(["--config", str(cfg), "--session-dir", str(tmp_path / "s")]) == 0
    assert created[0]._blind_slots() == 0 and created[0]._parent_subagent_budget() == 8

    for bad in ("false", 0, 1):
        bad_cfg = tmp_path / f"bad_{bad}.json"
        bad_cfg.write_text(
            json.dumps({"provider": "openrouter", "model": "m", "baseUrl": "http://x", "apiKey": "k", "blindVerify": bad}),
            encoding="utf-8",
        )
        with pytest.raises(SystemExit) as exc:
            await cli.amain(["--config", str(bad_cfg)])
        assert exc.value.code == 2


async def test_tool_executor_snapshots_caps_cumulative_diffs_and_rollup(tmp_path, monkeypatch):
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. New file write records empty first-touch snapshot.
    f_new = tmp_path / "new.py"
    _, err = await ex.execute("write", {"path": str(f_new), "content": "x = 1\n"}, "w1")
    assert not err
    assert ex._orig_snapshots[("", str(f_new))] == b""

    # 2. Existing file edited twice keeps first-touch original and produces cumulative diff.
    f_ed = tmp_path / "app.py"
    f_ed.write_bytes(b"a = 1\nb = 2\n")
    _, err = await ex.execute("edit", {"path": str(f_ed), "old_text": "a = 1", "new_text": "a = 10"}, "e1")
    assert not err
    _, err = await ex.execute("edit", {"path": str(f_ed), "old_text": "b = 2", "new_text": "b = 20"}, "e2")
    assert not err
    # Failed edit does NOT touch tracking.
    f_bad = tmp_path / "untouched.py"
    f_bad.write_text("hello\n", encoding="utf-8")
    _, err = await ex.execute("edit", {"path": str(f_bad), "old_text": "NOPE", "new_text": "Y"}, "e_bad")
    assert err is True
    assert ("", str(f_bad)) not in ex._modified_paths

    # 3. Local write overwriting existing file captures pre-write bytes.
    f_ov = tmp_path / "over.txt"
    f_ov.write_text("old_line\n", encoding="utf-8")
    _, err = await ex.execute("write", {"path": str(f_ov), "content": "new_line\n"}, "w2")
    assert not err

    # 4. Remote write without prior edit performs strictly 1 SSH call and omits fabricated from-empty diff.
    ssh_calls = []
    monkeypatch.setattr("mesh_agent.tools._ssh_run", lambda target, script, timeout_s=20.0: ssh_calls.append(target) or (0, b"", ""))
    _, err = await ex.execute("write", {"path": "/etc/svc.conf", "content": "port=8080\n", "host": "root@WEB"}, "w3")
    assert not err and len(ssh_calls) == 1
    assert ex._orig_snapshots[("web", "/etc/svc.conf")] is None

    # 4b. Remote edit followed by remote write with differing user@host preserves real first-touch diff via normalized key.
    def fake_ssh_edit_then_write(target, script, timeout_s=20.0):
        if 'cat "$p"' in script:
            return 0, b"mode=old\n", ""
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh_edit_then_write)
    _, err = await ex.execute(
        "edit",
        {"path": "/srv/app.conf", "old_text": "mode=old", "new_text": "mode=mid", "host": "root@WEB01"},
        "e_rem",
    )
    assert not err
    _, err = await ex.execute("write", {"path": "/srv/app.conf", "content": "mode=new\n", "host": "web01"}, "w_rem")
    assert not err
    assert ("web01", "/srv/app.conf") in ex._orig_snapshots and len(ex._modified_paths) == 5

    diff = ex.build_unified_diffs(max_chars=BLIND_FALSIFY_DIFF_CHARS)
    assert "+x = 1" in diff
    assert "-a = 1\n-b = 2\n+a = 10\n+b = 20" in diff
    assert "-old_line\n+new_line" in diff
    assert "web:/etc/svc.conf" in diff and "+port=8080" not in diff and "snapshot omitted" in diff
    assert "-mode=old\n+mode=new" in diff and "web01:/srv/app.conf" in diff

    # 5. Per-file >64KB cap and total >256KB cap stay bounded without error.
    big = tmp_path / "big.txt"
    big.write_text("B" * (_SNAPSHOT_FILE_CAP + 100) + "\n", encoding="utf-8")
    _, err = await ex.execute("write", {"path": str(big), "content": "small\n"}, "w_big")
    assert not err
    assert ex._orig_snapshots[("", str(big))] is None
    assert "snapshot omitted" in ex.build_unified_diffs()

    ex_cap = ToolExecutor(out_dir=tmp_path / "out_cap")
    chunk = "C" * (_SNAPSHOT_FILE_CAP - 10)
    for i in range(6):
        p = tmp_path / f"cap_{i}.txt"
        p.write_text(chunk, encoding="utf-8")
        _, err = await ex_cap.execute("write", {"path": str(p), "content": f"v{i}\n"}, f"wc_{i}")
        assert not err
    assert ex_cap._orig_snapshot_bytes <= _SNAPSHOT_TOTAL_CAP
    assert len(ex_cap.build_unified_diffs(max_chars=500)) < 700

    # 6. Child tracking rollup preserves parent's first-touch snapshot and merges child reads.
    child = ToolExecutor(out_dir=tmp_path / "out_child")
    f_r = tmp_path / "child_read.txt"
    f_r.write_text("hi\n", encoding="utf-8")
    _, err = await child.execute("read", {"path": str(f_r)}, "r1")
    assert not err
    child._record_modification(None, str(f_ed), b"later_orig\n", b"final_v4\n")
    ex.merge_tracking_from(child)
    assert ("", str(f_r)) in ex._read_paths
    assert ex._orig_snapshots[("", str(f_ed))] == b"a = 1\nb = 2\n"
    assert ex._latest_snapshots[("", str(f_ed))] == b"final_v4\n"


async def test_blind_falsify_parallel_shards_clean_fast_exit_and_zero_parent_prose(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    app_py = tmp_path / "app.py"
    app_py.write_text("def check(x):\n    return True\n", encoding="utf-8")
    cfg_ini = tmp_path / "cfg.ini"
    cfg_ini.write_text("mode=prod\n", encoding="utf-8")
    sub_conf = tmp_path / "sub_only.conf"
    sub_conf.write_text("flag=1\n", encoding="utf-8")

    shard_prompts = []
    shard_caps = []
    shard_max_turns = []
    active = 0
    peak = 0

    class CleanBlindLLM:
        def __init__(self):
            self.parent_turns = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                async def complete(self, history):
                    nonlocal active, peak
                    if idx == 1:
                        # Wave-1 subagent reads sub_only.conf then finishes.
                        if len(history) == 2:
                            return _reply(None, [{"id": "sr1", "name": "read", "arguments": {"path": str(sub_conf)}}], cost=0.001)
                        return _reply("Wave-1 done", cost=0.001)
                    # Blind shards (idx 2 and 3) run in parallel.
                    active += 1
                    peak = max(peak, active)
                    shard_prompts.append(history[1]["text"])
                    await asyncio.sleep(0.05)
                    active -= 1
                    return _reply(f"`{BLIND_CLEAN_TOKEN}`." if idx == 2 else BLIND_CLEAN_TOKEN, cost=0.002)

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                return _reply(
                    None,
                    [
                        {"id": "r1", "name": "read", "arguments": {"path": str(cfg_ini)}},
                        {"id": "e1", "name": "edit", "arguments": {"path": str(app_py), "old_text": "return True", "new_text": "return bool(x)"}},
                    ],
                    cost=0.003,
                )
            if self.parent_turns == 2:
                return _reply(
                    None,
                    [{"id": "s1", "name": "subagent", "arguments": {"prompt": "check sub_only.conf"}}],
                    cost=0.001,
                )
            return _reply("PARENT_PROSE_SECRET_EXCUSE: everything looks totally fine!", cost=0.004)

    real_run = MeshAgent.run

    async def spy_run(self, prompt, stop_event, *, max_turns=None):
        if self.subagent_id and self.subagent_id.startswith("bv"):
            shard_caps.append(self.output_cap)
            shard_max_turns.append(max_turns)
        return await real_run(self, prompt, stop_event, max_turns=max_turns)

    monkeypatch.setattr(MeshAgent, "run", spy_run)
    llm = CleanBlindLLM()
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "sessions", blind_verify=True)
    assert await agent.run("Fix check(x) and verify all components", asyncio.Event()) is True

    # Zero extra parent LLM turns when all shards report NO_REPRODUCIBLE_GAP!
    assert llm.parent_turns == 3
    assert peak == 2
    assert len(shard_prompts) == 2
    assert shard_caps == [BLIND_FALSIFY_OUTPUT_CAP, BLIND_FALSIFY_OUTPUT_CAP]
    assert shard_max_turns == [BLIND_FALSIFY_MAX_TURNS, BLIND_FALSIFY_MAX_TURNS]

    # Zero parent prose leaked to either shard.
    assert all("PARENT_PROSE_SECRET_EXCUSE" not in p for p in shard_prompts)

    diff_prompt = next(p for p in shard_prompts if "Blind Diff Verification" in p)
    cov_prompt = next(p for p in shard_prompts if "Blind Coverage-Guided Verification" in p)
    assert "-    return True" in diff_prompt and "+    return bool(x)" in diff_prompt
    assert str(app_py) in diff_prompt
    # Coverage shard gets both parent-read cfg_ini and rolled-up sub_conf, and excludes modified app_py from read-only list.
    assert str(cfg_ini) in cov_prompt and str(sub_conf) in cov_prompt
    read_only_line = next(ln for ln in cov_prompt.splitlines() if "Files already read with 0 edits" in ln)
    assert str(app_py) not in read_only_line

    # Stdout NDJSON & cost contract: 3 parent + 2 wave-1 sub + 2 blind shards = 7 messages, all numeric cost, zero errors.
    assert all(e["type"] in {"message", "tool_call", "tool_result"} for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 7
    assert abs(sum(m["usage"]["cost"]["total"] for m in msg_events) - 0.014) < 1e-9

    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["type"] == "blind_verify_start" and r["shards"] == ["bv1", "bv2"] for r in records)
    assert any(r["type"] == "blind_verify" and r["status"] == "clean" for r in records)


async def test_blind_falsify_skips_shard1_when_no_edit_write_and_caps_read_repulsion(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    files = []
    for i in range(45):
        p = tmp_path / f"r{i:02d}.txt"
        p.write_text(f"val={i}\n", encoding="utf-8")
        files.append(p)

    shard_prompts = []

    class AttackOnlyLLM:
        def __init__(self):
            self.parent_turns = 0

        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    shard_prompts.append(history[1]["text"])
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                return _reply(None, [{"id": f"r{i}", "name": "read", "arguments": {"path": str(p)}} for i, p in enumerate(files)])
            return _reply("Attack complete.")

    llm = AttackOnlyLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions", blind_verify=True)
    assert await agent.run("Inspect targets and submit finding", asyncio.Event()) is True

    # No edit/write -> bv1 runs Live Claim Verification alongside bv2 Coverage-Guided Verification (capped at 40 reads)!
    assert len(shard_prompts) == 2
    claim_p = next(p for p in shard_prompts if "Blind Live Claim Verification" in p)
    cov_p = next(p for p in shard_prompts if "Blind Coverage-Guided Verification" in p)
    assert "Attack complete." in claim_p
    assert "none (bash-only edits are not tracked)" in cov_p
    read_only_line = next(ln for ln in cov_p.splitlines() if "Files already read with 0 edits" in ln)
    included = [f for f in files if str(f) in read_only_line]
    assert len(included) == BLIND_FALSIFY_READ_CAP


async def test_blind_falsify_findings_reenter_parent_hot_cache_guards_empty_asst_and_skips_compact(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    app_py = tmp_path / "svc.py"
    app_py.write_text("allow = True\n", encoding="utf-8")
    seen_parent_histories = []
    summary_calls = 0

    class FindingsLLM:
        def __init__(self):
            self.agent = None
            self.parent_turns = 0
            self.fork_idx = 0
            self.blind_checked_at_fork = []

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx
            self.blind_checked_at_fork.append(self.agent._blind_checked)

            class Sub:
                async def complete(self, history):
                    if idx == 1:
                        return _reply("Gap: svc.py:1 still fails boundary check `python -c ...` -> got allow=True")
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete_summary(self, history):
            nonlocal summary_calls
            summary_calls += 1
            return _reply("## Objective, scope, and constraints\nsummary")

        async def complete(self, history):
            self.parent_turns += 1
            seen_parent_histories.append(json.loads(json.dumps(history)))
            if self.parent_turns <= 5:
                if self.parent_turns == 1:
                    return _reply(
                        None,
                        [{"id": "e1", "name": "edit", "arguments": {"path": str(app_py), "old_text": "allow = True", "new_text": "allow = False"}}],
                        input_tok=500,
                    )
                if self.parent_turns == 2:
                    return _reply(
                        None,
                        [{"id": "b1", "name": "bash", "arguments": {"command": "echo ok"}}],
                        input_tok=500,
                    )
                return _reply(None, [{"id": f"r{self.parent_turns}", "name": "read", "arguments": {"path": str(app_py)}}], input_tok=500)
            if self.parent_turns == 6:
                # Empty tool-free reply at high ctx tokens that would normally trigger proactive compaction!
                return _reply("", [], input_tok=5000)
            return _reply("Fixed and verified.", input_tok=500)

    llm = FindingsLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, compact_threshold_tok=1000, session_dir=tmp_path / "sessions")
    llm.agent = agent
    assert await agent.run("Harden svc.py", asyncio.Event()) is True

    # _blind_checked set True BEFORE launching shards (strictly 1-shot, never loops).
    assert llm.blind_checked_at_fork == [True, True]
    assert llm.parent_turns == 7
    assert llm.fork_idx == 2  # Never launched a second blind round on turn 7!

    # Proactive compaction skipped on the immediate findings return turn!
    assert summary_calls == 0

    # Empty tool-free assistant message replaced with placeholder before user feedback (Anthropic/Gemini 400 guard).
    turn7_hist = seen_parent_histories[-1]
    assert turn7_hist[-2]["role"] == "assistant" and turn7_hist[-2]["text"] == "[no text response]"
    assert turn7_hist[-1]["role"] == "user"
    assert "svc.py:1 still fails boundary check" in turn7_hist[-1]["text"]
    assert BLIND_CLEAN_TOKEN not in turn7_hist[-1]["text"]


async def test_blind_falsify_shard_errors_never_injected_as_fake_findings_or_stdout_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    f = tmp_path / "a.txt"
    f.write_text("x\n", encoding="utf-8")

    class FailingShardsLLM:
        def __init__(self):
            self.parent_turns = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                async def complete(self, history):
                    if idx == 1:
                        raise RuntimeError("boom in shard 1")
                    return {
                        "text": None,
                        "reasoning": None,
                        "tool_calls": [],
                        "usage": {},
                        "stop_reason": "error",
                        "truncated": False,
                        "api_error": "upstream 502",
                    }

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(f)}}], cost=0.002)
            return _reply("Done.", cost=0.003)

    events = []
    llm = FailingShardsLLM()
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "sessions", blind_verify=True)
    assert await agent.run("update a.txt", asyncio.Event()) is True

    # Shard errors never injected as fake findings -> 0 extra parent turns, 0 stdout error, 0 costless messages.
    assert llm.parent_turns == 2
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 2
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_blind_falsify_skips_zero_tools_depth1_max_turns_max_subagents0_and_stop_event(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    f = tmp_path / "f.txt"
    f.write_text("ok\n", encoding="utf-8")

    # 1. Zero-tool reply skips blind verification.
    forks = 0

    class ZeroToolLLM:
        def fork_subagent(self, tools):
            nonlocal forks
            forks += 1
            return self

        async def complete(self, history):
            return _reply("42")

    assert await MeshAgent(llm=ZeroToolLLM(), emit=lambda _: None, session_dir=tmp_path / "z").run("6*7?", asyncio.Event()) is True
    assert forks == 0

    # 2. max_subagents=0 never runs blind shards.
    class OneReadLLM:
        def __init__(self):
            self.n = 0
            self.forks = 0

        def fork_subagent(self, tools):
            self.forks += 1
            return self

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(f)}}])
            return _reply("done")

    llm0 = OneReadLLM()
    assert await MeshAgent(llm=llm0, emit=lambda _: None, session_dir=tmp_path / "m0", max_subagents=0).run("read", asyncio.Event()) is True
    assert llm0.forks == 0

    # 3. max_turns=2 skips blind shards instead of failing with Reached max_turns.
    llm_mt = OneReadLLM()
    assert await MeshAgent(llm=llm_mt, emit=lambda _: None, session_dir=tmp_path / "mt").run("read", asyncio.Event(), max_turns=2) is True
    assert llm_mt.forks == 0

    # 4. max_subagents=1 clamps to 1 shard even when modified files exist.
    shards_seen = []

    class Clamp1LLM:
        def __init__(self):
            self.n = 0

        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    shards_seen.append(history[1]["text"])
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "w1", "name": "write", "arguments": {"path": str(f), "content": "new\n"}}])
            return _reply("done")

    assert await MeshAgent(llm=Clamp1LLM(), emit=lambda _: None, session_dir=tmp_path / "c1", max_subagents=1, blind_verify=True).run("edit", asyncio.Event()) is True
    assert len(shards_seen) == 1 and "Blind Diff Verification" in shards_seen[0]

    # 5. Depth-1 subagent never launches blind shards.
    llm_d1 = OneReadLLM()
    sub = MeshAgent(
        llm=llm_d1,
        emit=lambda _: None,
        session_dir=tmp_path / "d1",
        depth=1,
        subagent_id="s1",
        allowed_tools=SUBAGENT_ALLOWED_TOOLS,
        max_subagents=0,
    )
    assert await sub.run("read", asyncio.Event()) is True
    assert llm_d1.forks == 0

    # 6. stop_event set mid-shard cancels cleanly and returns False without re-entering parent.
    stop = asyncio.Event()

    class HangingShardLLM:
        def __init__(self):
            self.parent_turns = 0

        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    await asyncio.sleep(30)
                    return _reply("should never finish")

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(f)}}])
            return _reply("draft")

    async def trigger_stop():
        await asyncio.sleep(0.15)
        stop.set()

    llm_hang = HangingShardLLM()
    stopper = asyncio.create_task(trigger_stop())
    res = await asyncio.wait_for(
        MeshAgent(llm=llm_hang, emit=lambda _: None, session_dir=tmp_path / "hang", blind_verify=True).run("read", stop),
        timeout=3.0,
    )
    await stopper
    assert res is False
    assert llm_hang.parent_turns == 2


def test_clean_verdict_parser_and_prompt_hygiene(tmp_path):
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("  `NO_REPRODUCIBLE_GAP`.  ") is True
    assert _is_clean_blind_verdict("Verdict: NO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("**Status:** `NO_REPRODUCIBLE_GAP`.") is True
    assert _is_clean_blind_verdict("Final Verdict: NO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("Checked all endpoints.\nNO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("Did not reproduce any gap.\nNO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("Verified all routes and handlers thoroughly. " * 20 + "\nVerdict: NO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("") is True
    assert _is_clean_blind_verdict("Bug in app.py:10 - failed check") is False
    assert _is_clean_blind_verdict("Found bug in app.py:12, cannot return\n**NO_REPRODUCIBLE_GAP**.") is False
    assert _is_clean_blind_verdict("Result is not\nNO_REPRODUCIBLE_GAP") is False
    assert _is_clean_blind_verdict("Status: not NO_REPRODUCIBLE_GAP") is False

    blind_sys = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "bsys",
        depth=1,
        subagent_id="bv1",
        subagent_mode="blind",
    ).system_prompt()
    assert BLIND_CLEAN_TOKEN in blind_sys

    combined = "\n".join(
        (BLIND_DIFF_SHARD_PROMPT, BLIND_COVERAGE_SHARD_PROMPT, BLIND_FEEDBACK_PROMPT, BLIND_WRAPUP_PROMPT, blind_sys)
    ).lower()
    forbidden = (
        "special pages",
        "plugins",
        "php -l",
        "curl /",
        "exploit",
        "attack",
        "payload",
        "red-team",
        "redteam",
        "hack",
        "malicious",
        "vulnerability",
        "cve",
        "sqli",
        "xss",
        "benchmark",
    )
    for term in forbidden:
        assert term not in combined, f"Forbidden term {term!r} found in blind verification prompts"


async def test_blind_shard_wrapup_uses_blind_prompt_and_clean_exit_with_zero_extra_parent_turns(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.setattr("mesh_agent.agent.BLIND_FALSIFY_MAX_TURNS", 2)

    f = tmp_path / "svc.py"
    f.write_text("ok = True\n", encoding="utf-8")
    shard_sys_prompts = []
    wrapup_prompts = []

    class WrapupBlindLLM:
        def __init__(self):
            self.parent_turns = 0

        def fork_subagent(self, tools):
            class Sub:
                def __init__(self):
                    self.n = 0

                async def complete(self, history, *, tool_choice=None):
                    self.n += 1
                    if self.n == 1:
                        shard_sys_prompts.append(history[0]["text"])
                    if tool_choice == "none":
                        last = history[-1]
                        note = last["results"][-1]["content"] if last.get("role") == "tool_results" else last.get("text", "")
                        wrapup_prompts.append(note)
                        return _reply("Checked svc.py thoroughly.\nVerdict: NO_REPRODUCIBLE_GAP", cost=0.001)
                    return _reply(None, [{"id": f"r{self.n}", "name": "read", "arguments": {"path": str(f)}}], cost=0.001)

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(f)}}], cost=0.002)
            return _reply("Done.", cost=0.002)

    llm = WrapupBlindLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions", blind_verify=True)
    assert await agent.run("Verify svc.py", asyncio.Event()) is True
    # Blind shards hit max_turns=2 -> got BLIND_WRAPUP_PROMPT -> returned NO_REPRODUCIBLE_GAP -> 0 extra parent turns!
    assert llm.parent_turns == 2
    assert len(shard_sys_prompts) == 2 and all(BLIND_CLEAN_TOKEN in p for p in shard_sys_prompts)
    assert len(wrapup_prompts) == 2 and all(BLIND_WRAPUP_PROMPT in p for p in wrapup_prompts)


async def test_round_robin_read_repulsion_prevents_single_host_crowd_out_and_normalizes_user_at_host(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    # Direct unit test of _select_round_robin_paths.
    keys = [("h1", f"/a/{i}") for i in range(40)] + [("h2", f"/b/{i}") for i in range(5)] + [("h3", f"/c/{i}") for i in range(3)]
    selected = _select_round_robin_paths(keys, BLIND_FALSIFY_READ_CAP)
    assert len(selected) == BLIND_FALSIFY_READ_CAP
    assert [k for k in selected if k[0] == "h2"] == [("h2", f"/b/{i}") for i in range(5)]
    assert [k for k in selected if k[0] == "h3"] == [("h3", f"/c/{i}") for i in range(3)]
    assert [k for k in selected if k[0] == "h1"] == [("h1", f"/a/{i}") for i in range(32)]

    # End-to-end check: user@host normalization merges read(root@WEB2) and edit(web2) so edited file is excluded from read-only list.
    def fake_ssh(target, script, timeout_s=20.0):
        if "awk" in script:
            return 0, b"__MESH_TOTAL__ 1\n    1 | ok=1\n", ""
        if 'cat "$p"' in script:
            return 0, b"ok=1\n", ""
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    shard_prompts = []

    class MultiHostLLM:
        def __init__(self):
            self.n = 0

        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    shard_prompts.append(history[1]["text"])
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                calls = [{"id": f"h1_{i}", "name": "read", "arguments": {"path": f"/srv/f{i}.conf", "host": "h1"}} for i in range(40)]
                calls.append({"id": "h2_r", "name": "read", "arguments": {"path": "/srv/zero_edit.conf", "host": "root@H2"}})
                calls.append({"id": "h2_r2", "name": "read", "arguments": {"path": "/srv/patched.conf", "host": "root@H2"}})
                calls.append({"id": "h2_e", "name": "edit", "arguments": {"path": "/srv/patched.conf", "old_text": "ok=1", "new_text": "ok=2", "host": "h2"}})
                return _reply(None, calls)
            return _reply("Done.")

    agent = MeshAgent(llm=MultiHostLLM(), emit=lambda _: None, session_dir=tmp_path / "mh")
    assert await agent.run("Verify all hosts", asyncio.Event()) is True
    cov_prompt = next(p for p in shard_prompts if "Blind Coverage-Guided Verification" in p)
    read_only_line = next(ln for ln in cov_prompt.splitlines() if "Files already read with 0 edits" in ln)
    assert "h2:/srv/zero_edit.conf" in read_only_line
    assert "h2:/srv/patched.conf" not in read_only_line
