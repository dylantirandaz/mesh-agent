"""Unit tests for Wave 2B (v0.9.3-oracle): executable oracle discipline, symmetrical -A/-D bv1, and 2-cycle post-fix re-check."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys

import pytest

from mesh_agent import __main__ as cli
from mesh_agent.agent import (
    BLIND_CLAIM_EXCERPT_CHARS,
    BLIND_CLAIM_SHARD_PROMPT,
    BLIND_CLEAN_TOKEN,
    BLIND_COVERAGE_SHARD_PROMPT,
    BLIND_CYCLE2_DIFF_PROMPT,
    BLIND_DIFF_SHARD_PROMPT,
    BLIND_FALSIFY_CYCLE2_MAX_TURNS,
    BLIND_FALSIFY_MAX_TURNS,
    BLIND_FALSIFY_OUTPUT_CAP,
    BLIND_WRAPUP_PROMPT,
    ORACLE_LIST_CAP,
    MeshAgent,
    _blind_max_cycles,
)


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


async def test_oracle_discovery_parent_and_workers_and_write_exclusion(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_MAX_CYCLES", raising=False)

    agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s")
    parent_p = agent.system_prompt()
    assert "$MESH_OUT_DIR/oracles/" in parent_p

    worker_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "sw",
        depth=1,
        subagent_id="s1",
        subagent_mode="worker",
        subagent_scope="web01",
    ).system_prompt()
    assert "$MESH_OUT_DIR/oracles/" in worker_p

    # Parent writing an oracle script via `write` must NOT pollute _modified_paths!
    o1 = agent.out_dir / "oracles" / "check_api.py"
    _, err = await agent.tools.execute("write", {"path": str(o1), "content": "print('ok')\n"}, "w1")
    assert not err
    assert len(agent.tools._modified_paths) == 0

    # Worker oracle under sub_1/oracles/ is also discovered; hidden files are skipped.
    w_oracle_dir = agent.out_dir / "sub_1" / "oracles"
    w_oracle_dir.mkdir(parents=True, exist_ok=True)
    o2 = w_oracle_dir / "check_db.sh"
    o2.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    (agent.out_dir / "oracles" / ".ignored").write_text("hidden\n", encoding="utf-8")

    found = agent._discover_oracles()
    assert str(o1) in found and str(o2) in found
    assert not any(".ignored" in p for p in found)

    # Cap at ORACLE_LIST_CAP cleanly.
    for i in range(ORACLE_LIST_CAP + 5):
        (agent.out_dir / "oracles" / f"extra_{i:02d}.py").write_text("pass\n", encoding="utf-8")
    assert len(agent._discover_oracles()) == ORACLE_LIST_CAP


async def test_symmetrical_a_mode_bv1_claim_reproducer_and_oracle_injection(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_MAX_CYCLES", raising=False)

    f = tmp_path / "target.txt"
    f.write_text("secret=token123\n", encoding="utf-8")
    shard_prompts = {}
    long_claim = "CLAIMED_OUTCOME_START " + " ".join(f"item_{i}=value_{i * 17}" for i in range(160)) + " CLAIMED_OUTCOME_END"
    assert len(long_claim) > BLIND_CLAIM_EXCERPT_CHARS

    class SymmetricalLLM:
        def __init__(self):
            self.agent = None
            self.parent_turns = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                async def complete(self, history):
                    p = history[1]["text"]
                    shard_prompts[f"shard_{idx}"] = p
                    return _reply(BLIND_CLEAN_TOKEN, cost=0.002)

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                oracle_path = self.agent.out_dir / "oracles" / "verify_token.py"
                return _reply(
                    None,
                    [
                        {"id": "r1", "name": "read", "arguments": {"path": str(f)}},
                        {"id": "wo", "name": "write", "arguments": {"path": str(oracle_path), "content": "print('ok')\n"}},
                    ],
                    cost=0.002,
                )
            return _reply(long_claim, cost=0.003)

    llm = SymmetricalLLM()
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "s")
    llm.agent = agent
    assert await agent.run("Investigate target and verify claimed artifact", asyncio.Event()) is True

    # Zero target edits -> BOTH bv1 (Live Claim Verification) and bv2 (Coverage-Guided) run!
    assert llm.parent_turns == 2  # 0 extra parent turns when both return NO_REPRODUCIBLE_GAP
    assert len(shard_prompts) == 2
    claim_p = next(p for p in shard_prompts.values() if "Blind Live Claim Verification" in p)
    cov_p = next(p for p in shard_prompts.values() if "Blind Coverage-Guided Verification" in p)

    # bv1 gets bounded claims excerpt (clipped at <=1500) + oracle path; bv2 gets oracle path + ZERO parent prose!
    assert "CLAIMED_OUTCOME_START" in claim_p and "CLAIMED_OUTCOME_END" in claim_p
    assert "[clipped " in claim_p
    assert "actively disproves a claimed outcome" in claim_p
    assert "is unverified" not in claim_p
    assert "verify_token.py" in claim_p and "verify_token.py" in cov_p
    assert "CLAIMED_OUTCOME_START" not in cov_p


async def test_cycle2_fires_on_post_c1_edits_with_incremental_diff_and_0_turn_clean_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_MAX_CYCLES", raising=False)

    a_py = tmp_path / "a.py"
    b_py = tmp_path / "b.py"
    a_py.write_bytes(b"def f(x):\n    return x\n")
    b_py.write_bytes(b"def g(y):\n    return y\n")

    shard_runs = []

    class TwoCycleLLM:
        def __init__(self):
            self.agent = None
            self.parent_turns = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                async def complete(self, history):
                    p = history[1]["text"]
                    shard_runs.append((idx, p))
                    if idx == 1:
                        return _reply("Bypass on a.py:2 — still accepts empty string", cost=0.002)
                    return _reply(BLIND_CLEAN_TOKEN, cost=0.002)

            return Sub()

        async def complete(self, history):
            self.parent_turns += 1
            if self.parent_turns == 1:
                oracle_path = self.agent.out_dir / "oracles" / "check_a.py"
                return _reply(
                    None,
                    [
                        {"id": "e1", "name": "edit", "arguments": {"path": str(a_py), "old_text": "return x", "new_text": "return str(x)"}},
                        {"id": "e2", "name": "edit", "arguments": {"path": str(b_py), "old_text": "return y", "new_text": "return int(y)"}},
                        {"id": "wo", "name": "write", "arguments": {"path": str(oracle_path), "content": "print('pass')\n"}},
                    ],
                    cost=0.003,
                )
            if self.parent_turns == 2:
                return _reply("Initial edits done.", cost=0.002)
            if self.parent_turns == 3:
                # Parent fixes a.py based on Cycle-1 finding; leaves b.py untouched.
                assert "Bypass on a.py:2" in history[-1]["text"]
                return _reply(
                    None,
                    [{"id": "e3", "name": "edit", "arguments": {"path": str(a_py), "old_text": "return str(x)", "new_text": "return str(x).strip() or 'safe'"}}],
                    cost=0.003,
                )
            return _reply("Fixed a.py and verified.", cost=0.002)

    recorded_meta = []
    real_run = MeshAgent.run

    async def spy_run(self, prompt, stop_event, *, max_turns=None):
        if self.subagent_id and self.subagent_id.startswith("bv"):
            recorded_meta.append((self.subagent_id, max_turns, self.output_cap, self.subagent_mode))
        return await real_run(self, prompt, stop_event, max_turns=max_turns)

    monkeypatch.setattr(MeshAgent, "run", spy_run)
    llm = TwoCycleLLM()
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "s")
    llm.agent = agent
    assert await agent.run("Fix a.py and b.py", asyncio.Event()) is True

    # Cycle 1 ran bv1 + bv2 (max_turns=14); Cycle 2 ran ONLY bv1_c2 (max_turns=10); clean Cycle 2 -> 0 extra parent turns!
    assert llm.parent_turns == 4
    assert len(shard_runs) == 3
    assert recorded_meta == [
        ("bv1", BLIND_FALSIFY_MAX_TURNS, BLIND_FALSIFY_OUTPUT_CAP, "blind"),
        ("bv2", BLIND_FALSIFY_MAX_TURNS, BLIND_FALSIFY_OUTPUT_CAP, "blind"),
        ("bv1_c2", BLIND_FALSIFY_CYCLE2_MAX_TURNS, BLIND_FALSIFY_OUTPUT_CAP, "blind"),
    ]

    c2_prompt = shard_runs[2][1]
    assert "Blind Post-Fix Re-Verification Assignment (Cycle 2)" in c2_prompt
    assert "check_a.py" in c2_prompt
    # Strictly incremental delta: -return str(x) -> +return str(x).strip() or 'safe'; untouched b.py is excluded!
    assert "-    return str(x)" in c2_prompt
    assert "+    return str(x).strip() or 'safe'" in c2_prompt
    assert str(b_py) not in c2_prompt

    # Stdout NDJSON & cost contract intact: 4 parent + 3 blind shards = 7 messages, zero stdout errors.
    assert all(e["type"] in {"message", "tool_call", "tool_result"} for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 7
    assert abs(sum(m["usage"]["cost"]["total"] for m in msg_events) - 0.016) < 1e-9

    records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    starts = [r for r in records if r["type"] == "blind_verify_start"]
    assert [(r["cycle"], r["shards"]) for r in starts] == [(1, ["bv1", "bv2"]), (2, ["bv1_c2"])]


async def test_cycle2_guards_no_new_edits_max_cycles_1_worker_edits_and_never_loops(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_MAX_CYCLES", raising=False)

    a_py = tmp_path / "a.py"
    a_py.write_bytes(b"v = 0\n")

    # 1. Parent makes NO edits after Cycle-1 findings (only read) -> Cycle 2 does NOT fire.
    class NoEditAfterC1LLM:
        def __init__(self):
            self.n = 0
            self.forks = 0

        def fork_subagent(self, tools):
            self.forks += 1
            idx = self.forks

            class Sub:
                async def complete(self, history):
                    return _reply("Gap on a.py:1" if idx == 1 else BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "e1", "name": "edit", "arguments": {"path": str(a_py), "old_text": "v = 0", "new_text": "v = 1"}}])
            if self.n == 2:
                return _reply("Draft 1")
            if self.n == 3:
                return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(a_py)}}])
            return _reply("Confirmed false positive; done.")

    llm1 = NoEditAfterC1LLM()
    assert await MeshAgent(llm=llm1, emit=lambda _: None, session_dir=tmp_path / "s1").run("task", asyncio.Event()) is True
    assert llm1.forks == 2  # Cycle 1 only; Cycle 2 skipped because 0 new edits!

    # 2. MESH_BLIND_MAX_CYCLES=1 disables Cycle 2 even when parent makes new edits.
    monkeypatch.setenv("MESH_BLIND_MAX_CYCLES", "1")
    a_py.write_bytes(b"v = 0\n")

    class EditAfterC1LLM:
        def __init__(self):
            self.n = 0
            self.forks = 0

        def fork_subagent(self, tools):
            self.forks += 1
            idx = self.forks

            class Sub:
                async def complete(self, history):
                    return _reply(f"Gap {idx}" if idx in (1, 3) else BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "e1", "name": "edit", "arguments": {"path": str(a_py), "old_text": "v = 0", "new_text": "v = 1"}},
                        {"id": "b1", "name": "bash", "arguments": {"command": "echo ok"}},
                    ],
                )
            if self.n == 2:
                return _reply("Draft 1")
            if self.n == 3:
                return _reply(
                    None,
                    [
                        {"id": "e2", "name": "edit", "arguments": {"path": str(a_py), "old_text": "v = 1", "new_text": "v = 2"}},
                        {"id": "b2", "name": "bash", "arguments": {"command": "echo ok"}},
                    ],
                )
            if self.n == 4:
                return _reply("Draft 2")
            if self.n == 5:
                return _reply(
                    None,
                    [
                        {"id": "e3", "name": "edit", "arguments": {"path": str(a_py), "old_text": "v = 2", "new_text": "v = 3"}},
                        {"id": "b3", "name": "bash", "arguments": {"command": "echo ok"}},
                    ],
                )
            return _reply("Draft 3")

    llm_mc1 = EditAfterC1LLM()
    assert await MeshAgent(llm=llm_mc1, emit=lambda _: None, session_dir=tmp_path / "s2").run("task", asyncio.Event()) is True
    assert llm_mc1.forks == 2 and llm_mc1.n == 4

    # 3. Even if Cycle 2 returns findings AND MESH_BLIND_MAX_CYCLES=99, hard clamp at 2 makes Cycle 3 impossible!
    monkeypatch.setenv("MESH_BLIND_MAX_CYCLES", "99")
    assert _blind_max_cycles() == 2
    a_py.write_bytes(b"v = 0\n")
    llm_cap = EditAfterC1LLM()
    assert await MeshAgent(llm=llm_cap, emit=lambda _: None, session_dir=tmp_path / "s3").run("task", asyncio.Event()) is True
    assert llm_cap.forks == 3  # Cycle 1 (2) + Cycle 2 (1); Cycle 3 NEVER runs!
    assert llm_cap.n == 6

    # 4. Worker subagent performing post-Cycle-1 edit triggers Cycle 2 cleanly on worker's incremental diff!
    monkeypatch.delenv("MESH_BLIND_MAX_CYCLES", raising=False)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    w_file = work_dir / "mod.py"
    w_file.write_bytes(b"x = 1\n")
    c2_prompts = []

    class WorkerFixLLM:
        def __init__(self):
            self.n = 0
            self.forks = 0

        def fork_subagent(self, tools):
            self.forks += 1
            idx = self.forks

            class Sub:
                def __init__(self):
                    self.t = 0

                async def complete(self, history):
                    self.t += 1
                    if idx == 1:
                        return _reply("Gap on mod.py:1")
                    if idx == 2:
                        return _reply(BLIND_CLEAN_TOKEN)
                    if idx == 3:
                        # Worker subagent edits mod.py after Cycle 1!
                        if self.t == 1:
                            return _reply(None, [{"id": "we1", "name": "edit", "arguments": {"path": str(w_file), "old_text": "x = 2", "new_text": "x = 3"}}])
                        return _reply("Worker fixed mod.py")
                    c2_prompts.append(history[1]["text"])
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "e1", "name": "edit", "arguments": {"path": str(w_file), "old_text": "x = 1", "new_text": "x = 2"}},
                        {"id": "b1", "name": "bash", "arguments": {"command": "echo ok"}},
                    ],
                )
            if self.n == 2:
                return _reply("Draft 1")
            if self.n == 3:
                return _reply(None, [{"id": "sw", "name": "subagent", "arguments": {"prompt": "fix mod.py", "mode": "worker", "scope": str(work_dir)}}])
            return _reply("Worker fix done.")

    llm_w = WorkerFixLLM()
    assert await MeshAgent(llm=llm_w, emit=lambda _: None, session_dir=tmp_path / "s4").run("fix mod.py", asyncio.Event()) is True
    assert len(c2_prompts) == 1
    assert "-x = 2" in c2_prompts[0] and "+x = 3" in c2_prompts[0]


async def test_cycle2_disables_cleanly_on_max_cycles_0_and_cli_validation(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.setenv("MESH_BLIND_MAX_CYCLES", "0")
    a = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s0")
    assert a._blind_slots() == 0 and a._parent_subagent_budget() == 8

    monkeypatch.delenv("MESH_BLIND_MAX_CYCLES", raising=False)
    for bad in (-1, "2", True):
        bad_cfg = tmp_path / f"bad_{bad}.json"
        bad_cfg.write_text(
            json.dumps({"provider": "openrouter", "model": "m", "baseUrl": "http://x", "apiKey": "k", "blindMaxCycles": bad}),
            encoding="utf-8",
        )
        with pytest.raises(SystemExit) as exc:
            await cli.amain(["--config", str(bad_cfg)])
        assert exc.value.code == 2


def test_oracle_loop_prompts_hygiene(tmp_path):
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
    blind_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "b",
        depth=1,
        subagent_id="bv1",
        subagent_mode="blind",
    ).system_prompt()
    combined = "\n".join(
        (
            BLIND_DIFF_SHARD_PROMPT,
            BLIND_CYCLE2_DIFF_PROMPT,
            BLIND_CLAIM_SHARD_PROMPT,
            BLIND_COVERAGE_SHARD_PROMPT,
            BLIND_WRAPUP_PROMPT,
            parent_p,
            worker_p,
            blind_p,
        )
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
        assert term not in combined, f"Forbidden term {term!r} found in Wave 2B prompts"
