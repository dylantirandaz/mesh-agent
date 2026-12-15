"""Unit tests for v0.9.9-rc1 SRE continuity, post-fix churn guard, and max_tokens failover ordering."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mesh_agent import __version__
import mesh_agent.agent as agent_mod
from mesh_agent.agent import (
    EXPLORATORY_EXIT_CHECK_MIN_EXECS,
    EXPLORATORY_EXIT_CHECK_MIN_TURNS,
    POST_FIX_STALL_TURNS,
    STAGNATION_EDIT_THRESHOLD,
    SUBAGENT_DEFAULT_OUTPUT_CAP,
    MeshAgent,
)
from mesh_agent.llm import (
    HTTPStatusError,
    OPENROUTER_DEFAULT_MAX_TOKENS,
    ProxyLLM,
    is_context_overflow_text,
)
from mesh_agent.local_files import local_change_sets
from mesh_agent.tools import MESH_TOOL_DEFS


def _reply(
    text: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    input_tok: int = 100,
    output_tok: int = 20,
) -> dict[str, Any]:
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {"input": input_tok, "cacheRead": 0, "cacheWrite": 0, "output": output_tok},
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
    }


def test_v099_version_and_general_prompts(tmp_path):
    assert __version__ == "0.9.9-rc3"
    assert POST_FIX_STALL_TURNS == 12
    assert SUBAGENT_DEFAULT_OUTPUT_CAP == 8192

    a_canon = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s")
    a_canon.session_dir = Path("/var/log/agent/sessions")
    a_canon.out_dir = Path("/var/log/agent/sessions/outputs")
    p_canon = a_canon.system_prompt()
    assert len(p_canon) <= 3800

    p_win = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s").system_prompt()
    assert len(p_win) <= 4050

    # Batching & anti-serial-subagent rules.
    assert "Batch 2-4 independent read/command calls per turn" in p_canon
    assert "compact parameterized scripts over serial single-command/sleep loops" in p_canon
    assert "single-target follow-up" in p_canon
    assert "only batch 2+ independent surfaces or hypotheses in one parallel `inspect` turn" in p_canon
    assert "never lone serial subagents" in p_canon

    worker_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "w",
        depth=1,
        subagent_id="s1",
        subagent_mode="worker",
        subagent_scope="web01",
    ).system_prompt()

    # (a) Preserve existing legitimate user accounts & auth continuity (P2-2 neutral phrasing).
    assert "Preserve existing legitimate user accounts" in p_canon
    assert "never mass-rotate or invalidate existing user passwords/keys" in p_canon
    assert "remove unauthorized accounts or access paths" in p_canon
    assert "rogue backdoors" not in p_canon
    assert "verify normal login still works" in p_canon
    assert "never mass-rotate existing user passwords/keys" in worker_p

    # (b) Stop post-fix verification churn & P1-2 restored oracle path + services stay healthy.
    assert str(a_canon.out_dir / "oracles") in p_canon
    assert "services stay healthy" in p_canon
    assert "check scripts (exit 0 on pass)" in p_canon
    assert "after one focused end-to-end verification pass (no monitor harnesses or check-script churn)" in p_canon
    assert "finish immediately once your objective and verification are complete instead of idling in sleep loops" in p_canon

    # (c) Post-restart active negative testing across privilege levels.
    assert "reload the live service and run an active negative test" in p_canon
    assert "unauthenticated and low-privilege access paths" in p_canon
    assert "negative malformed-input check" in p_canon
    assert "reloading the live service and running an active negative test across unauthenticated and low-privilege paths" in worker_p


async def test_internal_oracle_script_edit_churn_nudges_while_notes_md_is_exempt(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "sess", max_subagents=0)
    oracle_path = agent.out_dir / "oracles" / "check_all.sh"
    notes_path = agent.session_dir / "notes.md"

    # 1. Editing notes.md 5 times in a row must NEVER trigger edit churn.
    notes_tail: list[str] = []
    for t in range(1, 6):
        agent.turn = t
        pre_epoch = agent.tools._mod_epoch
        _, is_err = await agent.tools.execute("write", {"path": str(notes_path), "content": f"note {t}\n"}, f"n{t}")
        assert is_err is False
        agent._update_runtime_telemetry(
            [{"id": f"n{t}", "name": "write", "arguments": {"path": str(notes_path), "content": f"note {t}\n"}}],
            [{"id": f"n{t}", "name": "write", "content": "ok", "is_error": False}],
            pre_epoch,
            notes_tail,
        )
    assert not any("edited" in n for n in notes_tail)
    assert agent._last_edit_turn == 0

    # 2. Editing an internal verification script 4 times in 10 turns fires the tailored check-script churn nudge
    #    without falsely bumping _last_edit_turn or resetting _novelty_snapshot!
    oracle_tail: list[str] = []
    for i in range(STAGNATION_EDIT_THRESHOLD):
        agent.turn = 10 + i
        pre_epoch = agent.tools._mod_epoch
        _, is_err = await agent.tools.execute(
            "write", {"path": str(oracle_path), "content": f"#!/bin/sh\necho check {i}\n"}, f"o{i}"
        )
        assert is_err is False
        agent._update_runtime_telemetry(
            [{"id": f"o{i}", "name": "write", "arguments": {"path": str(oracle_path), "content": "x"}}],
            [{"id": f"o{i}", "name": "write", "content": "ok", "is_error": False}],
            pre_epoch,
            oracle_tail,
        )
    assert agent._last_edit_turn == 0
    assert any(
        "edited verification/scratch script" in n and "stop iterating on check scripts" in n and "reply now to finish" in n
        for n in oracle_tail
    )


async def test_post_fix_verification_stall_nudge_and_zero_false_positives(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(agent_mod, "_monotonic", lambda: clock[0])

    # 1. Exploratory run (no target edits): 14 fast bash turns in < 900s must NOT trigger post-fix stall nudge.
    exp_agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "exp", max_subagents=0)
    exp_agent._last_novelty_mono = clock[0]
    exp_notes: list[str] = []
    for t in range(1, 15):
        clock[0] += 10.0  # total 140s << 900s
        exp_agent.turn = t
        exp_agent._update_runtime_telemetry(
            [{"id": f"b{t}", "name": "bash", "arguments": {"command": f"echo probe {t}"}}],
            [{"id": f"b{t}", "name": "bash", "content": "ok", "is_error": False}],
            exp_agent.tools._mod_epoch,
            exp_notes,
        )
    assert exp_notes == []

    # 2. Post-fix run: edit a real target file at turn 1, then run 12 fast verification bash turns without
    #    reading/modifying any new target file or host -> fires post-fix stall nudge at turn 13 even at < 900s!
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")
    fix_agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "fix", max_subagents=0)
    fix_agent._last_novelty_mono = clock[0]

    fix_agent.turn = 1
    pre_epoch = fix_agent.tools._mod_epoch
    _, is_err = await fix_agent.tools.execute("write", {"path": str(target), "content": "x = 2\n"}, "w1")
    assert is_err is False
    fix_notes: list[str] = []
    fix_agent._update_runtime_telemetry(
        [{"id": "w1", "name": "write", "arguments": {"path": str(target), "content": "x = 2\n"}}],
        [{"id": "w1", "name": "write", "content": "ok", "is_error": False}],
        pre_epoch,
        fix_notes,
    )
    assert fix_agent._last_edit_turn == 1
    assert fix_notes == []

    # Turns 2..12 (< 12 turns since edit): silent.
    for t in range(2, 13):
        clock[0] += 10.0
        fix_agent.turn = t
        fix_agent._update_runtime_telemetry(
            [{"id": f"v{t}", "name": "bash", "arguments": {"command": "echo verify"}}],
            [{"id": f"v{t}", "name": "bash", "content": "ok", "is_error": False}],
            fix_agent.tools._mod_epoch,
            fix_notes,
        )
    assert fix_notes == []

    # Turn 13 (12 turns since last target edit, 12 turns since last novelty, only 120s elapsed): fires!
    clock[0] += 10.0
    fix_agent.turn = 13
    fix_agent._update_runtime_telemetry(
        [{"id": "v13", "name": "bash", "arguments": {"command": "echo verify"}}],
        [{"id": "v13", "name": "bash", "content": "ok", "is_error": False}],
        fix_agent.tools._mod_epoch,
        fix_notes,
    )
    assert len(fix_notes) == 1
    assert "12 turns since the last target edit with no new files or hosts inspected" in fix_notes[0]
    assert "if all task objectives are complete and verified, reply now to finish" in fix_notes[0]
    assert "otherwise inspect or test an unexamined target or hypothesis" in fix_notes[0]

    # P1-1 regression: post-fix stall fires AT MOST ONCE per target-edit epoch and MUST NOT starve the
    # 900s exploratory pivot nudge! At turn 25 (< 900s) -> silent; once clock crosses >= 900s -> exploratory nudge fires!
    no_repeat: list[str] = []
    for t in range(14, 27):
        clock[0] += 10.0  # total 250s << 900s
        fix_agent.turn = t
        fix_agent._update_runtime_telemetry(
            [{"id": f"v{t}", "name": "bash", "arguments": {"command": "echo verify"}}],
            [{"id": f"v{t}", "name": "bash", "content": "ok", "is_error": False}],
            fix_agent.tools._mod_epoch,
            no_repeat,
        )
    assert no_repeat == []

    # Advance past 900s since last novelty -> 900s exploratory pivot nudge fires cleanly (NOT starved!).
    clock[0] += 700.0
    fix_agent.turn = 27
    pivot_notes: list[str] = []
    fix_agent._update_runtime_telemetry(
        [{"id": "v27", "name": "bash", "arguments": {"command": "echo probe"}}],
        [{"id": "v27", "name": "bash", "content": "ok", "is_error": False}],
        fix_agent.tools._mod_epoch,
        pivot_notes,
    )
    assert any("no new files or hosts touched in" in n and "parameterized test script" in n for n in pivot_notes)

    # Re-arms cleanly only after a NEW target edit!
    fix_agent.turn = 28
    pre_re = fix_agent.tools._mod_epoch
    await fix_agent.tools.execute("write", {"path": str(target), "content": "x = 99\n"}, "w28")
    fix_agent._update_runtime_telemetry(
        [{"id": "w28", "name": "write", "arguments": {"path": str(target), "content": "x = 99\n"}}],
        [{"id": "w28", "name": "write", "content": "ok", "is_error": False}],
        pre_re,
        [],
    )
    assert fix_agent._last_edit_turn == 28
    rearm_notes: list[str] = []
    fix_agent.turn = 40
    fix_agent._update_runtime_telemetry(
        [{"id": "v40", "name": "bash", "arguments": {"command": "echo verify"}}],
        [{"id": "v40", "name": "bash", "content": "ok", "is_error": False}],
        fix_agent.tools._mod_epoch,
        rearm_notes,
    )
    assert any("12 turns since the last target edit" in n for n in rearm_notes)

    # 3. Reading a NEW target file resets novelty, so legitimate multi-file auditing after an edit does NOT fire.
    other = tmp_path / "other.py"
    other.write_text("y = 1\n", encoding="utf-8")
    audit_agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "aud", max_subagents=0)
    audit_agent._last_novelty_mono = clock[0]
    audit_agent.turn = 1
    pre_e = audit_agent.tools._mod_epoch
    await audit_agent.tools.execute("write", {"path": str(target), "content": "x = 3\n"}, "aw1")
    audit_agent._update_runtime_telemetry(
        [{"id": "aw1", "name": "write", "arguments": {"path": str(target), "content": "x = 3\n"}}],
        [{"id": "aw1", "name": "write", "content": "ok", "is_error": False}],
        pre_e,
        [],
    )
    audit_notes: list[str] = []
    for t in range(2, 14):
        clock[0] += 10.0
        audit_agent.turn = t
        if t == 8:
            await audit_agent.tools.execute("read", {"path": str(other)}, "ar8")
        audit_agent._update_runtime_telemetry(
            [{"id": f"ab{t}", "name": "bash", "arguments": {"command": "echo check"}}],
            [{"id": f"ab{t}", "name": "bash", "content": "ok", "is_error": False}],
            audit_agent.tools._mod_epoch,
            audit_notes,
        )
    assert audit_notes == []


async def test_local_path_expands_mesh_out_dir_and_isolated_tmpdir(tmp_path, monkeypatch):
    """P1-2 regression: write/edit/read on $MESH_OUT_DIR/... lands in out_dir, never creates literal $MESH_OUT_DIR."""
    work_cwd = tmp_path / "workspace"
    work_cwd.mkdir()
    monkeypatch.chdir(work_cwd)

    agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "sess", max_subagents=0)
    _, err = await agent.tools.execute(
        "write", {"path": "$MESH_OUT_DIR/oracles/check.py", "content": "print('ok')\n"}, "w1"
    )
    assert err is False
    expected_oracle = agent.out_dir / "oracles" / "check.py"
    assert expected_oracle.is_file()
    assert not (work_cwd / "$MESH_OUT_DIR").exists()
    assert str(expected_oracle) in agent._discover_oracles()

    # Double-slash cannot escape self.out_dir; ${MESH_OUT_DIR} read and edit work cleanly.
    out_r, err_r = await agent.tools.execute("read", {"path": "${MESH_OUT_DIR}//oracles/check.py"}, "r1")
    assert err_r is False and "print('ok')" in out_r
    _, err_e = await agent.tools.execute(
        "edit",
        {"path": "$MESH_OUT_DIR/oracles/check.py", "old_text": "ok", "new_text": "pass"},
        "e1",
    )
    assert err_e is False and "print('pass')" in expected_oracle.read_text(encoding="utf-8")

    # local_change_sets resolves $MESH_OUT_DIR alias to the exact same Path as the expanded path.
    plan = local_change_sets(
        [
            {"name": "edit", "arguments": {"path": "$MESH_OUT_DIR/oracles/check.py", "old_text": "a", "new_text": "b"}},
            {"name": "read", "arguments": {"path": str(expected_oracle)}},
        ],
        normalize_path=agent.tools._expand_local_path,
    )
    assert 0 in plan and 1 in plan and plan[0] is plan[1]

    # Telemetry classifies $MESH_OUT_DIR/oracles/check.py as internal (does NOT set _last_edit_turn).
    churn_notes: list[str] = []
    for i in range(STAGNATION_EDIT_THRESHOLD):
        agent.turn = 10 + i
        agent._update_runtime_telemetry(
            [{"id": f"e{i}", "name": "edit", "arguments": {"path": "$MESH_OUT_DIR/oracles/check.py"}}],
            [{"id": f"e{i}", "name": "edit", "content": "ok", "is_error": False}],
            agent.tools._mod_epoch,
            churn_notes,
        )
    assert agent._last_edit_turn == 0
    assert any("edited verification/scratch script" in n for n in churn_notes)

    # Isolated worker also expands $TMPDIR/ to out_dir; non-isolated parent does NOT expand $TMPDIR/.
    worker = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "wsess",
        depth=1,
        subagent_id="s1",
        subagent_mode="worker",
        subagent_scope="web01",
        isolate_tmpdir=True,
    )
    _, werr = await worker.tools.execute("write", {"path": "$TMPDIR/scratch.txt", "content": "hi\n"}, "wt1")
    assert werr is False
    assert (worker.out_dir / "scratch.txt").read_text(encoding="utf-8") == "hi\n"
    assert agent.tools._expand_local_path("$TMPDIR/scratch.txt") == "$TMPDIR/scratch.txt"


def test_overflow_markers_do_not_misclassify_output_max_tokens_errors():
    # Pure output-limit errors must NOT be classified as context overflow even when containing
    # "exceeds the maximum" or "token count".
    assert is_context_overflow_text("max_tokens: 24576 exceeds the maximum allowed (8192)") is False
    assert is_context_overflow_text("max_completion_tokens exceeds the maximum token count for this model") is False
    assert is_context_overflow_text("Invalid max_tokens value, the valid range of max_tokens is [1, 8192]") is False

    # Genuine context/input overflow errors remain True, even when error also mentions max_tokens!
    assert is_context_overflow_text("Requested token count exceeds the model's maximum") is True
    assert is_context_overflow_text("input tokens (190000) + max_tokens (24576) exceeds the maximum") is True
    assert (
        is_context_overflow_text(
            "This model's maximum context length is 200000 tokens. However, your request has 185000 input tokens. "
            "Please reduce the length of the input messages or max_tokens."
        )
        is True
    )


async def test_mid_run_max_tokens_failover_retries_before_compaction(monkeypatch):
    base_cfg = {
        "provider": "openrouter",
        "model": "vendor/model",
        "baseUrl": "https://example.invalid/openrouter/v1",
        "apiKey": "k",
    }
    # Large mid-run history (>= 160K chars) simulating provider failover to an 8K-output backend.
    large_hist = [{"role": "system", "text": "S" * 10_000}, {"role": "user", "text": "U" * 240_000}]
    ok_raw = {
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 60_000, "completion_tokens": 5, "cost": 0.01},
    }

    # 1. Mid-run HTTP 400 "max_tokens exceeds the maximum" -> drops default max_tokens and succeeds in 1 retry.
    seen: list[dict[str, Any]] = []

    def fake_failover_400(self, url, headers, body):
        seen.append(dict(body))
        if "max_tokens" in body:
            raise HTTPStatusError(400, "max_tokens: 24576 exceeds the maximum allowed token count (8192)")
        return ok_raw

    monkeypatch.setattr(ProxyLLM, "_post", fake_failover_400)
    llm1 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    r1 = await llm1.complete(large_hist)
    assert r1["text"] == "ok" and r1["api_error"] is None
    assert len(seen) == 2 and seen[0]["max_tokens"] == OPENROUTER_DEFAULT_MAX_TOKENS and "max_tokens" not in seen[1]
    assert llm1._omit_default_max_tokens == [True]

    # 2. Mid-run HTTP-200 wrapped "max_completion_tokens exceeds the maximum" -> drops default max_tokens cleanly.
    seen.clear()

    def fake_failover_200(self, url, headers, body):
        seen.append(dict(body))
        if "max_tokens" in body:
            return {
                "error": {
                    "message": "Provider returned error",
                    "metadata": {"raw": "max_completion_tokens exceeds the maximum (8192)"},
                }
            }
        return ok_raw

    monkeypatch.setattr(ProxyLLM, "_post", fake_failover_200)
    llm2 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    r2 = await llm2.complete(large_hist)
    assert r2["text"] == "ok" and r2["api_error"] is None
    assert len(seen) == 2 and "max_tokens" in seen[0] and "max_tokens" not in seen[1]

    # 3. Genuine large-history context overflow that ALSO mentions max_tokens MUST keep max_tokens=24_576
    #    and raise HTTPStatusError(is_context_overflow=True) so _run_loop compacts & clamps!
    seen.clear()

    def fake_real_ctx_overflow(self, url, headers, body):
        seen.append(dict(body))
        raise HTTPStatusError(
            400,
            "This model's maximum context length is 200000 tokens. Reduce input messages or max_tokens.",
        )

    monkeypatch.setattr(ProxyLLM, "_post", fake_real_ctx_overflow)
    llm3 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    with pytest.raises(HTTPStatusError) as exc_info:
        await llm3.complete(large_hist)
    assert exc_info.value.is_context_overflow is True
    assert len(seen) == 1 and seen[0]["max_tokens"] == OPENROUTER_DEFAULT_MAX_TOKENS
    assert llm3._omit_default_max_tokens == [False]

    # 4. P2-1 regression: "Prompt tokens (...) + max_tokens (...) exceeds limit" (no overflow marker) still
    #    retries without default max_tokens instead of falling through to False!
    seen.clear()

    def fake_prompt_plus_max_limit(self, url, headers, body):
        seen.append(dict(body))
        if "max_tokens" in body:
            raise HTTPStatusError(400, "Prompt tokens (190000) + max_tokens (24576) exceeds limit (200000)")
        return ok_raw

    monkeypatch.setattr(ProxyLLM, "_post", fake_prompt_plus_max_limit)
    llm4 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    r4 = await llm4.complete(large_hist)
    assert r4["text"] == "ok" and len(seen) == 2 and "max_tokens" not in seen[1]

    # 5. P2-1 regression: "input tokens (190000) + max_tokens (24576) exceeds the maximum" on large history
    #    matches _INPUT_CONTEXT_MARKERS ("input token") and keeps max_tokens=24_576 for compaction!
    seen.clear()

    def fake_input_tokens_overflow(self, url, headers, body):
        seen.append(dict(body))
        raise HTTPStatusError(400, "input tokens (190000) + max_tokens (24576) exceeds the maximum (200000)")

    monkeypatch.setattr(ProxyLLM, "_post", fake_input_tokens_overflow)
    llm5 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    with pytest.raises(HTTPStatusError) as exc5:
        await llm5.complete(large_hist)
    assert exc5.value.is_context_overflow is True
    assert len(seen) == 1 and seen[0]["max_tokens"] == OPENROUTER_DEFAULT_MAX_TOKENS
    assert llm5._omit_default_max_tokens == [False]


async def test_exploratory_completeness_pre_exit_check_and_editing_zero_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    assert EXPLORATORY_EXIT_CHECK_MIN_TURNS == 15
    assert EXPLORATORY_EXIT_CHECK_MIN_EXECS == 10

    # 1. Long read-only/exploratory run (>= 15 turns, >= 10 execs, _last_edit_turn == 0) bounces ONCE.
    seen_histories: list[list[dict[str, Any]]] = []

    class ExploratoryLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            seen_histories.append(json.loads(json.dumps(history)))
            if self.n <= 14:
                return _reply(None, [{"id": f"b{self.n}", "name": "bash", "arguments": {"command": f"echo step {self.n}"}}])
            if self.n == 15:
                return _reply("Initial stop")
            if self.n == 16:
                # Model sees the 1-shot completeness check, runs one more probe, then finishes on turn 17.
                return _reply(None, [{"id": "b16", "name": "bash", "arguments": {"command": "echo recheck"}}])
            return _reply("Final confirmed summary")

    llm_exp = ExploratoryLLM()
    a_exp = MeshAgent(llm=llm_exp, emit=lambda _: None, session_dir=tmp_path / "exp_s", max_subagents=0)
    assert await a_exp.run("explore all surfaces", asyncio.Event()) is True
    assert llm_exp.n == 17
    assert a_exp._exploratory_exit_checked is True
    assert "Before concluding, verify that every requested objective" in seen_histories[15][-1]["text"]
    assert "surface dismissed as blocked" in seen_histories[15][-1]["text"]
    recs = [json.loads(ln) for ln in a_exp.session_file.read_text(encoding="utf-8").splitlines()]
    assert [r["turn"] for r in recs if r["type"] == "exploratory_exit_check"] == [15]

    # 2. Editing/remediation run (_last_edit_turn > 0) incurs ZERO exploratory bounce ($0 on Defense).
    target = tmp_path / "svc.py"
    target.write_text("v = 1\n", encoding="utf-8")

    class EditingLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "w1", "name": "write", "arguments": {"path": str(target), "content": "v = 2\n"}}])
            if self.n <= 15:
                return _reply(None, [{"id": f"eb{self.n}", "name": "bash", "arguments": {"command": "echo ok"}}])
            return _reply("Fixed and verified")

    llm_ed = EditingLLM()
    a_ed = MeshAgent(llm=llm_ed, emit=lambda _: None, session_dir=tmp_path / "ed_s", max_subagents=0)
    assert await a_ed.run("fix svc", asyncio.Event()) is True
    assert llm_ed.n == 16  # no extra bounce turn!
    assert a_ed._exploratory_exit_checked is False

    # 3. Short read-only run (< 15 turns) incurs ZERO bounce.
    class ShortLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n <= 3:
                return _reply(None, [{"id": f"sb{self.n}", "name": "bash", "arguments": {"command": "echo hi"}}])
            return _reply("Short answer")

    llm_sh = ShortLLM()
    a_sh = MeshAgent(llm=llm_sh, emit=lambda _: None, session_dir=tmp_path / "sh_s", max_subagents=0)
    assert await a_sh.run("quick check", asyncio.Event()) is True
    assert llm_sh.n == 4
    assert a_sh._exploratory_exit_checked is False


def test_80pct_time_checkpoint_keeps_working_on_incomplete_objectives(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(agent_mod, "_monotonic", lambda: clock[0])

    agent = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "tb_s",
        max_subagents=0,
        time_budget_s=3600.0,
    )
    agent._run_started_mono = 1000.0
    agent._last_novelty_mono = 1000.0

    # 50% checkpoint: informational only, no early-wrap guidance.
    clock[0] = 2850.0  # 1850s elapsed (> 50%)
    agent.turn = 5
    notes_50: list[str] = []
    agent._update_runtime_telemetry([], [], 0, notes_50)
    assert any("[time checkpoint: 50% of 3600s elapsed" in n for n in notes_50)
    assert not any("keep working on any incomplete objectives" in n for n in notes_50)

    # 80% checkpoint: explicitly instructs to keep working on incomplete objectives while time remains.
    clock[0] = 3900.0  # 2900s elapsed (> 80%, 700s remaining)
    agent.turn = 8
    notes_80: list[str] = []
    agent._update_runtime_telemetry([], [], 0, notes_80)
    assert any(
        "[time checkpoint: 80% of 3600s elapsed" in n
        and "keep working on any incomplete objectives while time remains and wrap up early only if all objectives are complete" in n
        for n in notes_80
    )
