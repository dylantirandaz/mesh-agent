"""Unit tests for v0.9.8-rc1 adaptive compaction parity."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest

from mesh_agent import __version__
import mesh_agent.__main__ as main_mod
from mesh_agent.agent import MeshAgent, _estimate_history_tokens, default_compact_threshold
from mesh_agent.llm import (
    HTTPStatusError,
    OPENROUTER_DEFAULT_MAX_TOKENS,
    ProxyLLM,
    is_context_overflow_text,
    parse_tool_args,
)
from mesh_agent.tools import MESH_TOOL_DEFS


def _reply(
    text: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    input_tok: int = 100,
    cache_read: int = 0,
    cache_write: int = 0,
    output_tok: int = 20,
    api_error: str | None = None,
) -> dict[str, Any]:
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {
            "input": input_tok,
            "cacheRead": cache_read,
            "cacheWrite": cache_write,
            "output": output_tok,
        },
        "stop_reason": "error" if api_error else ("tool_use" if tool_calls else "end_turn"),
        "truncated": False,
        **({"api_error": api_error} if api_error else {}),
    }


def test_v098_version_and_defaults(tmp_path):
    assert __version__ == "0.9.9-rc1"
    assert default_compact_threshold("tinker", "any/model") == 50_000
    assert default_compact_threshold("TINKER", "") == 50_000
    for provider in ("openrouter", "openai", "anthropic", "google", ""):
        assert default_compact_threshold(provider, "some/model") == 300_000

    class DummyLLM:
        async def complete(self, history):
            return _reply("ok")

    agent = MeshAgent(llm=DummyLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert agent.compact_threshold_tok == 300_000


@pytest.mark.parametrize(
    "cfg_extra,env_val,expected",
    [
        ({}, None, 300_000),
        ({"provider": "tinker"}, None, 50_000),
        ({}, "220000", 220_000),
        ({}, " 10000 ", 10_000),
        ({"provider": "tinker"}, "120000", 120_000),
        ({"compactThresholdTok": 250_000}, "120000", 250_000),
        ({"compactThresholdTok": 10_000}, "120000", 10_000),
        ({}, "", 300_000),
        ({}, "   ", 300_000),
        ({}, "abc", 300_000),
        ({}, "0", 300_000),
        ({}, "-50000", 300_000),
        ({}, "9999", 300_000),
        ({}, "150000.5", 300_000),
    ],
)
async def test_cli_compact_threshold_precedence_and_env(tmp_path, monkeypatch, cfg_extra, env_val, expected):
    cfg = {
        "provider": "openrouter",
        "model": "test/model",
        "baseUrl": "https://example.invalid/v1",
        "apiKey": "k",
        **cfg_extra,
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    if env_val is None:
        monkeypatch.delenv("MESH_COMPACT_THRESHOLD_TOK", raising=False)
    else:
        monkeypatch.setenv("MESH_COMPACT_THRESHOLD_TOK", env_val)

    captured: dict[str, Any] = {}

    class StubAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def run(self, prompt, stop_event, max_turns=None):
            return True

    monkeypatch.setattr(main_mod, "MeshAgent", StubAgent)
    monkeypatch.setattr(main_mod, "write_ndjson", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_mod.sys, "stdin", io.StringIO("hello"))

    rc = await main_mod.amain(["--config", str(cfg_path), "--session-dir", str(tmp_path / "sess")])
    assert rc == 0
    assert captured["compact_threshold_tok"] == expected


@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 9999, "200000", 200000.5])
async def test_cli_rejects_invalid_compact_threshold_cfg(tmp_path, monkeypatch, bad_val):
    cfg = {
        "provider": "openrouter",
        "model": "test/model",
        "baseUrl": "https://example.invalid/v1",
        "apiKey": "k",
        "compactThresholdTok": bad_val,
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(main_mod.sys, "stdin", io.StringIO("hello"))

    with pytest.raises(SystemExit) as exc_info:
        await main_mod.amain(["--config", str(cfg_path)])
    assert exc_info.value.code == 2


def test_estimate_history_tokens_ignores_provider_replay_blobs():
    base_history = [
        {"role": "system", "text": "S" * 4000},
        {"role": "user", "text": "U" * 4000},
        {
            "role": "assistant",
            "text": "A" * 4000,
            "reasoning": "R" * 4000,
            "reasoning_details": [
                {"type": "reasoning.text", "text": "D" * 4000},
                {"type": "reasoning.summary", "summary": "M" * 4000},
                {"type": "reasoning.encrypted", "data": "X" * 400_000},
            ],
            "tool_calls": [{"id": "c1", "name": "read", "arguments": {"path": "x" * 4000}}],
            "openai_items": [{"type": "reasoning", "encrypted_content": "E" * 400_000}],
            "anthropic_blocks": [{"type": "thinking", "thinking": "T" * 400_000}],
            "google_parts": [{"text": "G" * 400_000}],
        },
        {
            "role": "tool_results",
            "results": [{"id": "c1", "name": "read", "content": "C" * 4000, "is_error": False}],
        },
    ]
    est = _estimate_history_tokens(base_history)
    # Canonical text + reasoning_details text/summary is ~32,000 chars (~8,000 tok),
    # excluding encrypted reasoning data and the 1.2M provider replay blobs.
    assert 7_500 <= est <= 8_500
    assert _estimate_history_tokens([]) == 1
    assert _estimate_history_tokens([], allow_zero=True) == 0


async def test_reactive_overflow_clamps_threshold_and_triggers_proactive_compaction(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    f = tmp_path / "sample.txt"
    f.write_text("line\n" * 600, encoding="utf-8")
    summary_calls = 0
    step = 0

    class Adaptive200KLLM:
        async def complete_summary(self, history, **_kwargs):
            nonlocal summary_calls
            summary_calls += 1
            return _reply("## Objective, scope, and constraints\ncompacted state", input_tok=10_000)

        async def complete(self, history, *, tool_choice=None, effort=None):
            nonlocal step
            step += 1
            if step <= 4:
                return _reply(
                    None,
                    [{"id": f"c{step}", "name": "read", "arguments": {"path": str(f)}}],
                    input_tok=195_000 if step == 4 else 50_000 * step,
                )
            if step == 5:
                # Reactive 400 overflow on a 200K model when last_ctx_tok == 195_000 -> clamps to 156_000.
                raise HTTPStatusError(400, "maximum context length exceeded")
            if step <= 9:
                # Grow past clamped 156_000 (at step 9 -> 160_000) so step 10 proactively compacts.
                return _reply(
                    None,
                    [{"id": f"c{step}", "name": "read", "arguments": {"path": str(f)}}],
                    input_tok=160_000 if step == 9 else 40_000,
                )
            # Step 10 must arrive already proactively compacted (no second overflow!).
            assert any(m.get("compaction") for m in history)
            return _reply("all done", input_tok=30_000)

    agent = MeshAgent(llm=Adaptive200KLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert agent.compact_threshold_tok == 300_000
    assert await agent.run("inspect sample", asyncio.Event()) is True
    # Turn 4 had last_ctx_tok=195_000 + output=20 + tiny deduped read delta -> ~156K.
    assert 156_000 <= agent.compact_threshold_tok <= 156_500
    assert summary_calls == 2

    records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    compactions = [r for r in records if r["type"] == "compaction"]
    assert len(compactions) == 2
    assert compactions[0]["forced"] is True
    assert compactions[0]["compact_threshold_tok"] == agent.compact_threshold_tok
    assert compactions[1]["forced"] is False
    assert compactions[1]["compact_threshold_tok"] == agent.compact_threshold_tok


async def test_reactive_overflow_clamps_from_estimated_tokens_when_last_ctx_tok_zero(tmp_path):
    class SummaryLLM:
        async def complete(self, history, *, tool_choice=None, effort=None):
            return _reply("## Objective, scope, and constraints\nsummary")

    agent = MeshAgent(llm=SummaryLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert agent.last_ctx_tok == 0
    assert agent.compact_threshold_tok == 300_000

    # Build ~520,000 chars (~130,000 estimated tokens) -> 0.80 * 130,000 = ~104,000.
    chunk = "A" * 65_000
    history: list[dict[str, Any]] = [{"role": "system", "text": "sys"}, {"role": "user", "text": "task"}]
    for i in range(8):
        history.append({"role": "assistant", "text": "", "tool_calls": [{"id": f"c{i}", "name": "read", "arguments": {"path": f"/f{i}"}}]})
        history.append({"role": "tool_results", "results": [{"id": f"c{i}", "name": "read", "content": chunk, "is_error": False}]})

    expected = max(50_000, int(0.80 * _estimate_history_tokens(history)))
    assert 100_000 <= expected <= 110_000

    compacted = await agent.manage_context(history, force=True)
    assert compacted is not history
    assert agent.compact_threshold_tok == expected

    # Floor and monotonicity: small history never drops below 50_000, and explicit <50_000 is never raised.
    small_agent = MeshAgent(llm=SummaryLLM(), emit=lambda _: None, session_dir=tmp_path / "s2", compact_threshold_tok=30_000)
    await small_agent.manage_context(history, force=True)
    assert small_agent.compact_threshold_tok == 30_000

    floor_agent = MeshAgent(llm=SummaryLLM(), emit=lambda _: None, session_dir=tmp_path / "s3")
    floor_agent.last_ctx_tok = 40_000
    await floor_agent.manage_context(history, force=True)
    assert floor_agent.compact_threshold_tok == 50_000


async def test_http200_wrapped_overflow_clamps_threshold(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    big = tmp_path / "big.txt"
    big.write_text("B" * 4000, encoding="utf-8")
    calls = 0

    class WrappedOverflowLLM:
        async def complete(self, history, *, tool_choice=None, effort=None):
            nonlocal calls
            if tool_choice == "none":
                return _reply("## Objective, scope, and constraints\nsum")
            calls += 1
            if calls == 1:
                return _reply(None, [{"id": "c1", "name": "read", "arguments": {"path": str(big)}}], input_tok=125_000)
            if calls == 2:
                return _reply(None, api_error="maximum context length is 131072 tokens", input_tok=0, output_tok=0)
            return _reply("recovered", input_tok=20_000)

    agent = MeshAgent(llm=WrappedOverflowLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert await agent.run("read big", asyncio.Event()) is True
    # Turn 1 had last_ctx_tok=125_000 + output=20 + ~1K read output delta -> ~100.8K.
    assert 100_000 <= agent.compact_threshold_tok <= 102_000


async def test_http200_wrapped_overflow_uses_reported_usage_when_present(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    big = tmp_path / "big2.txt"
    big.write_text("C" * 4000, encoding="utf-8")
    calls = 0

    class ReportedUsageOverflowLLM:
        async def complete_summary(self, history, **_kwargs):
            return _reply("## Objective, scope, and constraints\nsum")

        async def complete(self, history, *, tool_choice=None, effort=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _reply(None, [{"id": "c1", "name": "read", "arguments": {"path": str(big)}}], input_tok=20_000)
            if calls == 2:
                return _reply(None, api_error="maximum context length exceeded", input_tok=198_000, output_tok=0)
            return _reply("recovered", input_tok=20_000)

    agent = MeshAgent(llm=ReportedUsageOverflowLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert await agent.run("read big2", asyncio.Event()) is True
    assert agent.compact_threshold_tok == int(0.80 * 198_000)


async def test_large_turn_jump_and_spike_convergence_on_overflow(tmp_path, monkeypatch):
    """P1-1 regression: jumping from 25K to ~205K in one turn must NOT over-clamp to 50K."""
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    files = []
    for i in range(40):
        p = tmp_path / f"chunk_{i}.txt"
        p.write_text(("X" * 99 + "\n") * 150, encoding="utf-8")  # ~15KB each -> 40 * ~15KB = ~600KB (~150K tok)
        files.append(p)

    calls = 0

    class JumpLLM:
        async def complete_summary(self, history, **_kwargs):
            return _reply("## Objective, scope, and constraints\nsummary")

        async def complete(self, history, *, tool_choice=None, effort=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                tcs = [{"id": f"r{i}", "name": "read", "arguments": {"path": str(p)}} for i, p in enumerate(files)]
                return _reply(None, tcs, input_tok=25_000, output_tok=30_000)
            if calls == 2:
                raise HTTPStatusError(400, "context length exceeded")
            return _reply("recovered", input_tok=20_000)

    agent = MeshAgent(llm=JumpLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert await agent.run("parallel read burst", asyncio.Event()) is True
    # Observed context is ~25K + 30K + ~150K = ~205K -> 80% is ~164K (NOT 50K!).
    assert 155_000 <= agent.compact_threshold_tok <= 175_000

    # Single-turn spike > 375K still steps down at least 15% via min(0.80 * observed, 0.85 * current).
    spike_agent = MeshAgent(llm=JumpLLM(), emit=lambda _: None, session_dir=tmp_path / "s2")
    spike_agent.last_ctx_tok = 400_000
    history = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "task"},
        {"role": "assistant", "text": "", "tool_calls": [{"id": "c1", "name": "read", "arguments": {"path": "/a"}}]},
        {"role": "tool_results", "results": [{"id": "c1", "name": "read", "content": "Z" * 5000, "is_error": False}]},
    ]
    await spike_agent.manage_context(history, force=True)
    assert spike_agent.compact_threshold_tok == int(0.85 * 300_000)


async def test_subagent_and_parent_sync_clamped_compact_threshold(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    big = tmp_path / "sub.txt"
    big.write_text("Z" * 4000, encoding="utf-8")

    class SubLLM:
        def __init__(self, *, overflow_on_call2: bool = False):
            self.calls = 0
            self.overflow_on_call2 = overflow_on_call2

        async def complete_summary(self, history, **_kwargs):
            return _reply("## Objective, scope, and constraints\nsub summary")

        async def complete(self, history, *, tool_choice=None, effort=None):
            self.calls += 1
            if self.overflow_on_call2:
                if self.calls == 1:
                    return _reply(None, [{"id": "sc1", "name": "read", "arguments": {"path": str(big)}}], input_tok=150_000)
                if self.calls == 2:
                    raise HTTPStatusError(400, "context length exceeded")
            return _reply("sub done", input_tok=10_000)

    observed: dict[str, int] = {}

    class ParentLLM:
        def __init__(self):
            self.calls = 0
            self.sub_index = 0
            self.agent: MeshAgent | None = None

        def fork_subagent(self, tool_defs):
            self.sub_index += 1
            return SubLLM(overflow_on_call2=(self.sub_index == 1))

        async def complete(self, history, *, tool_choice=None, effort=None):
            self.calls += 1
            assert self.agent is not None
            if self.calls == 1:
                return _reply(
                    None,
                    [{"id": "p1", "name": "subagent", "arguments": {"prompt": "inspect one"}}],
                    input_tok=5_000,
                )
            if self.calls == 2:
                observed["after_s1_parent"] = self.agent.compact_threshold_tok
                observed["after_s1_sub"] = self.agent._resumable_subagents["s1"].compact_threshold_tok
                return _reply(
                    None,
                    [{"id": "p2", "name": "subagent", "arguments": {"prompt": "inspect two"}}],
                    input_tok=10_000,
                )
            if self.calls == 3:
                observed["after_s2_sub"] = self.agent._resumable_subagents["s2"].compact_threshold_tok
                # Simulate parent clamping lower after s2 spawned, then resuming s2.
                self.agent.compact_threshold_tok = 90_000
                return _reply(
                    None,
                    [{"id": "p3", "name": "subagent", "arguments": {"resume": "s2", "prompt": "check again"}}],
                    input_tok=12_000,
                )
            observed["after_resume_s2_sub"] = self.agent._resumable_subagents["s2"].compact_threshold_tok
            return _reply("parent done", input_tok=15_000)

    llm = ParentLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "s")
    llm.agent = agent
    assert await agent.run("coordinate", asyncio.Event()) is True
    # s1 overflowed at 150_000 + output=20 + ~1K read output -> clamped to ~120.8K -> propagated to parent & s2!
    assert 120_000 <= observed["after_s1_parent"] <= 122_000
    assert observed["after_s1_sub"] == observed["after_s1_parent"]
    assert observed["after_s2_sub"] == observed["after_s1_parent"]
    # Resuming s2 after parent clamped to 90_000 synced s2 down to 90_000!
    assert observed["after_resume_s2_sub"] == 90_000
    assert agent.compact_threshold_tok == 90_000


async def test_openrouter_default_max_tokens_and_explicit_override(monkeypatch):
    seen_bodies: list[dict[str, Any]] = []

    def fake_post(self, url, headers, body):
        seen_bodies.append(dict(body))
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.001},
        }

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    history = [{"role": "system", "text": "s"}, {"role": "user", "text": "u"}]

    base_cfg = {
        "provider": "openrouter",
        "model": "vendor/model",
        "baseUrl": "https://example.invalid/openrouter/v1",
        "apiKey": "k",
        "effort": "high",
    }
    llm = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    await llm.complete(history)
    await llm.complete_summary(history)
    await llm.complete_summary(history, force_no_tools=True)
    sub = llm.fork_subagent(MESH_TOOL_DEFS[:2])
    await sub.complete(history)

    assert len(seen_bodies) == 4
    assert all(b["max_tokens"] == OPENROUTER_DEFAULT_MAX_TOKENS == 24_576 for b in seen_bodies)
    assert seen_bodies[0]["reasoning"] == {"effort": "high"}
    assert seen_bodies[1]["reasoning"] == {"effort": "high"}
    assert "tool_choice" not in seen_bodies[1]
    assert seen_bodies[2]["reasoning"] == {"effort": "low"}
    assert seen_bodies[2]["tool_choice"] == "none"

    # Explicit cfg["maxTokens"] overrides the OpenRouter default (both smaller and larger).
    for custom in (8192, 65536):
        seen_bodies.clear()
        llm_custom = ProxyLLM({**base_cfg, "maxTokens": custom}, tools=MESH_TOOL_DEFS)
        await llm_custom.complete(history)
        await llm_custom.complete_summary(history)
        assert [b["max_tokens"] for b in seen_bodies] == [custom, custom]


def test_parse_tool_args_oversized_malformed_recovery_hint():
    # Small malformed JSON keeps exact original error message (no oversized hint).
    small_bad = '{"command": "echo ' + ("x" * 100)
    small_res = parse_tool_args(small_bad)
    assert small_res == {"_parse_error": f"invalid JSON tool arguments: {small_bad[:200]}"}
    assert "oversized payload" not in small_res["_parse_error"]

    # Valid large JSON >= 8192 chars parses normally without error.
    large_valid = json.dumps({"path": "/tmp/a.txt", "content": "A" * 10_000})
    assert len(large_valid) >= 8_192
    assert parse_tool_args(large_valid) == {"path": "/tmp/a.txt", "content": "A" * 10_000}

    # Oversized malformed JSON >= 8192 chars includes recovery hint + char count.
    large_bad = '{"command": "echo ' + ("z" * 12_000)
    large_res = parse_tool_args(large_bad)
    err = large_res["_parse_error"]
    assert err.startswith("invalid JSON tool arguments: ")
    assert f"oversized payload ({len(large_bad)} chars)" in err
    assert "heredoc/chunks" in err
    assert len(err) < 500  # bounded so history never stores the giant garbage blob

    # Giant whitespace runaway >= 8192 chars also triggers the oversized recovery hint.
    ws_bad = "\n" * 9_000
    ws_res = parse_tool_args(ws_bad)
    assert "oversized payload (9000 chars)" in ws_res["_parse_error"]


async def test_agent_delivers_oversized_parse_error_hint_to_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    raw_bad = '{"command": "' + ("Q" * 10_000)
    seen_histories: list[list[dict[str, Any]]] = []
    calls = 0

    class RecoveryLLM:
        async def complete(self, history):
            nonlocal calls
            calls += 1
            seen_histories.append(json.loads(json.dumps(history)))
            if calls == 1:
                return _reply(
                    None,
                    [
                        {"id": "tc_bash", "name": "bash", "arguments": parse_tool_args(raw_bad)},
                        {"id": "tc_sub", "name": "subagent", "arguments": parse_tool_args(raw_bad)},
                    ],
                )
            return _reply("recovered cleanly")

    agent = MeshAgent(llm=RecoveryLLM(), emit=lambda _: None, session_dir=tmp_path / "s")
    assert await agent.run("run tool", asyncio.Event()) is True
    assert calls == 2
    results = seen_histories[1][-1]["results"]
    assert len(results) == 2
    for res in results:
        assert res["is_error"] is True
        assert f"oversized payload ({len(raw_bad)} chars)" in res["content"]
        assert "heredoc/chunks" in res["content"]


def test_overflow_markers_and_non_dict_json_tool_args():
    assert is_context_overflow_text("Requested token count exceeds the model's maximum") is True
    assert is_context_overflow_text("Invalid max_tokens value, the valid range of max_tokens is [1, 8192]") is False

    assert parse_tool_args("[1, 2, 3]") == {"_parse_error": "tool arguments must be a JSON object, got list"}
    assert parse_tool_args("123") == {"_parse_error": "tool arguments must be a JSON object, got int"}
    assert parse_tool_args("null") == {"_parse_error": "tool arguments must be a JSON object, got NoneType"}
    assert parse_tool_args('"hello"') == {"_parse_error": "tool arguments must be a JSON object, got str"}


async def test_openrouter_default_max_tokens_fallback_sticky_and_large_ctx_guard(monkeypatch):
    base_cfg = {
        "provider": "openrouter",
        "model": "vendor/model",
        "baseUrl": "https://example.invalid/openrouter/v1",
        "apiKey": "k",
    }
    small_hist = [{"role": "system", "text": "sys"}, {"role": "user", "text": "hello"}]
    ok_raw = {
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5, "cost": 0.001},
    }

    # 1. HTTP 400 max_tokens rejection -> sticky drop, retries once without max_tokens, shared with forked subagents.
    seen: list[dict[str, Any]] = []

    def fake_400_max_tokens(self, url, headers, body):
        seen.append(dict(body))
        if "max_tokens" in body:
            raise HTTPStatusError(400, "Invalid max_tokens value, the valid range of max_tokens is [1, 8192]")
        return ok_raw

    monkeypatch.setattr(ProxyLLM, "_post", fake_400_max_tokens)
    llm1 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    sub1 = llm1.fork_subagent(MESH_TOOL_DEFS[:2])
    r1 = await llm1.complete(small_hist)
    assert r1["text"] == "ok" and r1["api_error"] is None
    assert len(seen) == 2
    assert seen[0]["max_tokens"] == OPENROUTER_DEFAULT_MAX_TOKENS
    assert "max_tokens" not in seen[1]
    # Forked subagent shares the sticky flag and omits max_tokens immediately (no wasted 400).
    await sub1.complete(small_hist)
    assert len(seen) == 3 and "max_tokens" not in seen[2]

    # 2. HTTP-200 wrapped error with metadata.raw mentioning max_tokens -> sticky drop and retry once.
    seen.clear()

    def fake_200_max_tokens(self, url, headers, body):
        seen.append(dict(body))
        if "max_tokens" in body:
            return {
                "error": {
                    "message": "Provider returned error",
                    "metadata": {"raw": "max_tokens must be <= 8192"},
                }
            }
        return ok_raw

    monkeypatch.setattr(ProxyLLM, "_post", fake_200_max_tokens)
    llm2 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    r2 = await llm2.complete(small_hist)
    assert r2["text"] == "ok" and r2["api_error"] is None
    assert len(seen) == 2 and "max_tokens" in seen[0] and "max_tokens" not in seen[1]

    # 3. Small-context (<160K chars) Turn-1 overflow -> drops default max_tokens and recovers.
    seen.clear()

    def fake_small_ctx_overflow(self, url, headers, body):
        seen.append(dict(body))
        if "max_tokens" in body:
            raise HTTPStatusError(400, "This model's maximum context length is 32768 tokens")
        return ok_raw

    monkeypatch.setattr(ProxyLLM, "_post", fake_small_ctx_overflow)
    llm3 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    r3 = await llm3.complete(small_hist)
    assert r3["text"] == "ok"
    assert len(seen) == 2 and "max_tokens" in seen[0] and "max_tokens" not in seen[1]

    # 4. Large-context (>=160K chars) overflow MUST NOT drop default max_tokens (lets _run_loop compact & clamp).
    seen.clear()
    big_hist = [{"role": "system", "text": "S" * 10_000}, {"role": "user", "text": "U" * 200_000}]

    def fake_large_ctx_overflow(self, url, headers, body):
        seen.append(dict(body))
        raise HTTPStatusError(400, "This model's maximum context length is 200000 tokens")

    monkeypatch.setattr(ProxyLLM, "_post", fake_large_ctx_overflow)
    llm4 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    with pytest.raises(HTTPStatusError):
        await llm4.complete(big_hist)
    assert len(seen) == 1 and seen[0]["max_tokens"] == OPENROUTER_DEFAULT_MAX_TOKENS
    assert llm4._omit_default_max_tokens == [False]

    # 5. Explicit cfg["maxTokens"] NEVER drops max_tokens on 400, and unrelated 400 never retries.
    seen.clear()
    monkeypatch.setattr(ProxyLLM, "_post", fake_400_max_tokens)
    llm5 = ProxyLLM({**base_cfg, "maxTokens": 32768}, tools=MESH_TOOL_DEFS)
    with pytest.raises(HTTPStatusError):
        await llm5.complete(small_hist)
    assert len(seen) == 1 and seen[0]["max_tokens"] == 32768

    seen.clear()

    def fake_unrelated_400(self, url, headers, body):
        seen.append(dict(body))
        raise HTTPStatusError(400, "invalid model id")

    monkeypatch.setattr(ProxyLLM, "_post", fake_unrelated_400)
    llm6 = ProxyLLM(base_cfg, tools=MESH_TOOL_DEFS)
    with pytest.raises(HTTPStatusError):
        await llm6.complete(small_hist)
    assert len(seen) == 1 and llm6._omit_default_max_tokens == [False]
