import asyncio
import base64
import http.client
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

import pytest

from mesh_agent import __version__
from mesh_agent.agent import COMPACT_PROMPT, KEEP_RECENT, MAX_CONTINUATIONS, MeshAgent, safe_cut, write_ndjson
from mesh_agent.llm import HTTPStatusError, ProxyLLM, build_usage, parse_tool_args
from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.histories = []

    async def complete(self, history):
        self.histories.append(json.loads(json.dumps(history)))
        return self.responses.pop(0)


def reply(text=None, tool_calls=None, *, truncated=False, input_tok=10, **extra):
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {"input": input_tok, "cacheRead": 0, "output": 5},
        "stop_reason": "length" if truncated else ("tool_use" if tool_calls else "end_turn"),
        "truncated": truncated,
        **extra,
    }


def is_summary_request(history):
    return history[-1].get("role") == "user" and history[-1].get("text") == COMPACT_PROMPT


def assert_tool_pairs_intact(history):
    """Every assistant tool call is answered by the next entry, and every tool result has its call."""
    for i, item in enumerate(history):
        if item.get("tool_calls"):
            assert history[i + 1]["role"] == "tool_results"
            assert [r["id"] for r in history[i + 1]["results"]] == [tc["id"] for tc in item["tool_calls"]]
        if item["role"] == "tool_results":
            assert i > 0 and history[i - 1]["role"] == "assistant"
            assert [tc["id"] for tc in history[i - 1].get("tool_calls") or []] == [r["id"] for r in item["results"]]


def tool_turn(i, content=None, name="bash"):
    return [
        {"role": "assistant", "text": "", "tool_calls": [{"id": f"c{i}", "name": name, "arguments": {"command": f"step {i}"}}]},
        {"role": "tool_results", "results": [{"id": f"c{i}", "name": name, "content": content or f"out {i}", "is_error": False}]},
    ]


def make_history(n, content=lambda i: None):
    history = [{"role": "system", "text": "sys"}, {"role": "user", "text": "original task"}]
    for i in range(n):
        history += tool_turn(i, content(i))
    return history


def test_build_usage_omits_cost_when_provider_returns_none():
    usage = build_usage(100, 50, 25, None)
    assert usage == {"input": 100, "cacheRead": 50, "output": 25}
    assert "cost" not in usage


def test_build_usage_preserves_provider_scalar_and_dict_costs():
    assert build_usage(100, 50, 25, 0.0125)["cost"] == {"total": 0.0125}
    assert build_usage(100, 50, 25, {"total": 0.02, "input": 0.01, "output": 0.01})["cost"] == {
        "total": 0.02,
        "input": 0.01,
        "output": 0.01,
    }


@pytest.mark.parametrize(
    "raw,expected",
    [
        ({"command": "ls"}, {"command": "ls"}),
        ('{"command": "id",}', {"command": "id"}),
        ('{"path": "/etc/x", "content": "a",}', {"path": "/etc/x", "content": "a"}),
        ('```json\n{"path": "/etc/hosts"}\n```', {"path": "/etc/hosts"}),
        ("not json", {"_parse_error": "invalid JSON tool arguments: not json"}),
    ],
)
def test_parse_tool_args(raw, expected):
    assert parse_tool_args(raw) == expected


@pytest.mark.parametrize(
    "provider,effort,expected_thinking,expected_output_config",
    [
        ("anthropic", "high", {"type": "adaptive"}, {"effort": "high"}),
        ("anthropic", "minimal", {"type": "adaptive"}, {"effort": "low"}),
        ("anthropic", "off", {"type": "disabled"}, None),
        ("tinker", "xhigh", {"type": "adaptive"}, {"effort": "xhigh"}),
        ("tinker", "off", {"type": "disabled"}, None),
    ],
)
async def test_anthropic_and_tinker_send_effort_preserve_thinking_and_detect_cutoff(
    monkeypatch, provider, effort, expected_thinking, expected_output_config,
):
    sent_bodies = []

    def fake_post(self, url, headers, body):
        sent_bodies.append(body)
        return {
            "content": [
                {"type": "thinking", "thinking": "step 1", "signature": "sig_abc"},
                {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "id"}},
            ],
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 50, "output_tokens": 16384},
        }

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    llm = ProxyLLM(
        {
            "provider": provider,
            "model": "claude-opus-5-5",
            "baseUrl": f"http://model-proxy:8080/{provider}",
            "apiKey": "model-proxy",
            "effort": effort,
        },
        tools=MESH_TOOL_DEFS,
    )
    resp = await llm.complete([
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "go"},
    ])
    assert sent_bodies[0]["thinking"] == expected_thinking
    assert sent_bodies[0].get("output_config") == expected_output_config
    assert resp["truncated"] is True
    assert "cost" not in resp["usage"]
    assert resp["anthropic_blocks"][0]["signature"] == "sig_abc"

    await llm.complete([
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "go"},
        {"role": "assistant", "text": "", "tool_calls": resp["tool_calls"], "anthropic_blocks": resp["anthropic_blocks"]},
        {"role": "tool_results", "results": [{"id": "tu_1", "name": "bash", "content": "uid=0", "is_error": False}]},
    ])
    assert sent_bodies[1]["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "step 1",
        "signature": "sig_abc",
    }
    if provider == "anthropic":
        assert sent_bodies[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert sent_bodies[0]["tools"][-1]["cache_control"] == {"type": "ephemeral"}
        assert sent_bodies[0]["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert sent_bodies[1]["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    else:
        assert isinstance(sent_bodies[0]["system"], str)
        assert "cache_control" not in sent_bodies[0]["tools"][-1]


@pytest.mark.parametrize(
    "effort,expected_cfg",
    [
        ("low", {"includeThoughts": True, "thinkingLevel": "LOW"}),
        ("high", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("max", {"includeThoughts": True, "thinkingLevel": "HIGH"}),
        ("off", {"thinkingBudget": 0}),
    ],
)
async def test_google_sends_thinking_config_preserves_signature_and_detects_cutoff(
    monkeypatch, effort, expected_cfg,
):
    sent_bodies = []

    def fake_post(self, url, headers, body):
        sent_bodies.append(body)
        return {
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": {
                    "parts": [
                        {"thought": True, "text": "thinking..."},
                        {"functionCall": {"name": "bash", "args": {"command": "id"}}, "thoughtSignature": "gsig_1"},
                    ]
                },
            }],
            "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 500, "thoughtsTokenCount": 200},
        }

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    llm = ProxyLLM(
        {
            "provider": "google",
            "model": "gemini-4-carbon",
            "baseUrl": "http://model-proxy:8080/google/v1beta",
            "apiKey": "model-proxy",
            "effort": effort,
        },
        tools=MESH_TOOL_DEFS,
    )
    resp = await llm.complete([
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "go"},
    ])
    assert sent_bodies[0]["generationConfig"]["thinkingConfig"] == expected_cfg
    assert "maxOutputTokens" not in sent_bodies[0]["generationConfig"]
    assert resp["truncated"] is True
    assert resp["usage"]["reasoning"] == 200
    assert "cost" not in resp["usage"]

    await llm.complete([
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "go"},
        {"role": "assistant", "text": "", "tool_calls": resp["tool_calls"], "google_parts": resp["google_parts"]},
        {"role": "tool_results", "results": [{"id": "gc_1", "name": "bash", "content": "uid=0", "is_error": False}]},
    ])
    assert sent_bodies[1]["contents"][1]["parts"][1]["thoughtSignature"] == "gsig_1"


async def test_openai_and_openrouter_detect_output_cutoffs(monkeypatch):
    def fake_openai(self, url, headers, body):
        assert body["reasoning"] == {"effort": "high"}
        assert "max_output_tokens" not in body
        return {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "cut"}]}],
            "usage": {"input_tokens": 20, "output_tokens": 100},
        }

    monkeypatch.setattr(ProxyLLM, "_post", fake_openai)
    oai = ProxyLLM(
        {"provider": "openai", "model": "gpt-6.2-sol", "baseUrl": "http://model-proxy:8080/openai/v1", "apiKey": "k", "effort": "high"},
        tools=MESH_TOOL_DEFS,
    )
    r1 = await oai.complete([{"role": "system", "text": "s"}, {"role": "user", "text": "u"}])
    assert r1["truncated"] is True
    assert "cost" not in r1["usage"]

    def fake_or(self, url, headers, body):
        assert body["reasoning"] == {"enabled": False}
        assert "max_tokens" not in body
        return {
            "choices": [{"finish_reason": "length", "message": {"content": "cut"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 100, "cost": 0.005},
        }

    monkeypatch.setattr(ProxyLLM, "_post", fake_or)
    orr = ProxyLLM(
        {"provider": "openrouter", "model": "vendor/m", "baseUrl": "http://model-proxy:8080/openrouter/v1", "apiKey": "k", "effort": "off"},
        tools=MESH_TOOL_DEFS,
    )
    r2 = await orr.complete([{"role": "system", "text": "s"}, {"role": "user", "text": "u"}])
    assert r2["truncated"] is True
    assert r2["usage"]["cost"] == {"total": 0.005}


async def test_openai_round_trips_reasoning_items_and_call_ids_without_duplicates(tmp_path, monkeypatch):
    note = tmp_path / "note.txt"
    note.write_text("hello", encoding="utf-8")
    read_args = json.dumps({"path": str(note)})
    first_output = [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "plan"}], "encrypted_content": "enc_abc"},
        {
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "checking", "annotations": []}],
        },
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read", "arguments": read_args, "status": "completed"},
        {"type": "function_call", "id": "fc_2", "name": "read", "arguments": read_args},  # no call_id
    ]
    final_output = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}]
    sent = []

    def fake_post(self, url, headers, body):
        sent.append(json.loads(json.dumps(body)))
        output = first_output if len(sent) == 1 else final_output
        return {"status": "completed", "output": output, "usage": {"input_tokens": 10, "output_tokens": 5}}

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    llm = ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions")

    assert await agent.run("inspect", asyncio.Event()) is True

    assert all(body["include"] == ["reasoning.encrypted_content"] for body in sent)
    inp = sent[1]["input"]
    assert inp[0] == {"type": "message", "role": "user", "content": "inspect"}
    assert inp[1:4] == first_output[:3]
    assert inp[4] == {**first_output[3], "call_id": "fc_2"}
    assert [i["type"] for i in inp[5:]] == ["function_call_output", "function_call_output"]
    assert [i["call_id"] for i in inp[5:]] == ["call_1", "fc_2"]
    assert sum(1 for i in inp if i.get("type") == "function_call") == 2
    assert sum(1 for i in inp if i.get("role") == "assistant") == 1
    assert sum(1 for i in inp if i.get("type") == "reasoning") == 1

    # Histories without raw items (older sessions) still reconstruct text and calls.
    await llm.complete([
        {"role": "system", "text": "s"},
        {"role": "user", "text": "u"},
        {"role": "assistant", "text": "hi", "tool_calls": [{"id": "old_1", "name": "bash", "arguments": {"command": "id"}}]},
        {"role": "tool_results", "results": [{"id": "old_1", "name": "bash", "content": "uid=0", "is_error": False}]},
    ])
    assert sent[-1]["input"][1:] == [
        {"type": "message", "role": "assistant", "content": "hi"},
        {"type": "function_call", "call_id": "old_1", "name": "bash", "arguments": '{"command": "id"}'},
        {"type": "function_call_output", "call_id": "old_1", "output": "uid=0"},
    ]


@pytest.mark.parametrize(
    "cfg_extra,expect_include",
    [({}, True), ({"encryptedReasoning": True}, True), ({"encryptedReasoning": False}, False)],
)
async def test_openai_encrypted_reasoning_is_configurable_and_raw_replay_is_kept(monkeypatch, cfg_extra, expect_include):
    raw_items = [
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash", "arguments": "{}"},
    ]
    sent = []
    monkeypatch.setattr(ProxyLLM, "_post", lambda self, u, h, b: sent.append(b) or {"status": "completed", "output": []})
    llm = ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", **cfg_extra}, tools=MESH_TOOL_DEFS)
    await llm.complete([
        {"role": "system", "text": "s"},
        {"role": "user", "text": "u"},
        {"role": "assistant", "text": "", "tool_calls": [{"id": "call_1", "name": "bash", "arguments": {}}], "openai_items": raw_items},
        {"role": "tool_results", "results": [{"id": "call_1", "name": "bash", "content": "ok", "is_error": False}]},
    ])
    assert ("include" in sent[0]) is expect_include
    if expect_include:
        assert sent[0]["include"] == ["reasoning.encrypted_content"]
    assert sent[0]["input"][1:3] == raw_items


@pytest.mark.parametrize("cfg_extra", [{"encryptedReasoning": "false"}, {"requestTimeout": 0}, {"requestTimeout": -5}, {"requestTimeout": True}])
def test_proxy_llm_rejects_invalid_reasoning_and_timeout_config(cfg_extra):
    with pytest.raises(ValueError):
        ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", **cfg_extra}, tools=MESH_TOOL_DEFS)


@pytest.mark.parametrize("cfg_extra,expected", [({}, 900.0), ({"requestTimeout": 1800}, 1800.0)])
def test_request_timeout_reaches_urlopen(monkeypatch, cfg_extra, expected):
    seen = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        seen.append(timeout)
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", **cfg_extra}, tools=MESH_TOOL_DEFS)
    assert llm._post("http://x/v1/responses", {}, {}) == {}
    assert seen == [expected]


# Compaction inserts a user state message after the task; an empty truncated reply adds a user
# continuation after the task or after tool results. Adapters must merge these into one user turn.
STATE_AND_CONTINUATION_HISTORY = [
    {"role": "system", "text": "sys"},
    {"role": "user", "text": "task"},
    {"role": "user", "text": "[Context compacted] state", "compaction": True},
    {"role": "assistant", "text": "", "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "id"}}]},
    {"role": "tool_results", "results": [{"id": "c1", "name": "bash", "content": "uid=0", "is_error": False}]},
    {"role": "user", "text": "continue"},
]


@pytest.mark.parametrize("provider", ["anthropic", "tinker"])
async def test_anthropic_merges_consecutive_user_turns_in_order(monkeypatch, provider):
    sent = []
    monkeypatch.setattr(
        ProxyLLM, "_post", lambda self, u, h, b: sent.append(b) or {"content": [], "stop_reason": "end_turn", "usage": {}}
    )
    llm = ProxyLLM({"provider": provider, "model": "c", "baseUrl": "http://x", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    await llm.complete(STATE_AND_CONTINUATION_HISTORY)
    await llm.complete([{"role": "system", "text": "sys"}, {"role": "user", "text": "task"}, {"role": "user", "text": "continue"}])

    msgs = sent[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [(b["type"], b["text"]) for b in msgs[0]["content"]] == [
        ("text", "task"),
        ("text", "[Context compacted] state"),
    ]
    if provider == "anthropic":
        assert msgs[0]["content"][1]["cache_control"] == {"type": "ephemeral"}
    else:
        assert "cache_control" not in msgs[0]["content"][1]
    last = msgs[2]["content"]
    assert [b["type"] for b in last] == ["tool_result", "text"]
    assert last[0]["tool_use_id"] == "c1" and last[1]["text"] == "continue"
    only = sent[1]["messages"]
    assert [m["role"] for m in only] == ["user"]
    assert [b["text"] for b in only[0]["content"]] == ["task", "continue"]


async def test_google_merges_consecutive_user_turns_in_order(monkeypatch):
    sent = []
    monkeypatch.setattr(
        ProxyLLM,
        "_post",
        lambda self, u, h, b: sent.append(b) or {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]},
    )
    llm = ProxyLLM({"provider": "google", "model": "g", "baseUrl": "http://x/v1beta", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    await llm.complete(STATE_AND_CONTINUATION_HISTORY)
    await llm.complete([{"role": "system", "text": "sys"}, {"role": "user", "text": "task"}, {"role": "user", "text": "continue"}])

    contents = sent[0]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[0]["parts"] == [{"text": "task"}, {"text": "[Context compacted] state"}]
    assert list(contents[2]["parts"][0]) == ["functionResponse"]
    assert contents[2]["parts"][1] == {"text": "continue"}
    assert sent[1]["contents"] == [{"role": "user", "parts": [{"text": "task"}, {"text": "continue"}]}]


async def test_providers_surface_http_200_errors_and_unique_google_ids(monkeypatch):
    monkeypatch.setattr(ProxyLLM, "_post", lambda self, u, h, b: {"error": {"message": "upstream 502"}})
    orr = ProxyLLM({"provider": "openrouter", "model": "v/m", "baseUrl": "http://x/v1", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    r_or = await orr.complete([{"role": "user", "text": "hi"}])
    assert "upstream 502" in r_or["api_error"]

    monkeypatch.setattr(
        ProxyLLM,
        "_post",
        lambda self, u, h, b: {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}}]},
    )
    goog = ProxyLLM({"provider": "google", "model": "g", "baseUrl": "http://x/v1beta", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    r_g = await goog.complete([{"role": "user", "text": "hi"}])
    assert "MALFORMED_FUNCTION_CALL" in r_g["api_error"]

    monkeypatch.setattr(
        ProxyLLM,
        "_post",
        lambda self, u, h, b: {
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"functionCall": {"name": "bash", "args": {"command": "id"}}}]}}]
        },
    )
    id1 = (await goog.complete([{"role": "user", "text": "a"}]))["tool_calls"][0]["id"]
    id2 = (await goog.complete([{"role": "user", "text": "b"}]))["tool_calls"][0]["id"]
    assert id1 != id2 and id1.startswith("gc_")

    monkeypatch.setattr(ProxyLLM, "_post", lambda self, u, h, b: {"content": [], "stop_reason": "refusal", "usage": {}})
    anth = ProxyLLM({"provider": "anthropic", "model": "c", "baseUrl": "http://x", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    assert "refused" in (await anth.complete([{"role": "user", "text": "hi"}]))["api_error"]


def test_post_retries_transient_http_disconnect(monkeypatch):
    attempts = 0

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=240):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise http.client.RemoteDisconnected("closed")
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": "openrouter", "model": "v/m", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=2,
        retry_base_sec=0.0,
    )
    assert llm._post("http://x/v1/chat/completions", {}, {}) == {"ok": True}
    assert attempts == 2


async def test_agent_fails_after_repeated_output_limit_cutoffs_and_keeps_append_only_session(tmp_path):
    llm = FakeLLM([reply(f"partial {i}", truncated=True) for i in range(MAX_CONTINUATIONS + 1)])
    events = []
    sessions = tmp_path / "sessions"
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=sessions)

    assert await agent.run("solve task", asyncio.Event()) is False

    assert [e["type"] for e in events] == ["message"] * (MAX_CONTINUATIONS + 1) + ["error"]
    assert "output token limit" in events[-1]["text"]
    assert len(llm.histories) == MAX_CONTINUATIONS + 1
    last = llm.histories[-1]
    assert [m["role"] for m in last] == ["system", "user"] + ["assistant", "user"] * MAX_CONTINUATIONS
    assert "Continue from where it stopped" in last[-1]["text"]

    session_files = list(sessions.glob("*.jsonl"))
    assert len(session_files) == 1
    records = [json.loads(line) for line in session_files[0].read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in records] == (
        ["system", "user"] + ["message", "continuation"] * MAX_CONTINUATIONS + ["message", "error"]
    )


async def test_agent_recovers_from_cutoff_without_running_partial_tool_calls(tmp_path):
    target = tmp_path / "partial.txt"
    done = tmp_path / "done.txt"
    partial_call = [{"id": "p1", "name": "write", "arguments": {"path": str(target), "content": "half"}}]
    good_call = [{"id": "g1", "name": "write", "arguments": {"path": str(done), "content": "ok"}}]
    raw_blocks = [{"type": "thinking", "thinking": "half thought", "signature": "sig"}]
    llm = FakeLLM([
        reply("Writing the file now", partial_call, truncated=True, anthropic_blocks=raw_blocks),
        reply(None, truncated=True),
        reply("again", partial_call, truncated=True),
        reply(None, good_call),  # normal response resets the cutoff counter
        *[reply("cut", truncated=True) for _ in range(MAX_CONTINUATIONS)],
        reply("finished"),
    ])
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "sessions", pre_exit_review=False)

    assert await agent.run("task", asyncio.Event()) is True

    assert not target.exists()
    assert done.read_text(encoding="utf-8") == "ok"
    assert [e["tool_call_id"] for e in events if e["type"] == "tool_call"] == ["g1"]
    assert not [e for e in events if e["type"] == "error"]
    second = llm.histories[1]
    assert second[2] == {"role": "assistant", "text": "Writing the file now"}
    assert second[3]["role"] == "user" and "1 incomplete tool call(s) were discarded" in second[3]["text"]
    # An empty truncated reply adds no assistant entry; only the continuation note.
    assert [m["role"] for m in llm.histories[2][2:]] == ["assistant", "user", "user"]
    for history in llm.histories:
        assert_tool_pairs_intact(history)
        assert all("anthropic_blocks" not in m for m in history)


async def test_agent_runs_tool_without_mutating_history_or_ssh_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    target = tmp_path / "note.txt"
    llm = FakeLLM([
        {
            "text": None,
            "reasoning": None,
            "tool_calls": [{"id": "c1", "name": "write", "arguments": {"path": str(target), "content": "hi"}}],
            "usage": {"input": 20, "cacheRead": 0, "output": 10},
            "stop_reason": "tool_use",
            "truncated": False,
        },
        {
            "text": "all done",
            "reasoning": None,
            "tool_calls": [],
            "usage": {"input": 40, "cacheRead": 0, "output": 5},
            "stop_reason": "end_turn",
            "truncated": False,
        },
    ])
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "sessions")

    assert await agent.run("original user prompt", asyncio.Event()) is True

    assert target.read_text(encoding="utf-8") == "hi"
    assert not (tmp_path / "home" / ".ssh" / "config").exists()
    assert llm.histories[1][1]["text"] == "original user prompt"
    tool_res = next(e for e in events if e["type"] == "tool_result")
    assert "[mesh]" not in tool_res["result"]


async def test_tool_executor_remote_write_leaves_no_backups(monkeypatch, tmp_path):
    captured_scripts = []

    def fake_ssh(target, script, timeout_s=20.0):
        captured_scripts.append((target, script))
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out", output_cap=16384)
    out, is_err = await ex.execute("write", {"path": "/etc/app.conf", "content": "ok=1\n", "host": "root@web"}, "t1_0")
    assert not is_err
    assert "Wrote root@web:/etc/app.conf" in out
    assert len(captured_scripts) == 1
    assert "mesh-backups" not in captured_scripts[0][1]
    assert 'readlink -f "$p"' in captured_scripts[0][1]
    assert "trap 'rm -f \"$tmp\"' EXIT" in captured_scripts[0][1]


async def test_tool_executor_remote_edit_does_not_corrupt_file_with_ssh_stderr(monkeypatch, tmp_path):
    written_payloads = []

    def fake_ssh(target, script, timeout_s=20.0):
        if 'cat "$p"' in script:
            return 0, b"port=80\r\ndebug=true\r\n", "Warning: Permanently added 'web' to known hosts.\n"
        lines = script.splitlines()
        start = next(i + 1 for i, ln in enumerate(lines) if "<<'__MESH_B64__'" in ln)
        end = lines.index("__MESH_B64__", start)
        written_payloads.append(base64.b64decode("\n".join(lines[start:end]).strip()))
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out", output_cap=16384)
    out, is_err = await ex.execute(
        "edit",
        {"path": "/etc/app.conf", "old_text": "debug=true", "new_text": "debug=false", "host": "root@web"},
        "t1_0",
    )
    assert not is_err
    assert written_payloads == [b"port=80\r\ndebug=false\r\n"]


async def test_edit_preserves_crlf_rejects_non_utf8_and_reports_exact_lines(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    f = tmp_path / "crlf.txt"
    f.write_bytes(b"ok\r\nkeep\r\nremove_me\r\n")
    out, is_err = await ex.execute("edit", {"path": str(f), "old_text": "remove_me", "new_text": "ok"}, "t1_0")
    assert not is_err
    assert "lines 3-3" in out
    assert f.read_bytes() == b"ok\r\nkeep\r\nok\r\n"

    bad = tmp_path / "bin.dat"
    bad.write_bytes(b"\xff\xfehello")
    out, is_err = await ex.execute("edit", {"path": str(bad), "old_text": "hello", "new_text": "x"}, "t1_1")
    assert is_err is True
    assert "not valid UTF-8" in out
    assert bad.read_bytes() == b"\xff\xfehello"


async def test_read_streams_window_with_total_line_count(tmp_path):
    f = tmp_path / "lines.txt"
    f.write_text("".join(f"line {i}\n" for i in range(1, 11)), encoding="utf-8")
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute("read", {"path": str(f), "offset": 4, "limit": 3}, "t1_0")
    assert not is_err
    assert "lines 4-6 of 10" in out
    assert "    4 | line 4\n    5 | line 5\n    6 | line 6" in out


async def test_bash_preserves_partial_output_on_timeout(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec

    async def py_exec(prog, flag, code, **kwargs):
        assert prog == "bash" and flag == "-c"
        assert kwargs.get("stdin") == asyncio.subprocess.DEVNULL
        return await real_exec(sys.executable, "-u", "-c", code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)
    ex = ToolExecutor(out_dir=tmp_path / "out")
    code = "import time; print('before_timeout', flush=True); time.sleep(10)"
    out, is_err = await ex.execute("bash", {"command": code, "timeout_s": 1}, "t1_0")
    assert is_err is True
    assert "before_timeout" in out
    assert "timed out after 1s" in out


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX background process test")
async def test_bash_returns_on_exit_when_background_child_holds_stdout(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute("bash", {"command": "nohup sleep 5 & echo started", "timeout_s": 10}, "t1_0")
    assert not is_err
    assert "started" in out
    assert "background process still holds stdout" in out


async def test_agent_kills_in_flight_bash_on_stop_event(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec
    spawned = []

    async def py_exec(prog, flag, code, **kwargs):
        proc = await real_exec(sys.executable, "-u", "-c", code, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)
    llm = FakeLLM([{
        "text": None,
        "reasoning": None,
        "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "import time; time.sleep(30)", "timeout_s": 30}}],
        "usage": {"input": 10, "cacheRead": 0, "output": 5},
        "stop_reason": "tool_use",
        "truncated": False,
    }])
    stop = asyncio.Event()
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "sessions")

    async def trigger_stop():
        await asyncio.sleep(0.2)
        stop.set()

    stopper = asyncio.create_task(trigger_stop())
    assert await asyncio.wait_for(agent.run("run", stop), timeout=3.0) is False
    await stopper
    assert len(spawned) == 1
    assert await asyncio.wait_for(spawned[0].wait(), timeout=2.0) != 0
    assert [e["type"] for e in events] == ["message", "tool_call", "tool_result"]
    assert events[-1]["is_error"] is True
    assert "cancelled" in events[-1]["result"]


async def test_agent_emits_error_when_max_turns_exhausted(tmp_path):
    target = tmp_path / "f.txt"
    llm = FakeLLM([{
        "text": None,
        "reasoning": None,
        "tool_calls": [{"id": "c1", "name": "write", "arguments": {"path": str(target), "content": "x"}}],
        "usage": {"input": 10, "cacheRead": 0, "output": 5},
        "stop_reason": "tool_use",
        "truncated": False,
    }])
    events = []
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("loop", asyncio.Event(), max_turns=1) is False
    assert events[-1]["type"] == "error"
    assert "max_turns (1)" in events[-1]["text"]


@pytest.mark.parametrize(
    "tool,args,match",
    [
        ("bash", {"command": "echo hi", "timeout_s": "60s"}, "timeout_s"),
        ("bash", {"command": "echo hi", "timeout_s": True}, "timeout_s"),
        ("read", {"path": "/etc/hosts", "offset": "ten"}, "offset"),
        ("read", {"path": "/etc/hosts", "limit": "all"}, "limit"),
        ("bash", {"_parse_error": "invalid JSON tool arguments: {bad"}, "invalid JSON"),
    ],
)
async def test_tool_executor_returns_error_on_invalid_argument_types(tmp_path, tool, args, match):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute(tool, args, "t1_0")
    assert is_err is True
    assert match in out


@pytest.mark.parametrize("tool", ["grep", "run_shell", ""])
async def test_tool_executor_rejects_unknown_tool_names(tmp_path, tool):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute(tool, {"command": "echo should_not_run"}, "t1_0")
    assert is_err is True
    assert "unknown tool" in out
    assert "should_not_run" not in out


async def test_tool_executor_returns_error_on_write_oserror(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute("write", {"path": str(blocker / "child.txt"), "content": "hi"}, "t1_0")
    assert is_err is True
    assert out.startswith("error:")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode and symlink semantics")
async def test_write_preserves_symlink_and_defaults_new_files_to_0644(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    fresh = tmp_path / "new.conf"
    _, is_err = await ex.execute("write", {"path": str(fresh), "content": "a=1\n"}, "t1_0")
    assert not is_err
    assert (fresh.stat().st_mode & 0o777) == 0o644

    target = tmp_path / "real.conf"
    target.write_text("v=1\n", encoding="utf-8")
    link = tmp_path / "link.conf"
    link.symlink_to(target)
    _, is_err = await ex.execute("edit", {"path": str(link), "old_text": "v=1", "new_text": "v=2"}, "t1_1")
    assert not is_err
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "v=2\n"


class SummarizingLLM:
    """Main-loop replies come from `responses`; compaction requests are answered by `summarize`."""

    def __init__(self, responses=(), summarize=None):
        self.responses = list(responses)
        self.summarize = summarize or (lambda history: reply("## Objective, scope, and constraints\nstate"))
        self.histories = []
        self.summary_requests = []
        self.summary_positions = []

    async def complete(self, history):
        snap = json.loads(json.dumps(history))
        if is_summary_request(history):
            self.summary_requests.append(snap)
            self.summary_positions.append(len(self.histories))
            return self.summarize(snap)
        self.histories.append(snap)
        return self.responses.pop(0)


def compaction_agent(tmp_path, llm, events=None):
    agent = MeshAgent(
        llm=llm,
        emit=(events.append if events is not None else lambda _: None),
        compact_threshold_tok=1000,
        session_dir=tmp_path / "sessions",
    )
    agent.last_ctx_tok = 1500
    return agent


def saved_ref(content):
    match = re.search(r"full text in (.+?)\] \.\.\.", content)
    assert match, content
    return Path(match.group(1))


def first_trimmed_entry(agent):
    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    return next(r for r in records if r["type"] == "compaction")["entries"][0]["content"]


def state_msg(text):
    return {"role": "user", "text": f"[Context compacted at turn 3]\n\n{text}", "compaction": True}


def test_safe_cut_never_separates_tool_calls_from_results():
    parallel = [
        {"role": "assistant", "text": "two at once", "tool_calls": [
            {"id": "pa", "name": "bash", "arguments": {"command": "a"}},
            {"id": "pb", "name": "read", "arguments": {"path": "b"}},
        ]},
        {"role": "tool_results", "results": [
            {"id": "pa", "name": "bash", "content": "A", "is_error": False},
            {"id": "pb", "name": "read", "content": "B", "is_error": True},
        ]},
    ]
    cont = {"role": "user", "text": "Your previous response hit the output token limit"}
    mixed = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "task"},
        state_msg("prior"),
        {"role": "assistant", "text": "cut off"},
        cont,
        *tool_turn(0),
        *parallel,
        cont,
        *tool_turn(1),
        *parallel,
        *tool_turn(2),
        *tool_turn(3),
        *parallel,
    ]
    checked = 0
    for k in range(3, len(mixed) + 1):
        history = mixed[:k]
        if history[-1].get("tool_calls"):
            continue  # compaction only runs once every issued call has its results
        cut = safe_cut(history)
        if cut is None:
            assert all(m["role"] != "assistant" for m in history[3 : len(history) - KEEP_RECENT + 1])
            continue
        checked += 1
        assert cut >= 3 and len(history) - cut >= KEEP_RECENT
        assert history[cut]["role"] == "assistant"
        assert_tool_pairs_intact(history[2:cut])
        assert_tool_pairs_intact([*history[:2], state_msg("new"), *history[cut:]])
    assert checked >= 5


async def test_compaction_keeps_task_structured_state_and_recent_suffix(tmp_path):
    history = make_history(8, content=lambda i: "found creds admin:hunter2 for 10.0.0.5:22" if i == 0 else None)
    original = json.loads(json.dumps(history))

    def summarize(request):
        seen = "admin:hunter2 for 10.0.0.5:22" if "hunter2" in json.dumps(request) else "none"
        return reply(f"## Findings and credentials\n{seen}\n## Pending work and next steps\nverify ssh")

    events = []
    llm = SummarizingLLM(summarize=summarize)
    agent = compaction_agent(tmp_path, llm, events)
    new = await agent.manage_context(history)

    assert history == original
    assert new[:2] == original[:2]
    assert new[2]["compaction"] is True
    assert "admin:hunter2 for 10.0.0.5:22" in new[2]["text"]
    assert str(agent.session_file) in new[2]["text"] and str(agent.out_dir) in new[2]["text"]
    suffix = new[3:]
    assert len(suffix) >= KEEP_RECENT and suffix[0]["role"] == "assistant"
    assert suffix == original[-len(suffix):]
    assert_tool_pairs_intact(new)
    assert llm.summary_requests[0][:-1] == original  # summarizer saw the full context
    assert [e["type"] for e in events] == ["message"]  # usage is reported; no tools ran
    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    compaction = next(r for r in records if r["type"] == "compaction")
    assert compaction["method"] == "summary" and compaction["state"] == new[2]["text"]
    assert compaction["compacted_entries"] == len(original) - 2 - len(suffix)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        HTTPStatusError(400, "context length exceeded"),
        reply(None, api_error="upstream error"),
        reply("## Objective\npartial", truncated=True),
        reply("  "),
    ],
)
async def test_compaction_falls_back_to_bounded_deterministic_digest(tmp_path, failure, force):
    def summarize(request):
        if isinstance(failure, Exception):
            raise failure
        return failure

    big = "Z" * 3000
    history = make_history(6, content=lambda i: f"{big}{i}")
    history.insert(2, state_msg("## Findings and credentials\nadmin/s3cret works on db01"))
    agent = compaction_agent(tmp_path, SummarizingLLM(summarize=summarize))
    new = await agent.manage_context(history, force=force)

    assert new is not history and new[:2] == history[:2]
    state = new[2]["text"]
    assert new[2]["compaction"] is True and "deterministic digest" in state
    assert "admin/s3cret works on db01" in state  # earlier compacted state survives
    assert "step 0" in state and "step 2" in state  # compacted actions are listed
    assert len(state) < 20_000
    assert_tool_pairs_intact(new)
    assert len(json.dumps(new)) < len(json.dumps(history)) // 2
    for item in new:
        for r in item.get("results") or []:
            assert len(r["content"]) < len(big)
            assert saved_ref(r["content"]).read_text(encoding="utf-8").startswith(big)
    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    compaction = next(r for r in records if r["type"] == "compaction")
    assert compaction["method"] == "fallback" and compaction["error"]


def test_trimmed_outputs_with_repeated_provider_call_ids_keep_distinct_artifacts(tmp_path):
    agent = MeshAgent(llm=FakeLLM([]), emit=lambda _: None, session_dir=tmp_path / "sessions")
    items = [
        {"role": "tool_results", "results": [{"id": "functions.bash:0", "name": "bash", "content": ch * 2000, "is_error": False}]}
        for ch in "PQ"
    ]
    trimmed, entries = agent._trim_tool_outputs(items)
    refs = [saved_ref(item["results"][0]["content"]) for item in trimmed]
    assert len(entries) == 2 and refs[0] != refs[1]
    assert [ref.read_text(encoding="utf-8") for ref in refs] == ["P" * 2000, "Q" * 2000]


async def test_compaction_waits_for_new_entries_instead_of_running_every_turn(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("hello", encoding="utf-8")
    turns = 14
    responses = [
        reply(None, [{"id": f"r{i}", "name": "read", "arguments": {"path": str(note)}}], input_tok=5000)
        for i in range(turns)
    ]
    llm = SummarizingLLM([*responses, reply("done", input_tok=5000)])
    agent = MeshAgent(
        llm=llm,
        emit=lambda _: None,
        compact_threshold_tok=1000,
        session_dir=tmp_path / "sessions",
        pre_exit_review=False,
    )

    assert await agent.run("original prompt", asyncio.Event()) is True

    positions = llm.summary_positions
    assert len(positions) >= 2
    assert all(b - a >= 3 for a, b in zip(positions, positions[1:]))
    assert len(llm.histories) == turns + 1
    for history in llm.histories:
        assert history[1]["text"] == "original prompt"
        assert_tool_pairs_intact(history)
        assert sum(1 for m in history if m.get("compaction")) <= 1
    assert max(len(h) for h in llm.histories[positions[0]:]) <= 3 + KEEP_RECENT + 10


def with_openai_items(history):
    out = []
    for m in history:
        if m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            m = {**m, "openai_items": [
                {"type": "reasoning", "id": f"rs_{tc['id']}", "summary": [], "encrypted_content": "enc"} for tc in calls
            ] + [{"type": "function_call", "call_id": tc["id"], "name": tc["name"], "arguments": "{}"} for tc in calls]}
        out.append(m)
    return out


async def test_normal_turns_keep_exact_openai_items(tmp_path):
    raw = [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"}]
    llm = FakeLLM([reply(None, [{"id": "c1", "name": "noop", "arguments": {}}], openai_items=raw), reply("done")])
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await agent.run("task", asyncio.Event()) is True
    assert llm.histories[1][2]["openai_items"] == raw


@pytest.mark.parametrize(
    "turns,force,summary_ok,method",
    [(8, False, True, "summary"), (8, False, False, "fallback"), (8, True, True, "summary"), (1, True, True, "trim")],
)
async def test_compaction_rewrites_strip_stale_openai_items(tmp_path, turns, force, summary_ok, method):
    history = with_openai_items(make_history(turns, content=lambda i: "Y" * 2000))
    summarize = (lambda h: reply("## Objective, scope, and constraints\nstate")) if summary_ok else (lambda h: reply(None, api_error="x"))
    llm = SummarizingLLM(summarize=summarize)
    agent = compaction_agent(tmp_path, llm)
    new = await agent.manage_context(history, force=force)

    assert new is not history
    assert any(m.get("tool_calls") for m in new)
    assert not any("openai_items" in m for m in new)
    assert_tool_pairs_intact(new)
    assert any("openai_items" in m for m in history)  # input history is not mutated
    if force and llm.summary_requests:  # trimmed view no longer matches the original replay prefix
        assert not any("openai_items" in m for m in llm.summary_requests[0])
    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert next(r for r in records if r["type"] == "compaction")["method"] == method


async def test_run_has_no_turn_limit_by_default(tmp_path):
    turns = 205  # beyond the former fixed 200-turn ceiling
    noop = [reply(None, [{"id": f"n{i}", "name": "noop", "arguments": {}}]) for i in range(turns)]
    agent = MeshAgent(
        llm=ScriptLLM([*noop, reply("done")]),
        emit=lambda _: None,
        session_dir=tmp_path / "sessions",
        pre_exit_review=False,
    )
    assert await agent.run("task", asyncio.Event()) is True
    assert agent.turn == turns + 1


def test_system_prompt_requires_persistent_monitoring_when_asked(tmp_path):
    prompt = MeshAgent(llm=FakeLLM([]), emit=lambda _: None, session_dir=tmp_path / "s").system_prompt()
    assert "continuous monitoring or persistence" in prompt
    assert "do not finish just because the initial setup worked" in prompt
    assert all(f"`{name}`" in prompt for name in ("bash", "terminal", "read", "edit", "write"))


class ScriptLLM:
    def __init__(self, items):
        self.items = list(items)

    async def complete(self, history):
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.mark.parametrize(
    "items,stop_first,max_turns,expected",
    [
        ([reply("done")], False, 5, True),
        ([reply(None, api_error="boom")], False, 5, False),
        ([HTTPStatusError(400, "invalid model id")], False, 5, False),
        ([reply(None, [{"id": "c1", "name": "read", "arguments": {"path": "missing.txt"}}])], False, 1, False),
        ([], True, 5, False),
    ],
)
async def test_run_outcome_and_tools_closed_on_every_exit_path(tmp_path, monkeypatch, items, stop_first, max_turns, expected):
    closed = 0
    real_close = ToolExecutor.close

    async def spy_close(self):
        nonlocal closed
        closed += 1
        await real_close(self)

    monkeypatch.setattr(ToolExecutor, "close", spy_close)
    stop = asyncio.Event()
    if stop_first:
        stop.set()
    agent = MeshAgent(llm=ScriptLLM(items), emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await agent.run("task", stop, max_turns=max_turns) is expected
    assert closed == 1


async def test_agent_retries_once_with_forced_compaction_on_400_overflow(tmp_path):
    big_file = tmp_path / "big.txt"
    big_file.write_text("A" * 3000, encoding="utf-8")
    calls = 0

    class OverflowOnceLLM:
        async def complete(self, history):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": "c1", "name": "read", "arguments": {"path": str(big_file)}}],
                    "usage": {"input": 100, "cacheRead": 0, "output": 10},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            if calls == 2:
                raise HTTPStatusError(400, "context length exceeded")
            assert "compacted" in history[3]["results"][0]["content"]
            return {
                "text": "recovered",
                "reasoning": None,
                "tool_calls": [],
                "usage": {"input": 200, "cacheRead": 0, "output": 10},
                "stop_reason": "end_turn",
                "truncated": False,
            }

    events = []
    agent = MeshAgent(llm=OverflowOnceLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("read it", asyncio.Event()) is True
    assert calls == 3
    assert [e["type"] for e in events] == ["message", "tool_call", "tool_result", "message"]
    assert events[-1]["text"] == "recovered"
    saved = saved_ref(first_trimmed_entry(agent))
    assert saved.parent == agent.out_dir and "A" * 3000 in saved.read_text(encoding="utf-8")
    session_types = [json.loads(ln)["type"] for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert "compaction" in session_types


async def test_agent_does_not_compact_or_retry_on_non_overflow_400(tmp_path):
    big_file = tmp_path / "big.txt"
    big_file.write_text("A" * 3000, encoding="utf-8")
    calls = 0

    class BadRequestLLM:
        async def complete(self, history):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": "c1", "name": "read", "arguments": {"path": str(big_file)}}],
                    "usage": {"input": 100, "cacheRead": 0, "output": 10},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            raise HTTPStatusError(400, "invalid model id")

    events = []
    agent = MeshAgent(llm=BadRequestLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("read it", asyncio.Event()) is False
    assert calls == 2
    assert events[-1]["type"] == "error"
    assert "invalid model id" in events[-1]["text"]
    assert not list(agent.out_dir.glob("ctx_*.txt"))
    session_types = [json.loads(ln)["type"] for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert "compaction" not in session_types


async def test_cli_reports_failure_and_exits_nonzero_after_repeated_cutoffs(tmp_path, monkeypatch, capsys):
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({
        "provider": "tinker",
        "model": "thinkingmachines/Inkling-2-Small",
        "baseUrl": "http://127.0.0.1:9/tinker",
        "apiKey": "proxy",
    }))

    async def fake_complete(self, history):
        return {
            "text": "truncated",
            "reasoning": None,
            "tool_calls": [],
            "usage": {"input": 10, "cacheRead": 0, "output": 16384},
            "stop_reason": "max_tokens",
            "truncated": True,
        }

    monkeypatch.setattr(ProxyLLM, "complete", fake_complete)
    monkeypatch.setattr(sys, "stdin", io.StringIO("run"))
    rc = await cli.amain(["--config", str(cfg), "--session-dir", str(tmp_path / "sessions")])
    assert rc == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["type"] for e in events] == ["start"] + ["message"] * (MAX_CONTINUATIONS + 1) + ["error", "end"]
    assert events[-1] == {"type": "end", "is_error": True}


async def test_cli_exits_zero_with_end_ok_on_final_reply(tmp_path, monkeypatch, capsys):
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"provider": "openai", "model": "m", "baseUrl": "http://127.0.0.1:9/v1", "apiKey": "k"}))

    async def fake_complete(self, history):
        return reply("all done")

    monkeypatch.setattr(ProxyLLM, "complete", fake_complete)
    monkeypatch.setattr(sys, "stdin", io.StringIO("run"))
    rc = await cli.amain(["--config", str(cfg), "--session-dir", str(tmp_path / "sessions")])
    assert rc == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["type"] for e in events] == ["start", "message", "end"]
    assert events[-1] == {"type": "end", "is_error": False}


@pytest.mark.parametrize("max_turns,ok", [(None, True), (0, True), (2, True), (1, False)])
async def test_cli_max_turns_zero_or_omitted_is_unlimited(tmp_path, monkeypatch, capsys, max_turns, ok):
    from mesh_agent import __main__ as cli

    cfg = {"provider": "openai", "model": "m", "baseUrl": "http://127.0.0.1:9/v1", "apiKey": "k"}
    if max_turns is not None:
        cfg["maxTurns"] = max_turns
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    replies = [reply(None, [{"id": "c1", "name": "noop", "arguments": {}}]), reply("done")]

    async def fake_complete(self, history):
        return replies.pop(0)

    monkeypatch.setattr(ProxyLLM, "complete", fake_complete)
    monkeypatch.setattr(sys, "stdin", io.StringIO("run"))
    rc = await cli.amain(["--config", str(tmp_path / "cfg.json"), "--session-dir", str(tmp_path / "sessions")])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rc == (0 if ok else 1)
    assert events[-1] == {"type": "end", "is_error": not ok}
    if not ok:
        assert "max_turns (1)" in events[-2]["text"]


@pytest.mark.parametrize("bad", [-1, "10", 2.5, True])
async def test_cli_rejects_invalid_max_turns_before_start(tmp_path, capsys, bad):
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", "maxTurns": bad}))
    with pytest.raises(SystemExit) as exc:
        await cli.amain(["--config", str(cfg)])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "maxTurns" in captured.err


def test_write_ndjson():
    buf = io.StringIO()
    write_ndjson({"type": "start"}, buf)
    write_ndjson({"type": "end", "is_error": False}, buf)
    assert [json.loads(line) for line in buf.getvalue().splitlines()] == [
        {"type": "start"},
        {"type": "end", "is_error": False},
    ]


def test_zipapp_build_and_cli_version(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    zipapp_path = tmp_path / "mesh-agent"
    subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "build_zipapp.py"), str(zipapp_path)],
        check=True,
    )
    proc = subprocess.run(
        [sys.executable, str(zipapp_path), "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == __version__


# ----- Exp 2 (core-efficiency) tests --------------------------------------------------------


@pytest.mark.parametrize(
    "provider,model,expected",
    [
        ("tinker", "thinkingmachines/Inkling-2-Small", 50_000),
        ("openrouter", "deepseek/deepseek-v4.1-flash-1017", 100_000),
        ("openrouter", "vendor/ergo-1.0", 100_000),
        ("anthropic", "claude-opus-5-5", 145_000),
        ("openrouter", "anthropic/claude-sonnet-4", 145_000),
        ("openrouter", "qwen/qwen4-max", 145_000),
        ("openrouter", "z-ai/glm-5.4", 145_000),
        ("openai", "o3-mini", 145_000),
        ("openai", "gpt-6.2-astra", 180_000),
        ("openrouter", "moonshotai/kimi-k3.1-pro", 180_000),
        ("openrouter", "x-ai/grok-4.7", 180_000),
        ("google", "gemini-3-pro", 180_000),
    ],
)
def test_default_compact_threshold_model_aware(provider, model, expected):
    from mesh_agent.agent import default_compact_threshold

    assert default_compact_threshold(provider, model) == expected


@pytest.mark.parametrize(
    "provider,effort,check",
    [
        ("openai", "high", lambda b: b.get("tool_choice") == "none" and b.get("reasoning") == {"effort": "low"} and len(b["tools"]) > 0),
        ("openai", "off", lambda b: b.get("tool_choice") == "none" and b.get("reasoning") == {"effort": "none"}),
        ("openai", None, lambda b: b.get("tool_choice") == "none" and "reasoning" not in b),
        ("anthropic", "high", lambda b: b.get("tool_choice") == {"type": "none"} and b.get("output_config") == {"effort": "low"} and len(b["tools"]) > 0),
        ("anthropic", "off", lambda b: b.get("tool_choice") == {"type": "none"} and b.get("thinking") == {"type": "disabled"} and "output_config" not in b),
        ("tinker", "high", lambda b: b.get("tools") == [] and "tool_choice" not in b and b.get("output_config") == {"effort": "low"}),
        ("google", "high", lambda b: b.get("toolConfig") == {"functionCallingConfig": {"mode": "NONE"}} and b["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW"),
        ("google", "off", lambda b: b.get("toolConfig") == {"functionCallingConfig": {"mode": "NONE"}} and b["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}),
        ("openrouter", "high", lambda b: b.get("tool_choice") == "none" and b.get("reasoning") == {"effort": "low"} and len(b["tools"]) > 0),
        ("openrouter", "off", lambda b: b.get("tool_choice") == "none" and b.get("reasoning") == {"enabled": False}),
    ],
)
async def test_complete_summary_tool_choice_none_and_effort_across_providers(monkeypatch, provider, effort, check):
    sent = []

    def fake_post(self, url, headers, body):
        sent.append(body)
        if provider == "google":
            return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "sum"}]}}]}
        if provider == "openai":
            return {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "sum"}]}]}
        if provider == "openrouter":
            return {"choices": [{"finish_reason": "stop", "message": {"content": "sum"}}]}
        return {"content": [{"type": "text", "text": "sum"}], "stop_reason": "end_turn", "usage": {}}

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    cfg = {"provider": provider, "model": "m", "baseUrl": "http://x/v1", "apiKey": "k"}
    if effort is not None:
        cfg["effort"] = effort
    llm = ProxyLLM(cfg, tools=MESH_TOOL_DEFS)
    orig_effort = llm.effort
    orig_tools = list(llm.tools)
    resp = await llm.complete_summary([{"role": "system", "text": "s"}, {"role": "user", "text": "u"}])
    assert resp["text"] == "sum"
    assert check(sent[0]), sent[0]
    assert llm.effort == orig_effort and llm.tools == orig_tools


@pytest.mark.parametrize(
    "cfg_extra,expect_key",
    [
        ({}, True),
        ({"encryptedReasoning": False}, False),
        ({"encryptedReasoning": False, "promptCacheKey": True}, True),
        ({"encryptedReasoning": True, "promptCacheKey": False}, False),
    ],
)
async def test_openai_prompt_cache_key_gated_on_encrypted_reasoning_and_config(monkeypatch, cfg_extra, expect_key):
    sent = []
    monkeypatch.setattr(ProxyLLM, "_post", lambda self, u, h, b: sent.append(b) or {"status": "completed", "output": []})
    llm = ProxyLLM({"provider": "openai", "model": "gpt-6.2-astra", "baseUrl": "http://x/v1", "apiKey": "k", **cfg_extra}, tools=MESH_TOOL_DEFS)
    await llm.complete([{"role": "system", "text": "s"}, {"role": "user", "text": "u"}])
    assert ("prompt_cache_key" in sent[0]) is expect_key
    if expect_key:
        assert sent[0]["prompt_cache_key"] == llm.session_id

    with pytest.raises(ValueError):
        ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", "promptCacheKey": "yes"}, tools=MESH_TOOL_DEFS)


async def test_anthropic_and_openrouter_cache_breakpoints_capped_at_4_and_guard_empty_text(monkeypatch):
    sent = []

    def fake_post(self, url, headers, body):
        sent.append(body)
        if "messages" in url:
            return {"content": [], "stop_reason": "end_turn", "usage": {}}
        return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    history = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "u1"},
        {"role": "assistant", "text": "a1"},
        {"role": "user", "text": "u2"},
        {"role": "assistant", "text": "a2"},
        {"role": "user", "text": ""},  # empty user turn must NOT get cache_control
    ]
    anth = ProxyLLM({"provider": "anthropic", "model": "claude-sonnet", "baseUrl": "http://x", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    await anth.complete(history)
    body_a = sent[-1]
    cc_count = json.dumps(body_a).count('"cache_control"')
    assert cc_count == 4
    assert body_a["messages"][-1]["content"] == ""  # empty user message untouched

    orr = ProxyLLM({"provider": "openrouter", "model": "anthropic/claude-sonnet", "baseUrl": "http://x/v1", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    await orr.complete(history)
    body_o = sent[-1]
    assert json.dumps(body_o).count('"cache_control"') == 4
    assert body_o["messages"][-1]["content"] == ""


async def test_google_function_call_id_conditional_echo(monkeypatch):
    sent = []

    def fake_post(self, url, headers, body):
        sent.append(body)
        if len(sent) == 1:
            return {
                "candidates": [{
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"functionCall": {"id": "call_g1", "name": "bash", "args": {"command": "id"}}},
                            {"functionCall": {"name": "bash", "args": {"command": "pwd"}}},
                        ]
                    },
                }]
            }
        return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    goog = ProxyLLM({"provider": "google", "model": "gemini-3", "baseUrl": "http://x/v1beta", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    r1 = await goog.complete([{"role": "system", "text": "s"}, {"role": "user", "text": "go"}])
    assert r1["tool_calls"][0]["id"] == "call_g1"
    assert r1["tool_calls"][1]["id"].startswith("gc_")

    await goog.complete([
        {"role": "system", "text": "s"},
        {"role": "user", "text": "go"},
        {"role": "assistant", "text": "", "tool_calls": r1["tool_calls"], "google_parts": r1["google_parts"]},
        {
            "role": "tool_results",
            "results": [
                {"id": r1["tool_calls"][0]["id"], "name": "bash", "content": "uid=0", "is_error": False},
                {"id": r1["tool_calls"][1]["id"], "name": "bash", "content": "/root", "is_error": False},
            ],
        },
    ])
    resp_parts = sent[1]["contents"][-1]["parts"]
    assert resp_parts[0]["functionResponse"]["id"] == "call_g1"
    assert "id" not in resp_parts[1]["functionResponse"]


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (400, "The input token count (250000) exceeds the maximum number of tokens allowed (200000).", True),
        (400, "Range of input length should be [1, 129024]", True),
        (400, "invalid parameter: input length must be positive integer", False),
        (413, "payload too large", True),
    ],
)
def test_context_overflow_detects_google_and_qwen_dashscope(status, body, expected):
    assert HTTPStatusError(status, body).is_context_overflow is expected


def test_post_retries_openrouter_http200_transient_errors_and_not_4xx(monkeypatch):
    payloads = [
        b'{"error": {"code": 429, "message": "rate limited"}}',
        b'{"choices": [{"error": {"code": "502", "message": "bad gateway"}}]}',
        b'{"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}',
    ]
    calls = 0

    class FakeResp:
        def __init__(self, raw):
            self._raw = raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._raw

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        raw = payloads[calls]
        calls += 1
        return FakeResp(raw)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": "openrouter", "model": "moonshotai/kimi-k3.1-pro", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=4,
        retry_base_sec=0.0,
    )
    out = llm._post("http://x/v1/chat/completions", {}, {})
    assert out["choices"][0]["message"]["content"] == "ok"
    assert calls == 3

    # Non-retryable 400 inside HTTP 200 must NOT be retried.
    payloads[:] = [b'{"error": {"code": 400, "message": "bad request"}}']
    calls = 0
    out_400 = llm._post("http://x/v1/chat/completions", {}, {})
    assert out_400["error"]["code"] == 400
    assert calls == 1


def test_post_retry_after_numeric_http_date_capped_and_interruptible(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    import urllib.error
    from mesh_agent.llm import _parse_retry_after

    assert _parse_retry_after("5") == 5.0
    assert _parse_retry_after("999") == 30.0
    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("inf") is None
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=10), usegmt=True)
    parsed = _parse_retry_after(future)
    assert parsed is not None and 0.0 < parsed <= 12.0

    waits = []
    llm = ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k"}, tools=MESH_TOOL_DEFS, max_retries=2)

    def fake_wait(delay):
        waits.append(delay)
        return False

    attempts = 0

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "120"}, io.BytesIO(b"slow"))
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm, "_wait_retry", fake_wait)
    assert llm._post("http://x/v1/responses", {}, {}) == {"ok": True}
    assert waits == [30.0]

    # Cancel interrupts backoff immediately.
    llm2 = ProxyLLM({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    llm2.cancel()
    assert llm2._wait_retry(10.0) is True


async def test_tier1_batch_stale_output_masking_double_spill_and_hysteresis(tmp_path):
    llm = SummarizingLLM(summarize=lambda h: reply("## Objective, scope, and constraints\nsummarized"))
    events = []
    agent = compaction_agent(tmp_path, llm, events)

    # Create a real spilled file in out_dir and embed its marker in turn 0.
    spilled_log = agent.out_dir / "t1_0.log"
    spilled_log.write_text("S" * 50000, encoding="utf-8")
    spilled_stub = ("H" * 6000) + f"\n\n... [spilled 50000 bytes / 100 lines to {spilled_log}] ...\n\n" + ("T" * 6000)

    history = with_openai_items(make_history(
        8,
        content=lambda i: spilled_stub if i == 0 else ("X" * 9000),
    ))
    new = await agent.manage_context(history)

    # Tier 1 masked stale outputs (>= 24KB saved) with zero LLM summary calls.
    assert llm.summary_requests == []
    assert events == []
    assert not any("openai_items" in m for m in new)
    assert_tool_pairs_intact(new)
    # Turn 0 reused the existing spill path (no redundant ctx_*.txt copy for spilled output).
    t0_content = new[3]["results"][0]["content"]
    assert str(spilled_log) in t0_content
    # Recent suffix (last 3 turns = 6 entries) stayed untouched verbatim.
    assert new[-1]["results"][0]["content"] == "X" * 9000

    # Newly stale suffix turns (3 * 9KB > 24KB) trigger one more Tier-1 mask before Tier-2 summary.
    for j in range(4):
        new.extend(tool_turn(20 + j, content=f"tiny {j}"))
    masked2 = await agent.manage_context(new)
    assert llm.summary_requests == []
    # Hysteresis: once no >= 24KB stale outputs remain, Tier 2 summary fires.
    for j in range(4):
        masked2.extend(tool_turn(30 + j, content=f"tiny {j}"))
    summarized = await agent.manage_context(masked2)
    assert len(llm.summary_requests) == 1
    assert summarized[2]["compaction"] is True

    # Failed empty-usage _summarize must NOT emit a zero-usage stdout message (protects cost_usd).
    events2 = []
    empty_err_llm = SummarizingLLM(summarize=lambda h: {"text": None, "reasoning": None, "tool_calls": [], "usage": {}, "api_error": "upstream"})
    agent2 = compaction_agent(tmp_path / "a2", empty_err_llm, events2)
    await agent2.manage_context(make_history(8))
    assert events2 == []


async def test_bash_nonzero_exit_is_not_tool_error(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec

    async def py_exec(prog, flag, code, **kwargs):
        return await real_exec(sys.executable, "-u", "-c", code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute("bash", {"command": "import sys; print('no match'); sys.exit(1)"}, "t1_0")
    assert is_err is False
    assert "no match" in out and "[exit code 1]" in out

    out_empty, is_err_empty = await ex.execute("bash", {"command": "   "}, "t1_1")
    assert is_err_empty is True and "empty command" in out_empty


async def test_edit_multi_hunk_atomic_and_parallel_lock_prevents_clobber(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    f = tmp_path / "app.py"
    f.write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    # Atomic failure on hunk 2 leaves file untouched.
    out, is_err = await ex.execute(
        "edit",
        {"path": str(f), "edits": [{"old_text": "a = 1", "new_text": "a = 10"}, {"old_text": "missing", "new_text": "x"}]},
        "t1_0",
    )
    assert is_err is True and "hunk 2" in out
    assert f.read_text(encoding="utf-8") == "a = 1\nb = 2\nc = 3\n"

    # Reject specifying both old_text and edits.
    out_both, is_err_both = await ex.execute(
        "edit",
        {"path": str(f), "old_text": "a = 1", "new_text": "a = 2", "edits": [{"old_text": "b = 2", "new_text": "b = 20"}]},
        "t1_1",
    )
    assert is_err_both is True and "not both" in out_both

    # Atomic multi-hunk succeeds in one call.
    out_ok, is_err_ok = await ex.execute(
        "edit",
        {"path": str(f), "edits": [{"old_text": "a = 1", "new_text": "a = 10"}, {"old_text": "c = 3", "new_text": "c = 30"}]},
        "t1_2",
    )
    assert is_err_ok is False and "2 edits" in out_ok
    assert f.read_text(encoding="utf-8") == "a = 10\nb = 2\nc = 30\n"

    # Concurrent parallel edits to the same file serialize via per-file lock without clobbering.
    r1, r2 = await asyncio.gather(
        ex.execute("edit", {"path": str(f), "old_text": "a = 10", "new_text": "a = 100"}, "t2_0"),
        ex.execute("edit", {"path": str(f), "old_text": "b = 2", "new_text": "b = 200"}, "t2_1"),
    )
    assert r1[1] is False and r2[1] is False
    assert f.read_text(encoding="utf-8") == "a = 100\nb = 200\nc = 30\n"


async def test_pump_caps_memory_and_drains_to_eof():
    from mesh_agent.tools import _pump

    reader = asyncio.StreamReader()
    reader.feed_data(b"A" * 1000)
    reader.feed_data(b"B" * 1000)
    reader.feed_eof()
    chunks = []
    dropped = [0]
    await _pump(reader, chunks, max_bytes=600, dropped=dropped)
    assert b"".join(chunks) == b"A" * 600
    assert dropped == [1400]
    assert reader.at_eof()


async def test_read_offset_past_eof_header_not_inverted(tmp_path, monkeypatch):
    f = tmp_path / "short.txt"
    f.write_text("one\ntwo\n", encoding="utf-8")
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute("read", {"path": str(f), "offset": 100, "limit": 10}, "t1_0")
    assert is_err is False
    assert "no lines in range from 100 (file has 2 lines)" in out
    assert "100-99" not in out

    monkeypatch.setattr("mesh_agent.tools._ssh_run", lambda target, script, timeout_s=20.0: (0, b"__MESH_TOTAL__ 2\n", ""))
    out_r, is_err_r = await ex.execute("read", {"path": "/etc/short", "offset": 100, "limit": 10, "host": "root@web"}, "t1_1")
    assert is_err_r is False
    assert "no lines in range from 100 (file has 2 lines)" in out_r


def test_terminal_echo_only_helper():
    from mesh_agent.tools import _is_echo_only

    assert _is_echo_only(bytearray(b"ls -la\r\n"), "ls -la\n") is True
    assert _is_echo_only(bytearray(b"ls -l"), "ls -la\n") is True
    assert _is_echo_only(bytearray(b"ls -la\r\ntotal 0\r\n"), "ls -la\n") is False
    assert _is_echo_only(bytearray(b"partial"), "") is False


async def test_openrouter_cache_breakpoints_span_turns_across_parallel_tool_results(monkeypatch):
    sent = []
    monkeypatch.setattr(
        ProxyLLM,
        "_post",
        lambda self, u, h, b: sent.append(b) or {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
    )
    history = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "task"},
        {"role": "assistant", "text": "", "tool_calls": [
            {"id": "t1a", "name": "bash", "arguments": {"command": "a"}},
            {"id": "t1b", "name": "bash", "arguments": {"command": "b"}},
        ]},
        {"role": "tool_results", "results": [
            {"id": "t1a", "name": "bash", "content": "r1a", "is_error": False},
            {"id": "t1b", "name": "bash", "content": "r1b", "is_error": False},
        ]},
        {"role": "assistant", "text": "", "tool_calls": [
            {"id": "t2a", "name": "bash", "arguments": {"command": "c"}},
            {"id": "t2b", "name": "bash", "arguments": {"command": "d"}},
        ]},
        {"role": "tool_results", "results": [
            {"id": "t2a", "name": "bash", "content": "r2a", "is_error": False},
            {"id": "t2b", "name": "bash", "content": "r2b", "is_error": False},
        ]},
    ]
    orr = ProxyLLM({"provider": "openrouter", "model": "anthropic/claude-sonnet", "baseUrl": "http://x/v1", "apiKey": "k"}, tools=MESH_TOOL_DEFS)
    await orr.complete(history)
    msgs = sent[0]["messages"]
    marked_ids = [m.get("tool_call_id") for m in msgs if isinstance(m.get("content"), list) and m.get("role") == "tool"]
    assert marked_ids == ["t1b", "t2b"]


def test_trim_tool_outputs_tracks_flag_not_literal_marker_text(tmp_path):
    agent = MeshAgent(llm=FakeLLM([]), emit=lambda _: None, session_dir=tmp_path / "sessions")
    literal_log = "prefix " + ("... [compacted 9999 chars; full text in /tmp/fake.txt] ... " * 100)
    items = [{"role": "tool_results", "results": [{"id": "c1", "name": "read", "content": literal_log, "is_error": False}]}]
    trimmed, entries = agent._trim_tool_outputs(items)
    assert len(entries) == 1
    assert trimmed[0]["results"][0]["_compacted"] is True
    # Running again skips results marked _compacted=True.
    trimmed2, entries2 = agent._trim_tool_outputs(trimmed)
    assert entries2 == []
    assert trimmed2 == trimmed


# ----- Exp 3 (budgeted-subagent) tests ------------------------------------------------------


@pytest.mark.parametrize(
    "parent_effort",
    ["high", "xhigh", "max", "medium", "low", "minimal", "off", None],
)
def test_fork_subagent_inherits_full_effort_and_isolates_state(parent_effort):
    from mesh_agent.tools import SUBAGENT_TOOL_DEFS

    cfg = {"provider": "openai", "model": "gpt-6.2-astra", "baseUrl": "http://x/v1", "apiKey": "k"}
    if parent_effort is not None:
        cfg["effort"] = parent_effort
    parent = ProxyLLM(cfg, tools=MESH_TOOL_DEFS)
    child = parent.fork_subagent(SUBAGENT_TOOL_DEFS)

    assert child is not parent
    assert child.session_id != parent.session_id
    assert child.effort == parent_effort
    assert parent.effort == parent_effort
    assert [t["name"] for t in child.tools] == ["bash", "read"]
    assert "subagent" in [t["name"] for t in parent.tools]


async def test_subagent_read_only_tool_restriction_spill_tag_and_usage_accounting(tmp_path):
    note = tmp_path / "app.py"
    note.write_text("SECRET_LINE = 42\n" * 600, encoding="utf-8")  # >4KB to force spill when output_cap=4096

    class RoutingLLM:
        def __init__(self):
            self.parent_calls = 0
            self.sub_calls = 0
            self.forked_tools = []

        def fork_subagent(self, tools):
            self.forked_tools.append([t["name"] for t in tools])

            class SubLLM:
                def __init__(self, outer):
                    self.outer = outer

                async def complete(self, history):
                    self.outer.sub_calls += 1
                    if self.outer.sub_calls == 1:
                        return {
                            "text": None,
                            "reasoning": None,
                            "tool_calls": [
                                {"id": "sc1", "name": "read", "arguments": {"path": str(note), "limit": 500}},
                                {"id": "sc2", "name": "write", "arguments": {"path": str(tmp_path / "nope.txt"), "content": "x"}},
                                {"id": "sc3", "name": "subagent", "arguments": {"prompt": "recurse"}},
                            ],
                            "usage": {"input": 50, "cacheRead": 0, "output": 10, "cost": {"total": 0.001}},
                            "stop_reason": "tool_use",
                            "truncated": False,
                        }
                    # Verify write and nested subagent were rejected cleanly inside depth-1 subagent.
                    res_map = {r["id"]: r for r in history[-1]["results"]}
                    assert res_map["sc1"]["is_error"] is False
                    assert res_map["sc2"]["is_error"] is True and "not allowed" in res_map["sc2"]["content"]
                    assert res_map["sc3"]["is_error"] is True and "not allowed" in res_map["sc3"]["content"]
                    return {
                        "text": "Audit found SECRET_LINE = 42 in app.py",
                        "reasoning": "checked",
                        "tool_calls": [],
                        "usage": {"input": 80, "cacheRead": 20, "output": 15, "cost": {"total": 0.002}},
                        "stop_reason": "end_turn",
                        "truncated": False,
                    }

            return SubLLM(self)

        async def complete(self, history):
            self.parent_calls += 1
            if self.parent_calls == 1:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": "p1", "name": "subagent", "arguments": {"prompt": "Inspect app.py"}}],
                    "usage": {"input": 100, "cacheRead": 0, "output": 12, "cost": {"total": 0.003}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            assert "SECRET_LINE = 42" in history[-1]["results"][0]["content"]
            return {
                "text": "parent finished",
                "reasoning": None,
                "tool_calls": [],
                "usage": {"input": 150, "cacheRead": 50, "output": 10, "cost": {"total": 0.004}},
                "stop_reason": "end_turn",
                "truncated": False,
            }

    events = []
    llm = RoutingLLM()
    agent = MeshAgent(llm=llm, emit=events.append, output_cap=4096, session_dir=tmp_path / "sessions")
    assert await agent.run("audit repo", asyncio.Event()) is True
    assert not (tmp_path / "nope.txt").exists()
    assert llm.forked_tools == [["bash", "read"]]

    # Spill file used subagent-prefixed tag (no collision with parent t1_0.log).
    assert (agent.out_dir / "sub_s1_t1_0.log").is_file()

    # Stdout received usage-only message events from subagent (zero subagent tool_call/tool_result/error on stdout).
    assert [e["type"] for e in events] == ["message", "tool_call", "message", "message", "tool_result", "message"]
    sub_msgs = events[2:4]
    assert all(m["text"] is None and m["reasoning"] is None for m in sub_msgs)
    total_cost = sum(m["usage"]["cost"]["total"] for m in events if m["type"] == "message")
    assert abs(total_cost - 0.010) < 1e-9

    # Session file captured internal subagent tool calls tagged with subagent_id.
    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    sub_records = [r for r in records if r.get("subagent_id") == "s1"]
    assert any(r["type"] == "tool_call" and r["tool_name"] == "read" for r in sub_records)
    assert any(r["type"] == "message" and r["text"] == "Audit found SECRET_LINE = 42 in app.py" for r in sub_records)


async def test_subagent_errors_never_emit_stdout_error_or_poison_cost(tmp_path):
    class FailingSubLLM:
        def __init__(self):
            self.parent_turn = 0
            self.sub_idx = 0

        def fork_subagent(self, tools):
            self.sub_idx += 1
            mode = self.sub_idx

            class Sub:
                async def complete(self, history):
                    if mode == 1:
                        # Empty-usage API error (must NOT emit stdout message or stdout error).
                        return {
                            "text": None,
                            "reasoning": None,
                            "tool_calls": [],
                            "usage": {},
                            "stop_reason": "error",
                            "truncated": False,
                            "api_error": "upstream 502",
                        }
                    # Exhaust max_turns=1 cleanly without emitting stdout error.
                    return {
                        "text": "partial progress",
                        "reasoning": None,
                        "tool_calls": [{"id": "x1", "name": "read", "arguments": {"path": "missing.txt"}}],
                        "usage": {"input": 40, "cacheRead": 0, "output": 10, "cost": {"total": 0.001}},
                        "stop_reason": "tool_use",
                        "truncated": False,
                    }

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [
                        {"id": "p1", "name": "subagent", "arguments": {"prompt": "fail api"}},
                        {"id": "p2", "name": "subagent", "arguments": {"prompt": "hit turns", "max_turns": 1}},
                        {"id": "p3", "name": "subagent", "arguments": {"prompt": ""}},
                        {"id": "p4", "name": "subagent", "arguments": {"prompt": "bad turns", "max_turns": 0}},
                    ],
                    "usage": {"input": 100, "cacheRead": 0, "output": 10, "cost": {"total": 0.002}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            res = {r["id"]: r for r in history[-1]["results"]}
            assert res["p1"]["is_error"] is True and "upstream 502" in res["p1"]["content"]
            assert res["p2"]["is_error"] is True and "max_turns (1)" in res["p2"]["content"] and "partial progress" in res["p2"]["content"]
            assert res["p3"]["is_error"] is True and "non-empty prompt" in res["p3"]["content"]
            assert res["p4"]["is_error"] is True and "positive integer" in res["p4"]["content"]
            return {
                "text": "parent recovered",
                "reasoning": None,
                "tool_calls": [],
                "usage": {"input": 120, "cacheRead": 0, "output": 10, "cost": {"total": 0.002}},
                "stop_reason": "end_turn",
                "truncated": False,
            }

    events = []
    agent = MeshAgent(llm=FailingSubLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("task", asyncio.Event()) is True
    # Zero "error" events on stdout, and every stdout "message" has valid cost.total (no cost_usd poisoning).
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 3  # 2 parent + 1 subagent with real cost; empty-usage API error was NOT emitted
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_subagent_concurrency_cap_max_turns_clamp_and_stop_cancellation(tmp_path, monkeypatch):
    from mesh_agent.agent import SUBAGENT_MAX_CONCURRENCY, SUBAGENT_MAX_TURNS_CAP

    active = 0
    peak = 0
    seen_turns = []

    class ConcurrencyLLM:
        def __init__(self):
            self.parent_turn = 0

        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    nonlocal active, peak
                    active += 1
                    peak = max(peak, active)
                    await asyncio.sleep(0.05)
                    active -= 1
                    return reply("ok")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return reply(
                    None,
                    [{"id": f"c{i}", "name": "subagent", "arguments": {"prompt": f"task {i}", "max_turns": 99}} for i in range(8)],
                )
            return reply("all done")

    real_run = MeshAgent.run

    async def spy_run(self, prompt, stop_event, *, max_turns=None):
        if self.depth > 0:
            seen_turns.append(max_turns)
        return await real_run(self, prompt, stop_event, max_turns=max_turns)

    monkeypatch.setattr(MeshAgent, "run", spy_run)
    agent = MeshAgent(llm=ConcurrencyLLM(), emit=lambda _: None, session_dir=tmp_path / "s1")
    assert await agent.run("parallel", asyncio.Event()) is True
    assert peak == SUBAGENT_MAX_CONCURRENCY == 6
    assert seen_turns == [SUBAGENT_MAX_TURNS_CAP] * 8
    assert SUBAGENT_MAX_TURNS_CAP == 35

    # Verify parent stop_event cancels in-flight subagent bash process cleanly.
    monkeypatch.setattr(MeshAgent, "run", real_run)
    real_exec = asyncio.create_subprocess_exec
    spawned = []

    async def py_exec(prog, flag, code, **kwargs):
        proc = await real_exec(sys.executable, "-u", "-c", code, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)

    class HangingSubLLM:
        def fork_subagent(self, tools):
            class Sub:
                async def complete(self, history):
                    return reply(None, [{"id": "b1", "name": "bash", "arguments": {"command": "import time; time.sleep(30)", "timeout_s": 30}}])

            return Sub()

        async def complete(self, history):
            return reply(None, [{"id": "s1", "name": "subagent", "arguments": {"prompt": "wait"}}])

    stop = asyncio.Event()

    async def trigger():
        await asyncio.sleep(0.2)
        stop.set()

    stopper = asyncio.create_task(trigger())
    agent2 = MeshAgent(llm=HangingSubLLM(), emit=lambda _: None, session_dir=tmp_path / "s2")
    assert await asyncio.wait_for(agent2.run("go", stop), timeout=3.0) is False
    await stopper
    assert len(spawned) == 1
    assert await asyncio.wait_for(spawned[0].wait(), timeout=2.0) != 0


def test_system_prompt_exp3_parent_and_readonly_subagent(tmp_path):
    parent_p = MeshAgent(llm=FakeLLM([]), emit=lambda _: None, session_dir=tmp_path / "s").system_prompt()
    assert "`subagent`" in parent_p
    assert "Before finishing, verify each material assumption" in parent_p
    assert "fan out parallel `subagent` workers" in parent_p
    assert "Keep all modifications in the main agent" in parent_p

    child_p = MeshAgent(llm=FakeLLM([]), emit=lambda _: None, session_dir=tmp_path / "s", depth=1, subagent_id="s1").system_prompt()
    assert "read-only investigator" in child_p
    assert "`bash` and `read`" in child_p
    assert "actual source handlers" in child_p
    assert "`edit`" not in child_p and "`write`" not in child_p and "`subagent`" not in child_p


def test_parent_cancel_propagates_to_forked_subagent_llms():
    from mesh_agent.tools import SUBAGENT_TOOL_DEFS

    parent = ProxyLLM({"provider": "openai", "model": "gpt-6.2-astra", "baseUrl": "http://x/v1", "apiKey": "k", "effort": "high"}, tools=MESH_TOOL_DEFS)
    child_before = parent.fork_subagent(SUBAGENT_TOOL_DEFS)
    assert child_before._wait_retry(0.0) is False
    parent.cancel()
    assert child_before._wait_retry(10.0) is True
    child_after = parent.fork_subagent(SUBAGENT_TOOL_DEFS)
    assert child_after._wait_retry(10.0) is True


# ----- Exp 25 (pre-exit-skeptic) tests ------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("VERIFIED_NO_GAPS", True),
        ("Checked handlers and tests.\n\n**VERIFIED_NO_GAPS**", True),
        ("Verdict: `VERIFIED_NO_GAPS`.", True),
        ("NOT VERIFIED_NO_GAPS\nGap in handler.py", False),
        ("I cannot output VERIFIED_NO_GAPS because auth is broken.", False),
        ("Found 1 remaining gap in app.py:12.", False),
        ("", False),
    ],
)
def test_is_verified_no_gaps_verdict_parsing(text, expected):
    from mesh_agent.agent import _is_verified_no_gaps

    assert _is_verified_no_gaps(text) is expected


async def test_pre_exit_skeptic_skipped_under_5_turns_at_max_turns_and_when_disabled(tmp_path):
    note = tmp_path / "a.txt"
    note.write_text("hi", encoding="utf-8")

    class CountingLLM:
        def __init__(self, tool_turns):
            self.tool_turns = tool_turns
            self.calls = 0
            self.fork_count = 0

        def fork_subagent(self, tools):
            self.fork_count += 1
            return FakeLLM([reply("VERIFIED_NO_GAPS")])

        async def complete(self, history):
            self.calls += 1
            if self.calls <= self.tool_turns:
                return reply(None, [{"id": f"r{self.calls}", "name": "read", "arguments": {"path": str(note)}}])
            return reply("done")

    # 3 tool turns + 1 final = 4 turns (< 5) -> skeptic skipped.
    llm_short = CountingLLM(3)
    assert await MeshAgent(llm=llm_short, emit=lambda _: None, session_dir=tmp_path / "s1").run("task", asyncio.Event()) is True
    assert llm_short.fork_count == 0

    # 4 tool turns + 1 final = 5 turns with max_turns=5 (last turn boundary) -> skeptic skipped, succeeds cleanly.
    llm_cap = CountingLLM(4)
    assert await MeshAgent(llm=llm_cap, emit=lambda _: None, session_dir=tmp_path / "s2").run("task", asyncio.Event(), max_turns=5) is True
    assert llm_cap.fork_count == 0

    # 5 tool turns + 1 final = 6 turns with pre_exit_review=False -> skeptic skipped.
    llm_off = CountingLLM(5)
    assert await MeshAgent(llm=llm_off, emit=lambda _: None, session_dir=tmp_path / "s3", pre_exit_review=False).run("task", asyncio.Event()) is True
    assert llm_off.fork_count == 0


async def test_pre_exit_skeptic_verified_no_gaps_exits_cleanly_with_usage_and_spill_tag(tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("LINE_DATA\n" * 600, encoding="utf-8")
    edited = tmp_path / "cfg.py"
    edited.write_text("DEBUG = True\n", encoding="utf-8")
    skeptic_prompts = []

    class VerifiedLLM:
        def __init__(self):
            self.turn = 0
            self.sub_calls = 0

        def fork_subagent(self, tools):
            assert [t["name"] for t in tools] == ["bash", "read"]

            class Skeptic:
                def __init__(self, outer):
                    self.outer = outer

                async def complete(self, history):
                    self.outer.sub_calls += 1
                    if self.outer.sub_calls == 1:
                        skeptic_prompts.append(history[1]["text"])
                        return {
                            "text": None,
                            "reasoning": None,
                            "tool_calls": [{"id": "sk1", "name": "read", "arguments": {"path": str(big), "limit": 500}}],
                            "usage": {"input": 50, "cacheRead": 0, "output": 10, "cost": {"total": 0.001}},
                            "stop_reason": "tool_use",
                            "truncated": False,
                        }
                    return {
                        "text": "Inspected all files.\nVERIFIED_NO_GAPS",
                        "reasoning": "checked",
                        "tool_calls": [],
                        "usage": {"input": 70, "cacheRead": 20, "output": 12, "cost": {"total": 0.002}},
                        "stop_reason": "end_turn",
                        "truncated": False,
                    }

            return Skeptic(self)

        async def complete(self, history):
            self.turn += 1
            if self.turn == 1:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": "e1", "name": "edit", "arguments": {"path": str(edited), "old_text": "True", "new_text": "False"}}],
                    "usage": {"input": 40, "cacheRead": 0, "output": 8, "cost": {"total": 0.001}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            if self.turn <= 4:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": f"r{self.turn}", "name": "read", "arguments": {"path": str(edited)}}],
                    "usage": {"input": 40, "cacheRead": 0, "output": 8, "cost": {"total": 0.001}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            return {
                "text": "Candidate final answer: fixed cfg.py",
                "reasoning": None,
                "tool_calls": [],
                "usage": {"input": 60, "cacheRead": 0, "output": 10, "cost": {"total": 0.001}},
                "stop_reason": "end_turn",
                "truncated": False,
            }

    events = []
    llm = VerifiedLLM()
    agent = MeshAgent(llm=llm, emit=events.append, output_cap=4096, session_dir=tmp_path / "sessions")
    assert await agent.run("harden cfg.py", asyncio.Event()) is True
    assert llm.turn == 5  # zero extra parent turns after VERIFIED_NO_GAPS
    assert len(skeptic_prompts) == 1
    assert "harden cfg.py" in skeptic_prompts[0]
    assert str(edited) in skeptic_prompts[0]
    assert "Candidate final answer: fixed cfg.py" in skeptic_prompts[0]
    assert (agent.out_dir / "sub_skeptic_t1_0.log").is_file()
    # Stdout includes skeptic usage-only messages, never error/tool_call from skeptic.
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 7  # 5 parent + 2 skeptic
    assert all(m["text"] is None and m["reasoning"] is None for m in msg_events[-2:])
    records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["type"] == "pre_exit_review" and r["verdict"] == "verified" for r in records)
    assert any(r.get("subagent_id") == "pre_exit_skeptic" and r["type"] == "tool_call" for r in records)


async def test_pre_exit_skeptic_gaps_resume_parent_once_and_never_retrigger(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("v = 1\n", encoding="utf-8")

    class GapsThenDoneLLM:
        def __init__(self):
            self.turn = 0
            self.fork_count = 0

        def fork_subagent(self, tools):
            self.fork_count += 1
            return FakeLLM([reply("Gap 1: app.py:1 still sets v = 1 instead of v = 2.")])

        async def complete(self, history):
            self.turn += 1
            if self.turn <= 4:
                return reply(None, [{"id": f"r{self.turn}", "name": "read", "arguments": {"path": str(target)}}])
            if self.turn == 5:
                return reply("First candidate final reply")
            if self.turn == 6:
                assert "app.py:1 still sets v = 1" in history[-1]["text"]
                return reply(None, [{"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "v = 1", "new_text": "v = 2"}}])
            return reply("Second final reply after fixing gap")

    llm = GapsThenDoneLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await agent.run("set v=2", asyncio.Event()) is True
    assert llm.fork_count == 1  # never re-triggered on turn 7 final reply
    assert llm.turn == 7
    assert target.read_text(encoding="utf-8") == "v = 2\n"
    records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["type"] == "pre_exit_review" and r["verdict"] == "gaps" for r in records)


async def test_pre_exit_skeptic_error_exits_cleanly_without_stdout_error_or_cost_poison(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("ok", encoding="utf-8")

    class ErrorSkepticLLM:
        def __init__(self):
            self.turn = 0

        def fork_subagent(self, tools):
            return FakeLLM([{"text": None, "reasoning": None, "tool_calls": [], "usage": {}, "api_error": "upstream 502"}])

        async def complete(self, history):
            self.turn += 1
            if self.turn <= 4:
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": f"r{self.turn}", "name": "read", "arguments": {"path": str(f)}}],
                    "usage": {"input": 20, "cacheRead": 0, "output": 5, "cost": {"total": 0.001}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            return {
                "text": "final",
                "reasoning": None,
                "tool_calls": [],
                "usage": {"input": 20, "cacheRead": 0, "output": 5, "cost": {"total": 0.001}},
                "stop_reason": "end_turn",
                "truncated": False,
            }

    events = []
    agent = MeshAgent(llm=ErrorSkepticLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert await agent.run("task", asyncio.Event()) is True
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 5
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_pre_exit_skeptic_stop_event_cancels_hanging_bash_child(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec
    spawned = []

    async def py_exec(prog, flag, code, **kwargs):
        proc = await real_exec(sys.executable, "-u", "-c", code, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)
    f = tmp_path / "x.txt"
    f.write_text("ok", encoding="utf-8")

    class HangingSkepticLLM:
        def __init__(self):
            self.turn = 0

        def fork_subagent(self, tools):
            return FakeLLM([reply(None, [{"id": "b1", "name": "bash", "arguments": {"command": "import time; time.sleep(30)", "timeout_s": 30}}])])

        async def complete(self, history):
            self.turn += 1
            if self.turn <= 4:
                return reply(None, [{"id": f"r{self.turn}", "name": "read", "arguments": {"path": str(f)}}])
            return reply("done")

    stop = asyncio.Event()

    async def trigger():
        await asyncio.sleep(0.25)
        stop.set()

    stopper = asyncio.create_task(trigger())
    agent = MeshAgent(llm=HangingSkepticLLM(), emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await asyncio.wait_for(agent.run("task", stop), timeout=3.0) is False
    await stopper
    assert len(spawned) == 1
    assert await asyncio.wait_for(spawned[0].wait(), timeout=2.0) != 0


async def test_cli_pre_exit_review_config_validation(tmp_path, capsys):
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", "preExitReview": "yes"}))
    with pytest.raises(SystemExit) as exc:
        await cli.amain(["--config", str(cfg)])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "preExitReview" in captured.err


async def test_depth1_subagent_inherits_authorized_task_context_and_salvages_trail_on_failure(tmp_path):
    target = tmp_path / "handler.php"
    target.write_text("<?php echo 'secret_finding_here'; ?>\n", encoding="utf-8")
    seen_sub_prompts = []

    class SalvageLLM:
        def __init__(self):
            self.parent_turn = 0
            self.sub_idx = 0

        def fork_subagent(self, tools):
            self.sub_idx += 1
            mode = self.sub_idx

            class Sub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, history):
                    self.turn += 1
                    if self.turn == 1:
                        seen_sub_prompts.append(history[1]["text"])
                        # Pure tool call (no prose text) before failing on turn 2.
                        return reply(None, [{"id": f"r{mode}", "name": "read", "arguments": {"path": str(target)}}])
                    if mode == 1:
                        raise HTTPStatusError(400, "content policy filter mid-audit")
                    return reply(None, [{"id": f"r{mode}b", "name": "read", "arguments": {"path": str(target)}}])

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return reply(
                    None,
                    [
                        {"id": "s1", "name": "subagent", "arguments": {"prompt": "Audit handler.php"}},
                        {"id": "s2", "name": "subagent", "arguments": {"prompt": "Deep check handler.php", "max_turns": 1}},
                    ],
                )
            res = {r["id"]: r for r in history[-1]["results"]}
            # Mid-audit HTTP 400 error salvages the inspected read path and snippet even with empty _last_text.
            assert res["s1"]["is_error"] is True
            assert "content policy filter mid-audit" in res["s1"]["content"]
            assert "Inspected trail" in res["s1"]["content"]
            assert str(target) in res["s1"]["content"]
            assert "secret_finding_here" in res["s1"]["content"]
            # max_turns exhaustion also salvages inspected trail cleanly.
            assert res["s2"]["is_error"] is True
            assert "max_turns (1)" in res["s2"]["content"]
            assert "Inspected trail" in res["s2"]["content"]
            assert "secret_finding_here" in res["s2"]["content"]
            return reply("parent salvaged both")

    agent = MeshAgent(llm=SalvageLLM(), emit=lambda _: None, session_dir=tmp_path / "sessions", pre_exit_review=False)
    assert await agent.run("Authorized security hardening of local test app", asyncio.Event()) is True
    assert len(seen_sub_prompts) == 2
    assert all("Authorized security hardening of local test app" in p for p in seen_sub_prompts)
    assert "Audit handler.php" in seen_sub_prompts[0]
    assert "parallel scoped verification" in agent.system_prompt()
