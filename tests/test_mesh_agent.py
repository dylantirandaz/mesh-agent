import asyncio
import base64
import http.client
import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import pytest

from mesh_agent import __version__
from mesh_agent.agent import MeshAgent, write_ndjson
from mesh_agent.llm import HTTPStatusError, ProxyLLM, build_usage, parse_tool_args
from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.histories = []

    async def complete(self, history):
        self.histories.append(json.loads(json.dumps(history)))
        return self.responses.pop(0)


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


async def test_agent_emits_error_on_output_limit_cutoff_and_keeps_append_only_session(tmp_path):
    llm = FakeLLM([
        {
            "text": "partial answer",
            "reasoning": None,
            "tool_calls": [],
            "usage": {"input": 50, "cacheRead": 0, "output": 16384},
            "stop_reason": "length",
            "truncated": True,
        }
    ])
    events = []
    sessions = tmp_path / "sessions"
    agent = MeshAgent(llm=llm, emit=events.append, session_dir=sessions)

    await agent.run("solve task", asyncio.Event())

    assert [e["type"] for e in events] == ["message", "error"]
    assert "output token limit" in events[1]["text"]

    session_files = list(sessions.glob("*.jsonl"))
    assert len(session_files) == 1
    records = [json.loads(line) for line in session_files[0].read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in records] == ["system", "user", "message", "error"]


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

    await agent.run("original user prompt", asyncio.Event())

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
    out, is_err = await ex.execute("bash", {"command": "sleep 5 & echo started", "timeout_s": 10}, "t1_0")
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
    await asyncio.wait_for(agent.run("run", stop), timeout=3.0)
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
    await agent.run("loop", asyncio.Event(), max_turns=1)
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


async def test_agent_records_compaction_in_session_log(tmp_path):
    agent = MeshAgent(
        llm=FakeLLM([]),
        emit=lambda _: None,
        compact_threshold_tok=1000,
        session_dir=tmp_path / "sessions",
    )
    agent.last_ctx_tok = 1500
    agent.turn = 6
    big = "X" * 2000
    history = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "task"},
        {"role": "assistant", "text": "", "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "ls"}}]},
        {"role": "tool_results", "results": [{"id": "c1", "name": "bash", "content": big, "is_error": False}]},
        *({"role": "user", "text": f"turn {i}"} for i in range(7)),
    ]

    compacted = agent.manage_context(history)
    assert len(compacted[3]["results"][0]["content"]) < len(big)
    ref = agent.out_dir / "ctx_3_0.txt"
    assert ref.read_text(encoding="utf-8") == big
    assert str(ref) in compacted[3]["results"][0]["content"]

    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["type"] == "compaction"
    assert records[0]["entries"][0]["tool_call_id"] == "c1"
    assert records[0]["entries"][0]["content"] == compacted[3]["results"][0]["content"]

    assert agent.manage_context(compacted) is compacted
    assert len(agent.session_file.read_text(encoding="utf-8").splitlines()) == 1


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
    await agent.run("read it", asyncio.Event())
    assert calls == 3
    assert [e["type"] for e in events] == ["message", "tool_call", "tool_result", "message"]
    assert events[-1]["text"] == "recovered"
    assert (agent.out_dir / "ctx_3_0.txt").is_file()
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
    await agent.run("read it", asyncio.Event())
    assert calls == 2
    assert events[-1]["type"] == "error"
    assert "invalid model id" in events[-1]["text"]
    assert not list(agent.out_dir.glob("ctx_*.txt"))
    session_types = [json.loads(ln)["type"] for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert "compaction" not in session_types


async def test_cli_end_event_is_not_aborted_on_model_cutoff(tmp_path, monkeypatch, capsys):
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
    assert rc == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["type"] for e in events] == ["start", "message", "error", "end"]
    assert events[-1] == {"type": "end", "is_error": False}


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
