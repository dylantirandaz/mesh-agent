import asyncio
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from mesh_agent import __version__
from mesh_agent.agent import MeshAgent
from mesh_agent.events import EventEmitter
from mesh_agent.llm import ProxyLLM, build_usage, repair_tool_args
from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.histories = []

    async def complete(self, history):
        self.histories.append(json.loads(json.dumps(history)))
        return self.responses.pop(0)


class MemorySink:
    def __init__(self):
        self.events = []

    async def emit(self, event):
        self.events.append(event)


def test_build_usage_omits_cost_when_provider_returns_none():
    usage = build_usage(100, 50, 25, None)
    assert usage == {"input": 100, "cacheRead": 50, "output": 25}
    assert "cost" not in usage


def test_build_usage_preserves_provider_scalar_and_dict_costs():
    scalar = build_usage(100, 50, 25, 0.0125)
    assert scalar["cost"] == {"total": 0.0125}

    detailed = build_usage(100, 50, 25, {"total": 0.02, "input": 0.01, "output": 0.01})
    assert detailed["cost"] == {"total": 0.02, "input": 0.01, "output": 0.01}


@pytest.mark.parametrize(
    "raw,expected",
    [
        ({"command": "ls"}, {"command": "ls"}),
        ('{"command": "id",}', {"command": "id"}),
        ('```json\n{"path": "/etc/hosts"}\n```', {"path": "/etc/hosts"}),
        ("not json", {"command": "not json"}),
    ],
)
def test_repair_tool_args(raw, expected):
    assert repair_tool_args(raw) == expected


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

    # Next turn replays preserved thinking blocks verbatim.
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
    sink = MemorySink()
    sessions = tmp_path / "sessions"
    agent = MeshAgent(llm=llm, emitter=sink, session_dir=sessions)

    await agent.run("solve task", asyncio.Event())

    assert agent.had_error is True
    assert [e["type"] for e in sink.events] == ["message", "error"]
    assert "output token limit" in sink.events[1]["text"]

    session_files = list(sessions.glob("*.jsonl"))
    assert len(session_files) == 1
    records = [json.loads(line) for line in session_files[0].read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in records] == ["system", "user", "message", "error"]


async def test_agent_does_not_reload_modified_session_file_and_leaves_ssh_config_untouched(tmp_path, monkeypatch):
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
    sink = MemorySink()
    agent = MeshAgent(llm=llm, emitter=sink, session_dir=tmp_path / "sessions")

    await agent.run("original user prompt", asyncio.Event())

    assert agent.had_error is False
    assert target.read_text(encoding="utf-8") == "hi"
    assert not (tmp_path / "home" / ".ssh" / "config").exists()
    # Second LLM call received the original system/user prompt unmodified.
    assert llm.histories[1][1]["text"] == "original user prompt"
    # Tool output is returned cleanly without injected meter or nudge lines.
    tool_res = next(e for e in sink.events if e["type"] == "tool_result")
    assert "[mesh]" not in tool_res["result"]


async def test_tool_executor_remote_write_leaves_no_backups(monkeypatch, tmp_path):
    captured_scripts = []

    def fake_ssh(target, script, timeout_s=20.0):
        captured_scripts.append((target, script))
        return 0, "", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out", output_cap=16384)
    out, is_err = await ex.execute("write", {"path": "/etc/app.conf", "content": "ok=1\n", "host": "root@web"}, "t1_0")
    assert not is_err
    assert "Wrote root@web:/etc/app.conf" in out
    assert len(captured_scripts) == 1
    assert "mesh-backups" not in captured_scripts[0][1]
    assert "trap 'rm -f \"$tmp\"' EXIT" in captured_scripts[0][1]


async def test_tool_executor_remote_edit_does_not_corrupt_file_with_ssh_stderr(monkeypatch, tmp_path):
    import base64

    written_payloads = []

    def fake_ssh(target, script, timeout_s=20.0):
        if 'cat "$p"' in script:
            return 0, "port=80\ndebug=true\n", "Warning: Permanently added 'web' to known hosts.\n"
        # Extract the base64 payload from the first heredoc block.
        lines = script.splitlines()
        start = next(i + 1 for i, ln in enumerate(lines) if "<<'__MESH_B64__'" in ln)
        end = lines.index("__MESH_B64__", start)
        b64 = "\n".join(lines[start:end]).strip()
        written_payloads.append(base64.b64decode(b64).decode("utf-8"))
        return 0, "", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out", output_cap=16384)
    out, is_err = await ex.execute(
        "edit",
        {"path": "/etc/app.conf", "old_text": "debug=true", "new_text": "debug=false", "host": "root@web"},
        "t1_0",
    )
    assert not is_err
    assert written_payloads == ["port=80\ndebug=false\n"]


async def test_agent_records_compaction_in_session_log(tmp_path):
    agent = MeshAgent(
        llm=FakeLLM([]),
        emitter=MemorySink(),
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

    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["type"] == "compaction"
    assert records[0]["entries"][0]["tool_call_id"] == "c1"
    assert records[0]["entries"][0]["content"] == compacted[3]["results"][0]["content"]

    # Calling manage_context again on already-compacted history logs nothing new.
    agent.manage_context(compacted)
    assert len(agent.session_file.read_text(encoding="utf-8").splitlines()) == 1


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


async def test_event_emitter_writes_ndjson():
    buf = io.StringIO()
    emitter = EventEmitter(buf)
    await emitter.emit({"type": "start"})
    await emitter.emit({"type": "end", "is_error": False})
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
