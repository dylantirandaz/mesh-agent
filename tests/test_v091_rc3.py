"""Tests for pruned v0.9.1-rc3: verbatim rc1 subagent prompt/schema, graceful wrap-up, P0/P1/P2 fixes, loop-breaker."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import pytest

from mesh_agent import __main__ as cli
import mesh_agent.agent as agent_mod
from mesh_agent.agent import (
    LOOP_RESET_PROMPT,
    SUBAGENT_WRAPUP_PROMPT,
    MeshAgent,
    _is_degenerate_output,
    _strip_turn_blocks,
)
from mesh_agent.llm import (
    HTTPStatusError,
    ProxyLLM,
    _retryable_http200_error,
    is_context_overflow_text,
)
from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor


class _FakeResp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _reply(text=None, tool_calls=None, *, truncated=False, input_tok=100, cost=0.001, **extra):
    return {
        "text": text,
        "reasoning": extra.pop("reasoning", None),
        "tool_calls": tool_calls or [],
        "usage": {
            "input": input_tok,
            "cacheRead": 0,
            "output": 20,
            **({"cost": {"total": cost}} if cost is not None else {}),
        },
        "stop_reason": "length" if truncated else ("tool_use" if tool_calls else "end_turn"),
        "truncated": truncated,
        **extra,
    }


# ----- 1. Pruning & Verbatim v0.9.0-rc1 Subagent Contract Verification -----


def test_rc3_preserves_rc1_subagent_schema_and_prompts_verbatim_and_drops_pruned_features(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    # Dropped features must NOT exist in rc3.
    assert not hasattr(agent_mod, "PRE_EXIT_GATE_PROMPT")
    assert not hasattr(agent_mod, "SUBAGENT_RESUME_BONUS")

    sub_tool = next(t for t in MESH_TOOL_DEFS if t["name"] == "subagent")
    assert "Default mode='inspect' is read-only with bash, read, and search only" in sub_tool["description"]
    assert "or to independently audit your work before finishing." in sub_tool["description"]
    assert "Optional mode='worker' grants bash, read, search, edit, write, and terminal" in sub_tool["description"]
    assert set(sub_tool["parameters"]["properties"].keys()) == {"prompt", "max_turns", "mode", "scope"}
    assert "resume" not in sub_tool["parameters"]["properties"]

    parent_p = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "p").system_prompt()
    assert "or for targeted follow-up verification (up to 8 calls per run)." in parent_p
    assert "prefer 1 parallel discovery wave of `subagent` workers across independent hosts, services, or subsystems" in parent_p
    assert "otherwise keep modifications in the main agent." in parent_p
    assert "Spawn selectively" not in parent_p
    assert "`resume`" not in parent_p
    # Neutral -A/-D anti-idle + verify wording + terminal list kept from aci/rc2.
    assert "ongoing monitoring or persistence is part of the objective" in parent_p
    assert "once your objective and verification are complete instead of idling in sleep loops" in parent_p
    assert "confirm actions or changes took effect" in parent_p
    assert "`list` active sessions" in parent_p

    child = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "c", depth=1, subagent_id="s1")
    child_p = child.system_prompt()
    assert child_p == (
        "You are a read-only investigator and auditor subagent. You only have `bash`, `read`, and `search`. "
        "Do not modify files, restart services, or alter system state; inspect only. "
        "Read actual source handlers, extensions, auth/data-exposure paths, configs, and unexpected "
        "file or integrity anomalies rather than stopping at directory listings or summaries. Batch "
        "independent read-only checks in parallel and look actively for missed issues, edge cases, "
        "bypass paths, or broken workflows. Keep working until your question is thoroughly answered, "
        "then reply without a tool call with concise, evidence-backed findings citing exact file "
        "paths, line numbers, endpoints, and observed outputs, plus what you verified versus could "
        "not check.\n"
        f"Tool outputs over {child.output_cap} bytes are saved under {child.out_dir}; inspect them with `read`."
    )


# ----- 2. Graceful Subagent max_turns Wrap-Up + Countdown Hints + subagentOutputCap -----


async def test_rc3_subagent_countdown_hints_and_graceful_wrapup_ignores_tool_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "0")
    target = tmp_path / "svc.py"
    target.write_text("line1\nline2\n", encoding="utf-8")
    sub_histories = []
    sub_tool_choices = []

    class WrapupLLM:
        def __init__(self):
            self.parent_n = 0

        def fork_subagent(self, tools):
            class Sub:
                def __init__(self):
                    self.n = 0

                async def complete(self, history, *, tool_choice=None):
                    self.n += 1
                    sub_histories.append(json.loads(json.dumps(history)))
                    sub_tool_choices.append(tool_choice)
                    if self.n <= 3:
                        return _reply(None, [{"id": f"r{self.n}", "name": "read", "arguments": {"path": str(target)}}], cost=0.002)
                    # Wrap-up turn (4th call): even if backend returns stray tool_calls despite tool_choice="none",
                    # wrap-up ignores them and returns the text cleanly!
                    return _reply(
                        "Verified svc.py: lines 1-2 clean; unchecked: none.",
                        [{"id": "ignored_tc", "name": "read", "arguments": {"path": str(target)}}],
                        cost=0.001,
                    )

            return Sub()

        async def complete(self, history):
            self.parent_n += 1
            if self.parent_n == 1:
                return _reply(None, [{"id": "s1", "name": "subagent", "arguments": {"prompt": "audit svc", "max_turns": 3}}], cost=0.003)
            res = history[-1]["results"][0]
            assert res["is_error"] is False
            assert "Verified svc.py: lines 1-2 clean" in res["content"]
            assert "[subagent 1/8 used]" in res["content"]
            return _reply("all done", cost=0.002)

    events = []
    agent = MeshAgent(llm=WrapupLLM(), emit=events.append, session_dir=tmp_path / "s")
    assert await agent.run("task", asyncio.Event()) is True

    # Tail hints appended ONLY for remaining 2 and 1 turns; wrap-up uses tool_choice="none".
    assert sub_tool_choices == [None, None, None, "none"]
    assert "[2 turns remaining]" in sub_histories[1][-1]["results"][-1]["content"]
    assert "[1 turn remaining]" in sub_histories[2][-1]["results"][-1]["content"]
    assert sub_histories[3][-1] == {"role": "user", "text": SUBAGENT_WRAPUP_PROMPT}

    # Zero stdout errors and every stdout message has numeric cost.total.
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 6  # 2 parent + 3 sub turns + 1 sub wrapup
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_rc3_subagent_output_cap_env_and_cli_config(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_SUBAGENT_OUTPUT_CAP", raising=False)
    a_def = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s0")
    assert a_def.subagent_output_cap == 8192

    monkeypatch.setenv("MESH_SUBAGENT_OUTPUT_CAP", "16384")
    a_env = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s1")
    assert a_env.subagent_output_cap == 16384

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "provider": "openrouter",
                "model": "test/m",
                "baseUrl": "http://127.0.0.1:9",
                "apiKey": "k",
                "subagentOutputCap": 8192,
            }
        ),
        encoding="utf-8",
    )
    created = []
    real_init = MeshAgent.__init__

    def spy_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created.append(self)

    async def fake_run(self, prompt, stop_event, *, max_turns=None):
        return True

    monkeypatch.delenv("MESH_SUBAGENT_OUTPUT_CAP", raising=False)
    monkeypatch.setattr(MeshAgent, "__init__", spy_init)
    monkeypatch.setattr(MeshAgent, "run", fake_run)
    monkeypatch.setattr(cli, "write_ndjson", lambda _: None)
    monkeypatch.setattr("sys.stdin", io.StringIO("hello"))

    assert await cli.amain(["--config", str(cfg_path), "--session-dir", str(tmp_path / "s2")]) == 0
    assert created[0].subagent_output_cap == 8192


@pytest.mark.parametrize("bad", [0, -100, True, "8192"])
async def test_rc3_cli_rejects_invalid_subagent_output_cap(tmp_path, bad):
    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(
        json.dumps({"provider": "openrouter", "model": "m", "baseUrl": "http://x", "apiKey": "k", "subagentOutputCap": bad}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        await cli.amain(["--config", str(cfg_path)])
    assert exc.value.code == 2


# ----- 3. P0/P1/P2 llm.py, agent.py, tools.py, build_zipapp.py Hardening -----


@pytest.mark.parametrize(
    "payload",
    [
        {"error": {"code": 429, "message": "rate limit policy exceeded"}},
        {"error": {"code": 502, "message": "Bad gateway", "metadata": {"headers": "Referrer-Policy: no-referrer"}}},
        {"error": {"code": 520, "message": "Cloudflare error", "metadata": {"raw": "Permissions-Policy: camera=()"}}},
        {"candidates": []},
    ],
)
def test_rc3_p0_http200_retryable_codes_and_google_empty_candidates(payload):
    assert _retryable_http200_error(payload) is not None


def test_rc3_p0_non_dict_json_retries_and_http422_overflow(monkeypatch):
    bodies = [b"null", b'"err"', b'{"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}']
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        body = bodies[calls]
        calls += 1
        return _FakeResp(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": "openrouter", "model": "v/m", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=4,
        retry_base_sec=0.0,
    )
    out = llm._post("http://x/v1/chat/completions", {}, {})
    assert calls == 3 and out["choices"][0]["message"]["content"] == "ok"
    assert HTTPStatusError(422, "Prompt exceeds maximum context length").is_context_overflow is True
    assert is_context_overflow_text("maximum context length is 131072") is True


async def test_rc3_p0_http200_overflow_and_openai_replay_400_recovery(tmp_path):
    calls = 0

    class RecoveryLLM:
        async def complete(self, history, *, tool_choice=None, effort=None):
            nonlocal calls
            calls += 1
            if tool_choice == "none":
                return _reply("## Objective, scope, and constraints\nsummary", cost=0.001)
            if calls <= 4:
                return _reply(
                    None,
                    [{"id": f"c{calls}", "name": "bash", "arguments": {"command": f"echo {calls}"}}],
                    openai_items=[
                        {"type": "reasoning", "encrypted_content": "enc"},
                        {"type": "function_call", "call_id": f"c{calls}", "name": "bash", "arguments": f'{{"command":"echo {calls}"}}'},
                    ],
                    cost=0.002,
                )
            if calls == 5:
                # OpenAI replay HTTP 400 -> strips openai_items and retries.
                assert any("openai_items" in m for m in history)
                raise HTTPStatusError(400, "Item 'rs_1' was provided without its required following item.")
            if calls == 6:
                assert not any("openai_items" in m for m in history)
                # HTTP-200 wrapped context overflow with costless usage -> compacts without poisoning cost!
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [],
                    "usage": {"input": 0, "cacheRead": 0, "output": 0},
                    "stop_reason": "error",
                    "truncated": False,
                    "api_error": "Provider returned error: maximum context length exceeded",
                }
            return _reply("recovered cleanly", cost=0.003)

    events = []
    agent = MeshAgent(llm=RecoveryLLM(), emit=events.append, session_dir=tmp_path / "s")
    assert await agent.run("task", asyncio.Event()) is True
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_rc3_p1_degenerate_and_repeated_prefix_loop_breaker_with_anthropic_guard(tmp_path):
    seen_histories = []
    rep = "Now I will inspect the exact configuration and verify the service state carefully on the target."

    class LoopLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            seen_histories.append(json.loads(json.dumps(history)))
            if self.n == 1:
                return _reply("!" * 5000, [], truncated=True)
            if self.n == 2:
                return _reply(
                    "No. " * 1024,
                    [{"id": "tu_1", "name": "bash", "arguments": {"command": "echo ok"}}],
                    anthropic_blocks=[
                        {"type": "thinking", "thinking": "plan", "signature": "sig_1"},
                        {"type": "text", "text": "No. " * 1024},
                        {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "echo ok"}},
                    ],
                )
            if self.n <= 7:
                return _reply(
                    f"{rep} step={self.n}",
                    [{"id": f"c{self.n}", "name": "bash", "arguments": {"command": f"echo {self.n}"}}],
                    google_parts=[
                        {"thought": True, "text": f"think {self.n}"},
                        {"text": f"{rep} step={self.n}"},
                        {"functionCall": {"id": f"c{self.n}", "name": "bash", "args": {"command": f"echo {self.n}"}}, "thoughtSignature": f"ts_{self.n}"},
                    ],
                )
            return _reply("final answer")

    events = []
    agent = MeshAgent(llm=LoopLLM(), emit=events.append, session_dir=tmp_path / "s")
    assert await agent.run("task", asyncio.Event()) is True
    assert not any(e["type"] == "error" for e in events)

    assert seen_histories[1][-2] == {"role": "assistant", "text": "[omitted degenerate repetitive output]"}
    assert seen_histories[1][-1] == {"role": "user", "text": LOOP_RESET_PROMPT}
    # Anthropic thinking block preserved untouched!
    assert seen_histories[2][-2]["anthropic_blocks"][0]["signature"] == "sig_1"
    assert seen_histories[2][-2]["anthropic_blocks"][1] == {"type": "text", "text": "[omitted degenerate repetitive output]"}
    # Streak 4 warns (hot KV preserved); streak 5 omits narration and keeps Gemini functionCall thoughtSignature!
    assert "repeated 4 consecutive turns" in seen_histories[6][-1]["results"][-1]["content"]
    assert seen_histories[7][-2]["text"] == "[repetitive narration omitted]"
    assert seen_histories[7][-2]["google_parts"] == [
        {"functionCall": {"id": "c7", "name": "bash", "args": {"command": "echo 7"}}, "thoughtSignature": "ts_7"},
    ]

    records = [json.loads(line) for line in agent.session_file.read_text(encoding="utf-8").splitlines()]
    assert [r["reason"] for r in records if r["type"] == "loop_break"] == [
        "degenerate_truncated",
        "degenerate_with_tools",
        "repeated_prefix_warn",
        "repeated_prefix",
    ]


async def test_rc3_p2_tools_recent_bash_clear_crlf_edit_formfeed_and_remote_awk(tmp_path, monkeypatch):
    real_exec = asyncio.create_subprocess_exec

    async def py_exec(prog, flag, code, **kwargs):
        assert prog == "bash" and flag == "-c"
        return await real_exec(sys.executable, "-u", "-c", code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)
    ex = ToolExecutor(out_dir=tmp_path / "out")

    p = tmp_path / "cfg.ini"
    p.write_bytes(b"a=1\r\nb=2\r\nc=3\r\n")
    out1, e1 = await ex.execute("bash", {"command": "print('healthy')"}, "b1")
    assert not e1 and "identical command" not in out1
    # Multi-line LF edit on CRLF file matches, preserves CRLF, and clears _recent_bash.
    ed, e_ed = await ex.execute("edit", {"path": str(p), "old_text": "a=1\nb=2", "new_text": "a=1\nb=9"}, "e1")
    assert not e_ed and "Edited" in ed
    assert p.read_bytes() == b"a=1\r\nb=9\r\nc=3\r\n"
    out2, e2 = await ex.execute("bash", {"command": "print('healthy')"}, "b2")
    assert not e2 and "identical command" not in out2

    # Formfeed line numbers match read() and edit snippet.
    ff = tmp_path / "ff.txt"
    ff.write_bytes(b"one\x0cmid\ntwo\nthree\n")
    ed_ff, e_ff = await ex.execute("edit", {"path": str(ff), "old_text": "two", "new_text": "TWO"}, "e2")
    assert not e_ff and "lines 2-2" in ed_ff and "    2 | TWO" in ed_ff

    # Remote read uses `awk ... < "$p"` and `\n`-splitting.
    scripts = []

    def fake_ssh(target, script, timeout_s=20.0):
        scripts.append(script)
        return 0, b"__MESH_TOTAL__ 2\n    1 | a\x0cb\n    2 | c\n", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    rem, e_rem = await ex.execute("read", {"path": "env=prod.conf", "host": "box"}, "r1")
    assert not e_rem and '< "$p"' in scripts[0] and "[box:env=prod.conf: lines 1-2 of 2]" in rem


def test_rc3_build_zipapp_pins_unix_create_system(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_zipapp.py"
    spec = importlib.util.spec_from_file_location("build_zipapp_rc3", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "mesh-agent-rc3"
    mod.build(out)
    with zipfile.ZipFile(out, "r") as zf:
        assert all(info.create_system == 3 for info in zf.infolist())
