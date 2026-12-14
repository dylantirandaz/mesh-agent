from __future__ import annotations

import asyncio
import json
from typing import Any

import mesh_agent.tools as tools_mod
from mesh_agent import __version__
from mesh_agent.agent import (
    BLIND_FALSIFY_OUTPUT_CAP,
    COMPACT_PROMPT,
    SUBAGENT_DEFAULT_MAX_RESUMES,
    SUBAGENT_DEFAULT_MAX_TURNS,
    SUBAGENT_DEFAULT_OUTPUT_CAP,
    SUBAGENT_MAX_RESUMES_PER_WORKER,
    SUBAGENT_RETURN_CAP,
    SUBAGENT_WORKER_DEFAULT_MAX_TURNS,
    MeshAgent,
)
from mesh_agent.llm import ProxyLLM
from mesh_agent.tools import MESH_TOOL_DEFS


def _reply(
    text: str | None,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    cost: float = 0.001,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {"input": 100, "cacheRead": 50, "output": 20, "cost": {"total": cost}},
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


# ----- 1. OpenRouter Parent Compaction KV-Cache Preservation --------------------------------


async def test_openrouter_compaction_summary_preserves_kv_prefix_effort_and_tool_results_tail(tmp_path, monkeypatch):
    # 1. ProxyLLM.complete_summary on OpenRouter keeps identical effort, identical tools, and omits tool_choice.
    sent_bodies: list[dict[str, Any]] = []

    def fake_post(self, url, headers, body):
        sent_bodies.append(body)
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "## Objective, scope, and constraints\nsummary"}}],
            "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 980}, "completion_tokens": 50},
        }

    monkeypatch.setattr(ProxyLLM, "_post", fake_post)
    or_llm = ProxyLLM(
        {"provider": "openrouter", "model": "vendor/model-v1", "baseUrl": "http://127.0.0.1:9/v1", "apiKey": "k", "effort": "high"},
        tools=MESH_TOOL_DEFS,
    )
    history = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "task"},
        {
            "role": "assistant",
            "text": "checking",
            "reasoning_details": [{"type": "reasoning.text", "text": "chain of thought"}],
            "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "echo hi"}}],
        },
        {"role": "tool_results", "results": [{"id": "c1", "name": "bash", "content": "hi", "is_error": False}]},
    ]
    orig_snapshot = json.dumps(history)
    agent = MeshAgent(llm=or_llm, emit=lambda _: None, session_dir=tmp_path / "sess")
    summary_text, err = await agent._summarize(history)
    assert err == "" and summary_text and "summary" in summary_text
    # Original view must NEVER be mutated (keeps post-compaction verbatim suffix free of COMPACT_PROMPT).
    assert json.dumps(history) == orig_snapshot

    body = sent_bodies[0]
    assert "tool_choice" not in body
    assert body.get("reasoning") == {"effort": "high"}
    assert len(body["tools"]) == len(MESH_TOOL_DEFS)
    # Tail-note delivery on final tool message (no new role="user" turn that strips reasoning_details!).
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][2]["reasoning_details"] == [{"type": "reasoning.text", "text": "chain of thought"}]
    assert COMPACT_PROMPT in body["messages"][-1]["content"]

    # 2. If OpenRouter disobeys tail-note COMPACT_PROMPT and emits tool_calls, _summarize rejects it safely -> _digest fallback.
    class DisobedientOrSummary:
        provider = "openrouter"

        async def complete_summary(self, view):
            assert view[-1]["role"] == "tool_results"
            assert COMPACT_PROMPT in view[-1]["results"][-1]["content"]
            return _reply("Let me run one more check", [{"id": "t99", "name": "bash", "arguments": {"command": "id"}}])

    a2 = MeshAgent(llm=DisobedientOrSummary(), emit=lambda _: None, session_dir=tmp_path / "s2")
    s_txt, s_err = await a2._summarize(history)
    assert s_txt is None and "tool calls" in s_err


# ----- 2. Scout-First Defaults, 8KB Caps, and 2-Resumes-Per-ID ------------------------------


async def test_v096_defaults_8kb_unclipped_handoff_and_two_resumes_per_id(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_MAX_RESUMES", raising=False)
    monkeypatch.delenv("MESH_MAX_RESUMES_PER_WORKER", raising=False)
    monkeypatch.delenv("MESH_SUBAGENT_OUTPUT_CAP", raising=False)

    assert __version__ == "0.9.6-rc2"
    assert SUBAGENT_DEFAULT_MAX_TURNS == 25
    assert SUBAGENT_WORKER_DEFAULT_MAX_TURNS == 35
    assert SUBAGENT_DEFAULT_OUTPUT_CAP == 8192
    assert BLIND_FALSIFY_OUTPUT_CAP == 8192
    assert SUBAGENT_RETURN_CAP == 8192
    assert SUBAGENT_DEFAULT_MAX_RESUMES == 4
    assert SUBAGENT_MAX_RESUMES_PER_WORKER == 2

    # 6KB scout report returns UNCLIPPED inline (no 4KB truncation!), while 10KB report spills cleanly.
    report_6k = "\n".join(f"finding {i:03d}: /srv/app/h_{i}.py line {i + 10} verified ok" for i in range(105))
    assert 5000 < len(report_6k.encode("utf-8")) < 8192
    report_10k = "\n".join(f"detail {i:03d}: /srv/big/mod_{i}.py line {i + 20} extended output" for i in range(180))
    assert len(report_10k.encode("utf-8")) > 9500

    seen_res: list[dict[str, dict[str, Any]]] = []

    class TwoResumeLLM:
        def __init__(self):
            self.n = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                def __init__(self):
                    self.calls = 0

                async def complete(self, history):
                    self.calls += 1
                    if idx == 1 and self.calls == 1:
                        return _reply(report_6k)
                    if idx == 2 and self.calls == 1:
                        return _reply(report_10k)
                    return _reply(f"sub {idx} call {self.calls} findings")

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n > 1:
                seen_res.append({r["id"]: r for r in history[-1]["results"]})
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "c1", "name": "subagent", "arguments": {"prompt": "scout 1"}},
                        {"id": "c2", "name": "subagent", "arguments": {"prompt": "scout 2"}},
                    ],
                )
            if self.n == 2:
                return _reply(None, [{"id": "r1_1", "name": "subagent", "arguments": {"resume": "s1", "prompt": "deep dive 1"}}])
            if self.n == 3:
                return _reply(None, [{"id": "r1_2", "name": "subagent", "arguments": {"resume": "s1", "prompt": "deep dive 2"}}])
            if self.n == 4:
                return _reply(
                    None,
                    [
                        {"id": "r1_3", "name": "subagent", "arguments": {"resume": "s1", "prompt": "blocked 3rd"}},
                        {"id": "r2_1", "name": "subagent", "arguments": {"resume": "s2", "prompt": "allowed on s2"}},
                    ],
                )
            return _reply("Done.")

    agent = MeshAgent(llm=TwoResumeLLM(), emit=lambda _: None, session_dir=tmp_path / "two_res")
    assert await agent.run("audit all", asyncio.Event()) is True

    # c1 (6KB) returned completely unclipped; c2 (10KB) spilled cleanly to subagent_s2.txt.
    assert "... [spilled " not in seen_res[0]["c1"]["content"]
    assert "finding 104:" in seen_res[0]["c1"]["content"]
    assert "... [spilled " in seen_res[0]["c2"]["content"]
    assert (agent.out_dir / "subagent_s2.txt").is_file()

    # s1 succeeded on BOTH resume #1 and resume #2; 3rd resume of s1 blocked cleanly (2/2), while s2 succeeded!
    assert seen_res[1]["r1_1"]["is_error"] is False and "sub 1 call 2 findings" in seen_res[1]["r1_1"]["content"]
    assert seen_res[2]["r1_2"]["is_error"] is False and "sub 1 call 3 findings" in seen_res[2]["r1_2"]["content"]
    assert seen_res[3]["r1_3"]["is_error"] is False and "per-worker resume limit (2/2)" in seen_res[3]["r1_3"]["content"]
    assert seen_res[3]["r2_1"]["is_error"] is False and "sub 2 call 2 findings" in seen_res[3]["r2_1"]["content"]


# ----- 3. files_modified Telemetry Counts Local AND Remote host= Edits/Writes ---------------


async def test_subagent_files_modified_counts_both_local_and_remote_edits(tmp_path, monkeypatch):
    def fake_ssh_run(target: str, script: str, timeout_s: float = 20.0, **kw):
        if "cat " in script:
            return 0, b"allow = yes\n", ""
        return 0, b"", ""

    monkeypatch.setattr(tools_mod, "_ssh_run", fake_ssh_run)
    local_dir = tmp_path / "svc"
    local_dir.mkdir()
    local_f = local_dir / "cfg.ini"
    local_f.write_text("k = 1\n", encoding="utf-8")

    headers: list[str] = []

    class ModCountLLM:
        def __init__(self):
            self.n = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                def __init__(self):
                    self.t = 0

                async def complete(self, history):
                    self.t += 1
                    if self.t == 1:
                        if idx == 1:
                            return _reply(
                                None,
                                [
                                    {"id": "re1", "name": "edit", "arguments": {"host": "web01", "path": "/etc/app.conf", "old_text": "allow = yes", "new_text": "allow = no"}},
                                    {"id": "rw1", "name": "write", "arguments": {"host": "web01", "path": "/etc/new.conf", "content": "strict = 1\n"}},
                                    # Failed edit must NOT be counted in files_modified.
                                    {"id": "re_bad", "name": "edit", "arguments": {"host": "web01", "path": "/etc/app.conf", "old_text": "MISSING", "new_text": "x"}},
                                ],
                            )
                        return _reply(
                            None,
                            [
                                {"id": "le1", "name": "edit", "arguments": {"path": str(local_f), "old_text": "k = 1", "new_text": "k = 2"}},
                            ],
                        )
                    return _reply("Patched cleanly.")

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "w1", "name": "subagent", "arguments": {"mode": "worker", "scope": "web01", "prompt": "patch web01"}},
                        {"id": "w2", "name": "subagent", "arguments": {"mode": "worker", "scope": str(local_dir), "prompt": "patch local"}},
                    ],
                )
            for r in history[-1]["results"]:
                headers.append(r["content"].splitlines()[0])
            return _reply("All patched.")

    agent = MeshAgent(llm=ModCountLLM(), emit=lambda _: None, session_dir=tmp_path / "mc")
    assert await agent.run("patch both", asyncio.Event()) is True
    assert any("id=s1 mode=worker status=DONE turns=2/35 files_modified=2" in h for h in headers)
    assert any("id=s2 mode=worker status=DONE turns=2/35 files_modified=1" in h for h in headers)


# ----- 4. Prompt & Schema Verification (Scout-First, Warm-Resume, Chained Exploration) ------


def test_v096_prompts_and_schema_hygiene(tmp_path):
    sub_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "subagent")
    assert "primary Wave-1 parallel discovery mode" in sub_def["description"]
    assert "default 25 for inspect, 35 for worker" in sub_def["parameters"]["properties"]["max_turns"]["description"]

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

    # Scout-first Wave-1 + central synthesis + warm-resume with cross-host clues + chained-exploration warm parent.
    assert 'mode="inspect"` scouts in Wave 1' in parent_p
    assert "correlate cross-host clues centrally" in parent_p
    assert "cross-host clues and a specific unmodified app-logic hypothesis" in parent_p
    assert "stay in the warm single-thread parent" in parent_p
    assert "never lone serial subagents" in parent_p

    # Inspect scout: read-only, 2-step, no markdown/oracle writes, records cross-host references.
    assert "write markdown audit files/oracle scripts" in inspect_p
    assert "cross-host or cross-service references" in inspect_p

    # Worker: at most one concise standalone zero-argument script, no multi-KB markdown audit reports.
    assert "at most one concise standalone zero-argument verification script" in worker_p
    assert "multi-KB markdown audit reports" in worker_p
    assert "password-reset" not in parent_p
    assert "account/credential flows" in parent_p
    assert "up to 2 resumes per id" not in sub_def["description"]


# ----- 5. v0.9.6-rc2 Red-Team Regression Tests (All 5 Fixes) --------------------------------


async def test_rc2_openrouter_summarize_retry_on_tool_calls_truncated_empty_and_p2_fixes(tmp_path, monkeypatch):
    import io
    import sys

    # 1. P1-1: ProxyLLM on OpenRouter retries ONCE with authoritative role="user" + tool_choice="none" + low effort
    #    when pass 1 returns tool_calls, truncated=True, or empty text, recovering cleanly without _digest fallback!
    history = [
        {"role": "system", "text": "sys"},
        {"role": "user", "text": "task"},
        {
            "role": "assistant",
            "text": "checking",
            "reasoning_details": [{"type": "reasoning.text", "text": "thought"}],
            "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "echo hi"}}],
        },
        {"role": "tool_results", "results": [{"id": "c1", "name": "bash", "content": "hi", "is_error": False}]},
    ]
    for mode, first_raw in (
        (
            "tool_calls",
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "Let me check notes first",
                            "tool_calls": [{"id": "tc9", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"id\"}"}}],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 490}, "completion_tokens": 20},
            },
        ),
        (
            "truncated",
            {
                "choices": [{"finish_reason": "length", "message": {"content": "partial summary..."}}],
                "usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 490}, "completion_tokens": 50},
            },
        ),
        (
            "empty",
            {
                "choices": [{"finish_reason": "stop", "message": {"content": ""}}],
                "usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 490}, "completion_tokens": 5},
            },
        ),
    ):
        sent: list[dict[str, Any]] = []

        def fake_post(self, url, headers, body, _first=first_raw, _sent=sent):
            _sent.append(body)
            if len(_sent) == 1:
                return _first
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": f"## Objective, scope, and constraints\nrecovered-{mode}"}}],
                "usage": {"prompt_tokens": 520, "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 30},
            }

        monkeypatch.setattr(ProxyLLM, "_post", fake_post)
        or_llm = ProxyLLM(
            {"provider": "openrouter", "model": "vendor/model-v1", "baseUrl": "http://127.0.0.1:9/v1", "apiKey": "k", "effort": "high"},
            tools=MESH_TOOL_DEFS,
        )
        agent = MeshAgent(llm=or_llm, emit=lambda _: None, session_dir=tmp_path / f"sum_{mode}")
        text, err = await agent._summarize(history)
        assert err == "" and text and f"recovered-{mode}" in text
        assert len(sent) == 2
        # Pass 1: hot-cache tail note on tool message, no tool_choice, full effort="high".
        assert "tool_choice" not in sent[0]
        assert sent[0].get("reasoning") == {"effort": "high"}
        assert sent[0]["messages"][-1]["role"] == "tool"
        assert COMPACT_PROMPT in sent[0]["messages"][-1]["content"]
        # Pass 2: authoritative role="user" COMPACT_PROMPT + tool_choice="none" + low effort.
        assert sent[1].get("tool_choice") == "none"
        assert sent[1].get("reasoning") == {"effort": "low"}
        assert sent[1]["messages"][-1] == {"role": "user", "content": COMPACT_PROMPT}
        records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
        assert [r.get("purpose") for r in records if r["type"] == "message"] == ["compaction", "compaction_retry"]

    # 2. P2-1: _discover_oracles skips non-worker sub_N/oracles while preserving worker sub_N/oracles.
    a_orc = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "orc_filter")
    inspect_sub = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "orc_filter", depth=1, subagent_id="s1", subagent_mode="inspect")
    worker_sub = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "orc_filter", depth=1, subagent_id="s2", subagent_mode="worker", subagent_scope="web01")
    a_orc._resumable_subagents["s1"] = inspect_sub
    a_orc._resumable_subagents["s2"] = worker_sub
    o_inspect = a_orc.out_dir / "sub_1" / "oracles" / "probe.py"
    o_worker = a_orc.out_dir / "sub_2" / "oracles" / "check.py"
    o_inspect.parent.mkdir(parents=True, exist_ok=True)
    o_worker.parent.mkdir(parents=True, exist_ok=True)
    o_inspect.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    o_worker.write_text("print('ok')\n", encoding="utf-8")
    found = a_orc._discover_oracles(executable_only=True)
    assert str(o_worker) in found and str(o_inspect) not in found

    # 3. P2-2: maxResumes=0 strips BOTH "(or resume a previous one)" AND ", 20 for resume" from max_turns description.
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg_no_res.json"
    cfg.write_text(json.dumps({"provider": "openai", "model": "m", "baseUrl": "http://127.0.0.1:9", "apiKey": "k", "maxResumes": 0}))
    captured_tools: list[list[dict[str, Any]]] = []

    def fake_llm_init(self, cfg_obj, tools, **kw):
        captured_tools.append(tools)
        self.provider = cfg_obj["provider"]
        self.model = cfg_obj["model"]

    async def fake_run(self, prompt, stop_event, *, max_turns=None):
        return True

    monkeypatch.setattr(sys, "stdin", io.StringIO("hi"))
    monkeypatch.setattr(ProxyLLM, "__init__", fake_llm_init)
    monkeypatch.setattr(MeshAgent, "run", fake_run)
    assert await cli.amain(["--config", str(cfg)]) == 0
    sub_schema = next(t for t in captured_tools[0] if t["name"] == "subagent")
    assert "resume" not in sub_schema["parameters"]["properties"]
    assert "resume" not in sub_schema["description"].lower()
    assert "resume" not in sub_schema["parameters"]["properties"]["max_turns"]["description"].lower()

