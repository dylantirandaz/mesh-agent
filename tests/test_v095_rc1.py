from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

import mesh_agent.agent as agent_mod
import mesh_agent.tools as tools_mod
from mesh_agent import __version__
from mesh_agent.agent import (
    BLIND_FALSIFY_OUTPUT_CAP,
    RAW_MARKUP_MAX_RECOVERIES,
    SUBAGENT_DEFAULT_MAX_TURNS,
    SUBAGENT_DEFAULT_OUTPUT_CAP,
    SUBAGENT_NOTES_TAIL_CHARS,
    SUBAGENT_RETURN_CAP,
    SUBAGENT_WRAPUP_PROMPT,
    MeshAgent,
    _is_clean_blind_verdict,
)
from mesh_agent.llm import ProxyLLM
from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor, _REMOTE_SYNTAX_MARKER, _purify_bash_output


def _reply(text: str | None, tool_calls: list[dict[str, Any]] | None = None, *, cost: float = 0.001, **extra: Any) -> dict[str, Any]:
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {"input": 100, "cacheRead": 50, "output": 20, "cost": {"total": cost}},
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


# ----- 1. OpenRouter KV-Cache Fix (No tool_choice="none" + Tail-Note Wrap-Up) ---------------


async def test_openrouter_omits_tool_choice_none_and_wrapup_uses_tail_note(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")

    seen_calls: list[tuple[Any, list[dict[str, Any]]]] = []

    class OpenRouterMockLLM:
        provider = "openrouter"

        def __init__(self):
            self.parent_n = 0

        def fork_subagent(self, tools):
            class Sub:
                provider = "openrouter"

                def __init__(self):
                    self.n = 0

                async def complete(self, history, *, tool_choice=None):
                    self.n += 1
                    seen_calls.append((tool_choice, json.loads(json.dumps(history))))
                    if self.n <= 2:
                        return _reply(None, [{"id": f"r{self.n}", "name": "read", "arguments": {"path": str(target), "offset": self.n}}])
                    # Compliant wrap-up turn (3rd call): no tool calls, zero KV-cache bust!
                    return _reply("Summary: app.py inspected.")

            return Sub()

        async def complete(self, history):
            self.parent_n += 1
            if self.parent_n == 1:
                return _reply(None, [{"id": "s1", "name": "subagent", "arguments": {"prompt": "check app.py", "max_turns": 2}}])
            return _reply("Done.")

    agent = MeshAgent(llm=OpenRouterMockLLM(), emit=lambda _: None, session_dir=tmp_path / "sess")
    assert await agent.run("inspect", asyncio.Event()) is True

    # OpenRouter never sends tool_choice="none" on wrap-up (preserves KV prefix cache).
    assert [tc for tc, _ in seen_calls] == [None, None, None]
    wrap_hist = seen_calls[2][1]
    assert wrap_hist[-1]["role"] == "tool_results"
    assert SUBAGENT_WRAPUP_PROMPT in wrap_hist[-1]["results"][-1]["content"]
    # No extra role="user" turn appended after tool_results (preserves accumulated reasoning).
    assert [m["role"] for m in wrap_hist] == ["system", "user", "assistant", "tool_results", "assistant", "tool_results"]


async def test_wrapup_falls_back_to_user_turn_when_last_not_tool_results(tmp_path):
    seen_hist: list[list[dict[str, Any]]] = []

    class DirectWrapLLM:
        provider = "openai"

        async def complete(self, history, *, tool_choice=None):
            seen_hist.append(json.loads(json.dumps(history)))
            return _reply("Wrapped cleanly.")

    sub = MeshAgent(llm=DirectWrapLLM(), emit=lambda _: None, session_dir=tmp_path / "sess", depth=1, subagent_id="s1")
    hist = [{"role": "system", "text": "s"}, {"role": "user", "text": "u"}]
    assert await sub._wrapup_subagent(hist, asyncio.Event(), 2) is True
    assert seen_hist[0][-1] == {"role": "user", "text": SUBAGENT_WRAPUP_PROMPT}
    assert hist[-1]["role"] == "assistant" and hist[-1]["text"] == "Wrapped cleanly."


# ----- 2. Bash Output Purification, Tail-Biased Spilling, and Blocking Telemetry ------------


def test_purify_bash_output_ansi_cr_and_repeat_folding():
    raw = (
        "\x1b[32mStarting\x1b[0m\n"
        "10%\r50%\r100% done\r\n"
        "same line\nsame line\nsame line\n"
        "dup\ndup\ndup\ndup\ndup\n"
        "tail\n"
    )
    cleaned = _purify_bash_output(raw)
    lines = cleaned.splitlines()
    assert lines == [
        "Starting",
        "100% done",
        "same line",
        "same line",
        "same line",
        "dup",
        "[repeated 5 times]",
        "tail",
    ]


def test_spill_tail_biased_on_nonzero_and_foreground_blocking_notes(tmp_path):
    tools = ToolExecutor(out_dir=tmp_path / "out", output_cap=4096)
    big = "\n".join(f"line-{i:04d}: " + ("x" * 60) for i in range(200))

    ok_out, ok_err = tools._format_bash_output(
        command="echo ok",
        dup_key="echo ok",
        raw_bytes=big.encode(),
        raw_text=big,
        rc=0,
        timed_out=False,
        to_s=120,
        elapsed=1.0,
        tag="ok_spill",
    )
    fail_out, fail_err = tools._format_bash_output(
        command="false",
        dup_key="false",
        raw_bytes=big.encode(),
        raw_text=big,
        rc=1,
        timed_out=False,
        to_s=120,
        elapsed=1.0,
        tag="fail_spill",
    )
    assert ok_err is False and fail_err is False
    ok_head, ok_tail = ok_out.split("... [spilled ", 1)
    fail_head, fail_tail = fail_out.split("... [spilled ", 1)
    # Non-zero exit uses 35%/65% head/tail split vs 50%/50% on exit 0.
    assert len(fail_head) < len(ok_head)
    assert len(fail_tail) > len(ok_tail)

    # Foreground blocking >= 45s triggers note even with stdout.
    slow_out, _ = tools._format_bash_output(
        command="run_scan",
        dup_key="run_scan",
        raw_bytes=b"some output\n",
        raw_text="some output\n",
        rc=0,
        timed_out=False,
        to_s=120,
        elapsed=50.0,
        tag="slow",
    )
    assert "blocked foreground for 50.0s" in slow_out

    # Sleep >= 15s triggers note even with stdout.
    sleep_out, _ = tools._format_bash_output(
        command="sleep 20 && echo done",
        dup_key="sleep 20",
        raw_bytes=b"done\n",
        raw_text="done\n",
        rc=0,
        timed_out=False,
        to_s=120,
        elapsed=20.0,
        tag="sleep",
    )
    assert "blocked foreground for 20.0s with sleep" in sleep_out


# ----- 3. Unchanged Local Read Dedup & Invalidation -----------------------------------------


async def test_local_read_dedup_and_invalidation(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text('marker = "... [spilled "\nval = 1\n', encoding="utf-8")

    tools = ToolExecutor(out_dir=tmp_path / "out", output_cap=8192)
    tools.set_turn(1)
    out1, err1 = await tools.execute("read", {"path": str(f)}, "t1")
    assert not err1 and "val = 1" in out1

    # Same range on later turn returns 1-line dedup stub (even though content contains "... [spilled ").
    tools.set_turn(3)
    out2, err2 = await tools.execute("read", {"path": str(f)}, "t3")
    assert not err2
    assert out2 == f"[{f}: lines 1-200 unchanged since turn 1; still in context]"

    # Different offset/limit still returns full content.
    out_off, err_off = await tools.execute("read", {"path": str(f), "offset": 2, "limit": 50}, "t3b")
    assert not err_off and "val = 1" in out_off

    # External disk change invalidates automatically via SHA-256 mismatch.
    f.write_text('marker = "... [spilled "\nval = 2\n', encoding="utf-8")
    tools.set_turn(4)
    out3, err3 = await tools.execute("read", {"path": str(f)}, "t4")
    assert not err3 and "val = 2" in out3

    # Edit invalidates cached read.
    tools.set_turn(5)
    _, e_err = await tools.execute("edit", {"path": str(f), "old_text": "val = 2", "new_text": "val = 3"}, "t5e")
    assert not e_err
    out4, err4 = await tools.execute("read", {"path": str(f)}, "t5r")
    assert not err4 and "val = 3" in out4

    # Compaction clears in-context read cache.
    tools.clear_in_context_reads()
    tools.set_turn(6)
    out5, err5 = await tools.execute("read", {"path": str(f)}, "t6")
    assert not err5 and "val = 3" in out5

    # Spilled reads are NEVER cached.
    big = tmp_path / "big.txt"
    big.write_text("\n".join(f"row-{i:04d} " + ("z" * 80) for i in range(120)) + "\n", encoding="utf-8")
    small_tools = ToolExecutor(out_dir=tmp_path / "out_small", output_cap=4096)
    small_tools.set_turn(1)
    s1, _ = await small_tools.execute("read", {"path": str(big), "offset": 1, "limit": 120}, "b1")
    assert "... [spilled " in s1
    small_tools.set_turn(2)
    s2, _ = await small_tools.execute("read", {"path": str(big), "offset": 1, "limit": 120}, "b2")
    assert "unchanged since turn" not in s2 and "... [spilled " in s2


# ----- 4. Subagent <=4KB Return Cap, Default 15/6KB, Per-Worker Resume Cap & P2 Nits -------


async def test_subagent_return_cap_per_worker_resume_cap_and_p2_nits(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_MAX_RESUMES_PER_WORKER", raising=False)
    assert SUBAGENT_DEFAULT_MAX_TURNS == 35
    assert SUBAGENT_DEFAULT_OUTPUT_CAP == 8192
    assert BLIND_FALSIFY_OUTPUT_CAP == 8192
    assert SUBAGENT_RETURN_CAP == 10240
    assert SUBAGENT_NOTES_TAIL_CHARS == 2000

    # P2 nit: "no regression" must not be misflagged as a conflict.
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\nNo regression found in smoke checks.") is True
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\nFound regression on login route.") is False

    # P2 nit: maxResumes=0 cleanly strips "(or resume a previous one)" from subagent tool description.
    import io
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg.json"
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
    sub_def = next(t for t in captured_tools[0] if t["name"] == "subagent")
    assert "resume" not in sub_def["parameters"]["properties"]
    assert "(or resume a previous one)" not in sub_def["description"]

    # Subagent return cap (<=10KB + spill file) and per-worker resume limit (explicit 1/1 for s1, while s2 can still resume).
    monkeypatch.undo()
    big_report = "\n".join(f"finding {i}: path=/srv/mod_{i}/handler.py detail={i * 19:x} verified" for i in range(220))
    assert len(big_report.encode("utf-8")) > 11_000
    seen_parent_results: list[dict[str, dict[str, Any]]] = []

    class CapResumeLLM:
        def __init__(self):
            self.n = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                async def complete(self, history):
                    return _reply(big_report if idx == 1 else f"short report {idx}")

            return Sub()

        async def complete(self, history):
            self.n += 1
            if self.n > 1:
                seen_parent_results.append({r["id"]: r for r in history[-1]["results"]})
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "c1", "name": "subagent", "arguments": {"prompt": "audit 1"}},
                        {"id": "c2", "name": "subagent", "arguments": {"prompt": "audit 2"}},
                    ],
                )
            if self.n == 2:
                return _reply(None, [{"id": "r1", "name": "subagent", "arguments": {"resume": "s1", "prompt": "more 1"}}])
            if self.n == 3:
                return _reply(
                    None,
                    [
                        {"id": "r1_again", "name": "subagent", "arguments": {"resume": "s1", "prompt": "too many"}},
                        {"id": "r2", "name": "subagent", "arguments": {"resume": "s2", "prompt": "more 2"}},
                    ],
                )
            return _reply("all done")

    agent = MeshAgent(
        llm=CapResumeLLM(),
        emit=lambda _: None,
        session_dir=tmp_path / "cap_sess",
        max_resumes=4,
        max_resumes_per_worker=1,
    )
    assert await agent.run("check services", asyncio.Event()) is True

    # c1 was capped and spilled to out_dir/subagent_s1.txt; r1 spilled to out_dir/subagent_s1_r1.txt.
    c1_content = seen_parent_results[0]["c1"]["content"]
    assert "... [spilled " in c1_content
    assert (agent.out_dir / "subagent_s1.txt").is_file()
    body_c1 = c1_content.split("\n", 1)[1].rsplit("\n\n[subagent ", 1)[0]
    assert len(body_c1.encode("utf-8")) <= SUBAGENT_RETURN_CAP

    assert (agent.out_dir / "subagent_s1_r1.txt").is_file()
    # Second resume of s1 blocked cleanly (non-error) while s2 resume succeeded!
    r1_again = seen_parent_results[2]["r1_again"]
    r2 = seen_parent_results[2]["r2"]
    assert r1_again["is_error"] is False and "per-worker resume limit (1/1)" in r1_again["content"]
    assert r2["is_error"] is False and "short report 2" in r2["content"]


# ----- 5. Zero-LLM-Cost Mechanical Oracle Replay & Unverified-Edit Bounce -------------------


async def test_mechanical_oracle_replay_pass_fail_bounce_and_cap(tmp_path):
    # Case 1: Failing oracle bounces with output; fixing file makes oracle pass at 0 extra turns!
    flag = tmp_path / "state.txt"
    flag.write_text("bad\n", encoding="utf-8")
    seen_histories: list[list[dict[str, Any]]] = []

    class OracleLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            seen_histories.append(json.loads(json.dumps(history)))
            if self.n == 1:
                # Write an executable Python oracle + non-script .txt file (ignored) under $MESH_OUT_DIR/oracles/.
                oracle_py = str(agent.out_dir / "oracles" / "check_state.py")
                note_txt = str(agent.out_dir / "oracles" / "README.txt")
                script = (
                    "import pathlib, sys\n"
                    f"val = pathlib.Path({str(flag)!r}).read_text().strip()\n"
                    "if val != 'good':\n"
                    "    print(f'FAIL: expected good, got {val}')\n"
                    "    sys.exit(2)\n"
                    "print('OK')\n"
                )
                return _reply(
                    None,
                    [
                        {"id": "w1", "name": "write", "arguments": {"path": oracle_py, "content": script}},
                        {"id": "w2", "name": "write", "arguments": {"path": note_txt, "content": "ignore me"}},
                    ],
                )
            if self.n == 2:
                return _reply("Done first try.")
            if self.n == 3:
                return _reply(None, [{"id": "e1", "name": "edit", "arguments": {"path": str(flag), "old_text": "bad", "new_text": "good"}}])
            return _reply("Fixed and verified.")

    llm = OracleLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "o1", max_subagents=0)
    assert await agent.run("verify state", asyncio.Event()) is True
    assert llm.n == 4
    # Turn 3 received the failing oracle stdout + exit code 2.
    assert "FAIL: expected good, got bad" in seen_histories[2][-1]["text"]
    assert "exit code 2" in seen_histories[2][-1]["text"]
    # Turn 4 passed oracle replay -> satisfied unverified-edit check too with 0 extra turns!
    records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    oracles_ev = [r for r in records if r["type"] == "oracle_replay"]
    assert [(r["status"], r["count"]) for r in oracles_ev] == [("failed", 1), ("passed", 1)]

    # Case 2: Persistent failure stops after ORACLE_MAX_BOUNCES=1 (no infinite loop).
    class AlwaysFailOracleLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                bad_py = str(agent2.out_dir / "oracles" / "always_fail.py")
                return _reply(None, [{"id": "w1", "name": "write", "arguments": {"path": bad_py, "content": "import sys; print('boom'); sys.exit(1)\n"}}])
            return _reply(f"attempt {self.n}")

    llm2 = AlwaysFailOracleLLM()
    agent2 = MeshAgent(llm=llm2, emit=lambda _: None, session_dir=tmp_path / "o2", max_subagents=0)
    assert await agent2.run("run", asyncio.Event()) is True
    assert llm2.n == 3  # turn 1 write, turn 2 bounce #1, turn 3 exits cleanly


async def test_unverified_edit_bounce_and_internal_path_exclusion(tmp_path):
    target = tmp_path / "cfg.ini"
    target.write_text("debug = true\n", encoding="utf-8")

    # 1. Modifying target file without bash/terminal bounces ONCE.
    bounces: list[str] = []

    class UnverifiedLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "true", "new_text": "false"}}])
            if self.n == 2:
                return _reply("All done without checking.")
            bounces.append(history[-1]["text"])
            return _reply("Checked and done.")

    llm = UnverifiedLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "u1", max_subagents=0)
    assert await agent.run("disable debug", asyncio.Event()) is True
    assert llm.n == 3
    assert len(bounces) == 1 and "without running a verification command afterward" in bounces[0]

    # 2. Updating session_dir/notes.md alone does NOT trigger unverified-edit bounce.
    class NotesOnlyLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "w1", "name": "write", "arguments": {"path": str(agent2.session_dir / "notes.md"), "content": "done\n"}}])
            return _reply("Finished.")

    llm2 = NotesOnlyLLM()
    agent2 = MeshAgent(llm=llm2, emit=lambda _: None, session_dir=tmp_path / "u2", max_subagents=0)
    assert await agent2.run("take notes", asyncio.Event()) is True
    assert llm2.n == 2


# ----- 6. Remote Inline Syntax Parity in _write_remote --------------------------------------


def test_remote_inline_syntax_parity_and_revert_skip(tmp_path, monkeypatch):
    captured_scripts: list[str] = []

    def fake_ssh_run(target: str, script: str, timeout_s: float = 20.0, **kw):
        captured_scripts.append(script)
        if "cat " in script:
            return 0, b"<?php echo 'ok';\n", ""
        if _REMOTE_SYNTAX_MARKER in script:
            return 0, f"{_REMOTE_SYNTAX_MARKER}PHP Parse error: syntax error on line 1\n".encode(), ""
        return 0, b"", ""

    monkeypatch.setattr(tools_mod, "_ssh_run", fake_ssh_run)
    tools = ToolExecutor(out_dir=tmp_path / "out")

    # Remote write on .php includes inline php -l with timeout probe, leading-dash guard, and exit 0.
    msg, is_err = tools._exec_write_sync("/srv/new.php", "<?php echo (;", "web01")
    assert is_err is False
    assert "[syntax warning (.php): PHP Parse error: syntax error on line 1]" in msg
    assert len(captured_scripts) == 1  # Zero extra SSH round-trips!
    assert "timeout 2 true >/dev/null 2>&1" in captured_scripts[0]
    assert 'case "$p" in -*) _cp="./$p";; *) _cp="$p";; esac' in captured_scripts[0]
    assert captured_scripts[0].rstrip().endswith("exit 0")

    # Remote edit on .php also attaches syntax hint; revert=True skips syntax check.
    captured_scripts.clear()
    msg_e, err_e = tools._exec_edit_sync("/srv/edit.php", [("ok", "broken(")], "web01")
    assert err_e is False and "[syntax warning (.php):" in msg_e
    captured_scripts.clear()
    msg_r, err_r = tools._exec_revert_sync("/srv/edit.php", "web01")
    assert err_r is False and "Reverted" in msg_r
    assert _REMOTE_SYNTAX_MARKER not in captured_scripts[0]


# ----- 7. Raw DSML/XML Tool-Markup Recovery -------------------------------------------------


async def test_raw_dsml_and_xml_tool_markup_recovery_capped(tmp_path):
    seen_users: list[str] = []

    class MarkupLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n > 1:
                seen_users.append(history[-1]["text"])
            if self.n == 1:
                return _reply("<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\"></｜DSML｜function_calls>")
            if self.n == 2:
                return _reply("<function_calls><invoke name=\"read\"></invoke></function_calls>")
            if self.n == 3:
                return _reply("<invoke name=\"bash\">still raw</invoke>")
            return _reply("unreachable")

    llm = MarkupLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "m1", max_subagents=0)
    assert await agent.run("inspect", asyncio.Event()) is True
    # Recovers at most RAW_MARKUP_MAX_RECOVERIES=2 times, then exits cleanly on turn 3.
    assert llm.n == RAW_MARKUP_MAX_RECOVERIES + 1
    assert len(seen_users) == RAW_MARKUP_MAX_RECOVERIES
    assert all("structured tool API" in u for u in seen_users)


# ----- 8. Stagnation Nudges, Wall-Clock Budget, Early-Yield, and Compaction Header ----------


async def test_stagnation_nudges_time_budget_early_yield_and_runtime_header(tmp_path, monkeypatch):
    # 1. Depth-0 edit churn (>=4 SEPARATE turns on same file), fail streak (>=4), novelty stretch, and time budget.
    clock = [1000.0]
    monkeypatch.setattr(agent_mod, "_monotonic", lambda: clock[0])
    f = tmp_path / "churn.txt"
    f.write_text("v0\n", encoding="utf-8")

    notes_seen: list[str] = []

    class TelemetryLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n > 1 and history[-1].get("role") == "tool_results":
                notes_seen.append(history[-1]["results"][-1]["content"])
            if self.n <= 4:
                return _reply(
                    None,
                    [{"id": f"e{self.n}", "name": "edit", "arguments": {"path": str(f), "old_text": f"v{self.n - 1}", "new_text": f"v{self.n}"}}],
                )
            if self.n == 5:
                # Advance clock past 50% of 600s budget (300s) and verify edit with bash.
                clock[0] += 320.0
                return _reply(None, [{"id": "b1", "name": "bash", "arguments": {"command": "echo ok"}}])
            if self.n == 6:
                # Advance past 80% of 600s budget (480s).
                clock[0] += 180.0
                return _reply(None, [{"id": "b2", "name": "bash", "arguments": {"command": "echo ok2"}}])
            return _reply("Done.")

    agent = MeshAgent(
        llm=TelemetryLLM(),
        emit=lambda _: None,
        session_dir=tmp_path / "t1",
        max_subagents=0,
        time_budget_s=600.0,
    )
    assert await agent.run("work", asyncio.Event()) is True
    assert any("edited" in n and "4 times in the last 10 turns" in n for n in notes_seen)
    assert sum("[time checkpoint: 50% of 600s" in n for n in notes_seen) == 1
    assert sum("[time checkpoint: 80% of 600s" in n for n in notes_seen) == 1

    # 2. Depth-1 early-yield hint after 5 consecutive failing turns.
    sub_notes: list[str] = []

    class FailStreakSubLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n > 1 and history[-1].get("role") == "tool_results":
                sub_notes.append(history[-1]["results"][-1]["content"])
            if self.n <= 5:
                return _reply(None, [{"id": f"r{self.n}", "name": "read", "arguments": {"path": str(tmp_path / "missing.txt")}}])
            return _reply("Yielding findings.")

    sub = MeshAgent(llm=FailStreakSubLLM(), emit=lambda _: None, session_dir=tmp_path / "t2", depth=1, subagent_id="s1")
    assert await sub.run("check", asyncio.Event(), max_turns=10) is True
    assert any("5 consecutive failing turns; pivot approach or yield" in n for n in sub_notes)

    # 3. Runtime state header lists resumable subagents, oracles, and notes.md staleness.
    hdr_agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "hdr")
    hdr_agent.turn = 12
    hdr_agent._notes_last_mod_turn = 7
    (hdr_agent.session_dir / "notes.md").write_text("key finding = abc\n", encoding="utf-8")
    oracle_dir = hdr_agent.out_dir / "oracles"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    (oracle_dir / "smoke.py").write_text("print('ok')\n", encoding="utf-8")
    fake_sub = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "hdr", depth=1, subagent_id="s1", subagent_mode="worker", subagent_scope="web01")
    fake_sub._hit_turn_cap = True
    hdr_agent._resumable_subagents["s1"] = fake_sub

    hdr = hdr_agent._runtime_state_header()
    assert "- Resumable subagents: s1 (worker, TURN_CAP_REACHED)" in hdr
    assert "- Reusable oracles ($MESH_OUT_DIR/oracles/):" in hdr and "smoke.py" in hdr
    assert "last modified 5 turns ago" in hdr


def test_v095_version_schema_and_prompt_hygiene(tmp_path):
    assert __version__ == "0.9.9-rc1"
    sub_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "subagent")
    assert "Calls block synchronously until completion" in sub_def["description"]
    assert "already-exhausted surfaces to skip" in sub_def["description"]
    assert "default 35 for inspect/worker" in sub_def["parameters"]["properties"]["max_turns"]["description"]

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
    inspect_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "i",
        depth=1,
        subagent_id="s2",
    ).system_prompt()

    assert "calls block synchronously until completion" in parent_p
    assert "Step 1 (first 1-3 turns):" in worker_p
    assert "cross-service authentication still work end-to-end" in worker_p
    assert "<= 25 lines" in worker_p and "Step 1 (first 1-3 turns):" in inspect_p


async def test_worker_oracle_replay_timeout_and_fail_streak_novelty_nudges(tmp_path, monkeypatch):
    # 1. Worker subagent replays its own oracle script and timeout kills cleanly.
    monkeypatch.setattr(agent_mod, "ORACLE_REPLAY_TIMEOUT_S", 0.3)
    worker = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "w_sess",
        depth=1,
        subagent_id="s1",
        subagent_mode="worker",
        subagent_scope=str(tmp_path),
    )
    odir = worker.out_dir / "oracles"
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "slow.py").write_text("import time; time.sleep(5)\n", encoding="utf-8")
    ran, failures = await worker._run_oracle_replay(asyncio.Event())
    assert ran == 1 and len(failures) == 1 and "timed out" in failures[0][2]

    # 2. Depth-0 fail streak (>=4 nonzero bash turns) and zero-novelty stretch (>=15m & >=25 turns).
    clock = [2000.0]
    monkeypatch.setattr(agent_mod, "_monotonic", lambda: clock[0])
    a = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "stag", max_subagents=0)
    a._last_stagnation_turn = -100
    a._last_novelty_mono = clock[0]
    a._last_novelty_turn = 0
    fail_notes: list[str] = []
    for t in range(1, 5):
        a.turn = t
        notes: list[str] = []
        a._update_runtime_telemetry(
            [{"id": f"b{t}", "name": "bash", "arguments": {"command": "false"}}],
            [{"id": f"b{t}", "name": "bash", "content": "[exit code 1]", "is_error": False}],
            0,
            notes,
        )
        fail_notes.extend(notes)
    assert any("4 consecutive turns had only failing commands/tools" in n for n in fail_notes)

    # Advance past cooldown (10 turns), novelty turns (>=25), and novelty time (>=900s).
    clock[0] += 960.0
    a.turn = 30
    a._consec_fail_turns = 0
    nov_notes: list[str] = []
    a._update_runtime_telemetry(
        [{"id": "b30", "name": "bash", "arguments": {"command": "echo hi"}}],
        [{"id": "b30", "name": "bash", "content": "hi", "is_error": False}],
        0,
        nov_notes,
    )
    assert any("no new files or hosts touched in 16m / 30 turns" in n for n in nov_notes)


async def test_append_only_prefix_below_threshold_and_parent_12kb_bash_cap(tmp_path):
    # 1. Parent bash ingress cap is 12KB (while read retains 16KB and depth-1 stays 6KB), with ANSI/\r/repeat purification.
    parent_tools = ToolExecutor(out_dir=tmp_path / "out_p", output_cap=16384)
    sub_tools = ToolExecutor(out_dir=tmp_path / "out_s", output_cap=6144)
    # 14KB payload: > 12KB parent bash cap, < 16KB parent read cap!
    payload_14k = "\n".join(f"row-{i:04d} " + ("a" * 60) for i in range(200))
    assert 12288 < len(payload_14k.encode("utf-8")) < 16384

    bash_out, bash_err = parent_tools._format_bash_output(
        command="dump",
        dup_key="dump",
        raw_bytes=payload_14k.encode("utf-8"),
        raw_text=payload_14k,
        rc=1,
        timed_out=False,
        to_s=120,
        elapsed=0.5,
        tag="p_bash",
    )
    assert bash_err is False
    assert "... [spilled " in bash_out
    assert len(bash_out.encode("utf-8")) <= 12288
    assert (parent_tools.out_dir / "p_bash.log").is_file()
    head_p, tail_p = bash_out.split("... [spilled ", 1)
    assert len(tail_p) > len(head_p)  # 35%/65% tail-biased split on non-zero exit

    # Read still allows 14KB without spilling under parent 16KB output_cap.
    big_file = tmp_path / "f14k.txt"
    big_file.write_text(payload_14k + "\n", encoding="utf-8")
    read_out, read_err = await parent_tools.execute("read", {"path": str(big_file), "offset": 1, "limit": 200}, "p_read")
    assert read_err is False and "... [spilled " not in read_out

    # Depth-1 subagent bash stays capped at 6KB (6144).
    sub_out, _ = sub_tools._format_bash_output(
        command="dump",
        dup_key="dump",
        raw_bytes=payload_14k.encode("utf-8"),
        raw_text=payload_14k,
        rc=0,
        timed_out=False,
        to_s=120,
        elapsed=0.5,
        tag="s_bash",
    )
    assert "... [spilled " in sub_out
    assert len(sub_out.encode("utf-8")) <= 6144

    # 2. Multi-turn parent run below compact_threshold_tok NEVER mutates earlier message bytes (strictly append-only).
    f = tmp_path / "data.txt"
    f.write_text("\n".join(f"line {i}: " + ("v" * 80) for i in range(60)) + "\n", encoding="utf-8")
    seen_histories: list[list[dict[str, Any]]] = []

    class AppendOnlyLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            seen_histories.append(json.loads(json.dumps(history)))
            if self.n <= 8:
                # Report 80% of 100k threshold (80_000 < 100_000) across 8 turns with large tool outputs.
                return {
                    "text": None,
                    "reasoning": None,
                    "tool_calls": [{"id": f"r{self.n}", "name": "read", "arguments": {"path": str(f), "offset": self.n, "limit": 50}}],
                    "usage": {"input": 1000, "cacheRead": 79_000, "output": 30, "cost": {"total": 0.001}},
                    "stop_reason": "tool_use",
                    "truncated": False,
                }
            return _reply("Done cleanly.")

    agent = MeshAgent(
        llm=AppendOnlyLLM(),
        emit=lambda _: None,
        compact_threshold_tok=100_000,
        session_dir=tmp_path / "ao_sess",
        max_subagents=0,
    )
    assert await agent.run("inspect", asyncio.Event()) is True
    assert len(seen_histories) == 9
    for idx in range(1, len(seen_histories)):
        prev = seen_histories[idx - 1]
        cur = seen_histories[idx]
        assert len(cur) > len(prev)
        assert cur[: len(prev)] == prev, f"Prefix mutated between turn {idx} and {idx + 1}!"


# ----- 9. v0.9.5-rc2 Red-Team Regression Tests (All 8 Fixes) --------------------------------


async def test_rc2_openrouter_disobedient_summary_and_wrapup_fallback(tmp_path):
    # 1. _summarize rejects tool_calls + transitional narration so compaction falls back to _digest safely.
    class DisobedientSummaryLLM:
        provider = "openrouter"

        async def complete_summary(self, history):
            return _reply("Let me check notes.md first.", [{"id": "t1", "name": "read", "arguments": {"path": "notes.md"}}])

    a = MeshAgent(llm=DisobedientSummaryLLM(), emit=lambda _: None, session_dir=tmp_path / "s_sum")
    text, err = await a._summarize([{"role": "system", "text": "s"}, {"role": "user", "text": "u"}])
    assert text is None and "tool calls" in err

    # 2. _wrapup_subagent on OpenRouter retries ONCE with tool_choice="none" ONLY when tool_calls are emitted.
    f = tmp_path / "svc.py"
    f.write_text("ok = True\n", encoding="utf-8")
    wrap_tcs: list[Any] = []

    class DisobedientWrapLLM:
        provider = "openrouter"

        def __init__(self):
            self.n = 0

        async def complete(self, history, *, tool_choice=None):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(f)}}])
            wrap_tcs.append(tool_choice)
            if len(wrap_tcs) == 1:
                return _reply("Let me run one more check:", [{"id": "bad", "name": "read", "arguments": {"path": str(f)}}])
            return _reply("Real evidence-backed wrap-up summary.")

    sub = MeshAgent(llm=DisobedientWrapLLM(), emit=lambda _: None, session_dir=tmp_path / "s_wrap", depth=1, subagent_id="s1")
    assert await sub.run("audit svc.py", asyncio.Event(), max_turns=1) is True
    assert wrap_tcs == [None, "none"]
    assert sub._last_text == "Real evidence-backed wrap-up summary."


async def test_rc2_purify_preserves_blank_and_closing_lines_and_lossless_spill(tmp_path):
    # Blank lines, Ruby/JS/HTML/sh closing delimiters must NEVER fold into [repeated N times].
    code_out = (
        "\n\n\n\n"
        "      end\n      end\n      end\n      end\n"
        "    }\n    }\n    }\n    }\n"
        "  </div>\n  </div>\n  </div>\n  </div>\n"
        "  fi\n  fi\n  fi\n  fi\n"
        "noisy\nnoisy\nnoisy\nnoisy\n"
    )
    purified = _purify_bash_output(code_out)
    assert purified.count("      end") == 4
    assert purified.count("    }") == 4
    assert purified.count("  </div>") == 4
    assert purified.count("  fi") == 4
    assert "noisy\n[repeated 4 times]" in purified
    assert "\n[repeated 4 times]" not in purified.split("noisy", 1)[0]

    # Spilled bash log file stores unfolded _strip_ansi(raw_text) losslessly while inline stays purified.
    tools = ToolExecutor(out_dir=tmp_path / "out_lossless", output_cap=4096)
    repeated_block = "\n".join(f"\x1b[31mdup_line\x1b[0m" for _ in range(10))
    big_raw = repeated_block + "\n" + "\n".join(f"item-{i:04d} " + ("q" * 70) for i in range(120))
    inline, _ = tools._format_bash_output(
        command="scan",
        dup_key="scan",
        raw_bytes=big_raw.encode("utf-8"),
        raw_text=big_raw,
        rc=0,
        timed_out=False,
        to_s=120,
        elapsed=0.2,
        tag="lossless",
    )
    assert "[repeated 10 times]" in inline
    spilled_disk = (tools.out_dir / "lossless.log").read_text(encoding="utf-8")
    assert "\x1b[" not in spilled_disk
    assert "[repeated 10 times]" not in spilled_disk
    assert spilled_disk.count("dup_line") == 10


async def test_rc2_oracle_owner_env_pycache_skip_and_worker_passed_skip(tmp_path):
    agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "orc_env", max_subagents=4)
    # Create non-script clutter (__pycache__/*.pyc + 25 .json files) that must NOT starve real scripts!
    p_oracles = agent.out_dir / "oracles"
    (p_oracles / "__pycache__").mkdir(parents=True, exist_ok=True)
    (p_oracles / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\x00\x00")
    for i in range(25):
        (p_oracles / f"junk_{i:02d}.json").write_text("{}", encoding="utf-8")

    # Worker oracle under sub_1/oracles checks that MESH_OUT_DIR and TMPDIR point to sub_1!
    sub1_dir = agent.out_dir / "sub_1"
    w_oracles = sub1_dir / "oracles"
    w_oracles.mkdir(parents=True, exist_ok=True)
    worker_script = w_oracles / "check_env.py"
    worker_script.write_text(
        "import os, sys\n"
        f"want = os.path.realpath({str(sub1_dir)!r})\n"
        "assert os.path.realpath(os.environ['MESH_OUT_DIR']) == want, os.environ['MESH_OUT_DIR']\n"
        "assert os.path.realpath(os.environ['TMPDIR']) == want, os.environ['TMPDIR']\n"
        "print('ENV_OK')\n",
        encoding="utf-8",
    )

    found = agent._discover_oracles(executable_only=True)
    assert found == [str(worker_script)]
    ran, failures = await agent._run_oracle_replay(asyncio.Event())
    assert ran == 1 and failures == []

    # When worker already passed and parent _mod_epoch is unchanged, parent skips redundant worker replay.
    agent._worker_oracle_passed[str(w_oracles.resolve())] = agent.tools._mod_epoch
    ran_skip, failures_skip = await agent._run_oracle_replay(asyncio.Event())
    assert ran_skip == 0 and failures_skip == []

    # Once parent modifies a file (_mod_epoch advances), worker oracle is replayed again!
    agent.tools._mod_epoch += 1
    ran_again, failures_again = await agent._run_oracle_replay(asyncio.Event())
    assert ran_again == 1 and failures_again == []


async def test_rc2_same_turn_bash_and_edit_still_bounces_plus_p2_fixes(tmp_path, monkeypatch):
    # 1. P1 #4: same-turn [bash, edit] must STILL trigger the depth-0 unverified-edit bounce!
    target = tmp_path / "svc.py"
    target.write_text("x = 1\n", encoding="utf-8")
    bounces: list[str] = []

    class SameTurnBatchLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "b1", "name": "bash", "arguments": {"command": "echo pre"}},
                        {"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "x = 1", "new_text": "x = 2"}},
                    ],
                )
            if self.n == 2:
                return _reply("Done without post-edit check.")
            bounces.append(history[-1]["text"])
            return _reply("Verified after bounce.")

    llm = SameTurnBatchLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "st1", max_subagents=0)
    assert await agent.run("update svc.py", asyncio.Event()) is True
    assert llm.n == 3 and len(bounces) == 1 and "without running a verification command afterward" in bounces[0]

    # 2. P2 #5: prose mentioning <function_calls> or inline backticks must NOT trigger markup recovery.
    assert MeshAgent._has_raw_tool_markup("The parser checks <function_calls> blocks in logs.") is False
    assert MeshAgent._has_raw_tool_markup('Avoid raw `<invoke name="bash"></invoke>` strings.') is False
    assert MeshAgent._has_raw_tool_markup('<｜DSML｜invoke name="bash">') is True
    assert MeshAgent._has_raw_tool_markup('<function_calls>\n<invoke name="read"></invoke>\n</function_calls>') is True

    # 3. P2 #6: MESH_MAX_RESUMES_PER_WORKER=0 blocks resuming any worker (not treated as unlimited).
    a0 = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "mr0", max_resumes=4, max_resumes_per_worker=0)
    dummy_sub = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "mr0", depth=1, subagent_id="s1")
    a0._resumable_subagents["s1"] = dummy_sub
    msg0, err0 = await a0._run_subagent({"resume": "s1", "prompt": "continue"}, asyncio.Event())
    assert err0 is False and "per-worker resume limit (0/0)" in msg0

    # 4. P2 #7: resume() clears in-context reads when popping a dangling assistant tool_calls turn.
    class SimpleResumeLLM:
        async def complete(self, history):
            return _reply("Resumed cleanly.")

    sub_r = MeshAgent(llm=SimpleResumeLLM(), emit=lambda _: None, session_dir=tmp_path / "sr1", depth=1, subagent_id="s1")
    sub_r.tools._in_context_reads[(target.resolve(), 1, 200)] = (b"digest", 1)
    sub_r._last_history = [
        {"role": "system", "text": "s"},
        {"role": "user", "text": "u"},
        {"role": "assistant", "text": "", "tool_calls": [{"id": "d1", "name": "read", "arguments": {"path": str(target)}}]},
    ]
    assert await sub_r.resume("keep going", asyncio.Event(), max_turns=2) is True
    assert sub_r.tools._in_context_reads == {}

    # 5. P2 #8: CLI config keys maxResumesPerWorker & timeBudgetS wired and validated.
    import io
    from mesh_agent import __main__ as cli

    cfg = tmp_path / "cfg_rc2.json"
    cfg.write_text(
        json.dumps(
            {
                "provider": "openai",
                "model": "m",
                "baseUrl": "http://127.0.0.1:9",
                "apiKey": "k",
                "maxResumesPerWorker": 2,
                "timeBudgetS": 1800,
            }
        ),
        encoding="utf-8",
    )
    created: list[MeshAgent] = []
    real_init = MeshAgent.__init__

    def spy_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created.append(self)

    async def fake_run(self, prompt, stop_event, *, max_turns=None):
        return True

    monkeypatch.setattr(sys, "stdin", io.StringIO("hello"))
    monkeypatch.setattr(MeshAgent, "__init__", spy_init)
    monkeypatch.setattr(MeshAgent, "run", fake_run)
    assert await cli.amain(["--config", str(cfg)]) == 0
    assert created[0].max_resumes_per_worker == 2
    assert created[0]._time_budget_s == 1800.0



