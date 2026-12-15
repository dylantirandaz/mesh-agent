from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import mesh_agent.agent as agent_mod
from mesh_agent import __version__
from mesh_agent.agent import (
    STAGNATION_NOVELTY_TURNS,
    SUBAGENT_DEFAULT_MAX_TURNS,
    SUBAGENT_RETURN_CAP,
    MeshAgent,
)
from mesh_agent.tools import MESH_TOOL_DEFS, ToolExecutor, _check_long_sleep_guard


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


# ----- 1. Long Foreground Sleep Guard (Positive Blocks & Zero False Positives) --------------


@pytest.mark.parametrize(
    "cmd",
    [
        "sleep 260; cat /tmp/monitor.log",
        "sleep 120 && echo done",
        "sleep 3m",
        "sleep 2h",
        "sleep 1d",
        "sleep 90.5",
        "sleep 60 60",
        "sleep infinity",
        "sleep inf",
        "bash -c 'sleep 200'",
        "ssh web01 'sleep 180'",
        "echo $(sleep 120)",
        "while true; do sleep 120; done",
        "if true; then sleep 120; fi",
        "sleep 120; echo ok &",
        "nohup sleep 120",
        "env FOO=1 /bin/sleep 150",
        "(sleep 120; echo done)",
        "{ sleep 120; echo done; }",
        "sleep +120",
        "sleep 1e3",
        "timeout 300 sleep 300",
        "timeout 0 sleep 300",
        "case x in *) sleep 120 ;; esac",
        "sleep 120; (echo done) &",
    ],
)
def test_long_sleep_guard_blocks_foreground_sleeps_over_90s(cmd):
    err = _check_long_sleep_guard(cmd)
    assert err is not None and "blocked foreground sleep" in err and "allow_long_sleep=true" in err


@pytest.mark.parametrize(
    "cmd",
    [
        "sleep 90",
        "sleep 30",
        "sleep 1m",
        "sleep 0.5",
        "sleep 260 >/tmp/m.log 2>&1 &",
        "sleep 120 && echo done &",
        "(sleep 120; echo done) >/tmp/m.log 2>&1 &",
        "{ sleep 120; echo done; } >/tmp/m.log 2>&1 &",
        "while true; do sleep 120; done >/tmp/m.log 2>&1 &",
        "if test -f /x; then sleep 120; fi &",
        "nohup sh -c 'sleep 200; echo ok' >/tmp/x 2>&1 &",
        "bash -c 'sleep 200 &'",
        "ssh web01 'sleep 200 &'",
        'echo "sleep 300"',
        "grep 'sleep 200' monitor.sh",
        "# sleep 300\necho ok",
        "cat <<'EOF'\nsleep 300\nEOF",
        "python3 -c 'import time; time.sleep(0.01)'",
        "echo $(sleep 120) &",
        "(sleep 120 &)",
        "sleep 120 && (echo done) &",
        "sleep 120 && { echo done; } &",
        "sleep 120 | (cat >/tmp/x) &",
        "sleep 120 && while false; do echo x; done &",
        "case x in *) sleep 120 ;; esac &",
        "timeout 5 sleep 300",
        "timeout 10s sleep infinity",
        "timeout -k 2 15 sleep 200",
        "timeout 10 bash -c 'sleep 300'",
        "sudo timeout 10 sleep 300",
    ],
)
def test_long_sleep_guard_allows_short_backgrounded_and_non_command_sleeps(cmd):
    assert _check_long_sleep_guard(cmd) is None


async def test_bash_allow_long_sleep_flag_and_validation(tmp_path, monkeypatch):
    import mesh_agent.tools as tools_mod

    tools = ToolExecutor(out_dir=tmp_path / "out")

    # Blocked by default with is_error=True.
    out, err = await tools.execute("bash", {"command": "sleep 200"}, "t1")
    assert err is True and "blocked foreground sleep (200s)" in out

    # Non-boolean allow_long_sleep rejected cleanly.
    out_bad, err_bad = await tools.execute("bash", {"command": "echo ok", "allow_long_sleep": "yes"}, "t2")
    assert err_bad is True and "allow_long_sleep must be a boolean" in out_bad

    # Explicit allow_long_sleep=True bypasses guard for an actual sleep > 90s command.
    seen_cmds: list[str] = []
    monkeypatch.setattr(tools_mod, "_ssh_run", lambda target, script, timeout_s=20.0, **kw: (seen_cmds.append(script), (0, b"slept\n", ""))[1])
    out_ok, err_ok = await tools.execute("bash", {"command": "sleep 200", "host": "web01", "allow_long_sleep": True}, "t3")
    assert err_ok is False and "slept" in out_ok and seen_cmds == ["sleep 200"]

    # JSON null for optional allow_pid1 / allow_long_sleep normalizes cleanly to False (no error).
    out_null, err_null = await tools.execute(
        "bash",
        {"command": "echo hi", "host": "web01", "allow_pid1": None, "allow_long_sleep": None},
        "t4",
    )
    assert err_null is False and "slept" in out_null


# ----- 2. Stagnation Observability (runtime_note) & notes.md Decoupling ---------------------


async def test_stagnation_ignores_notes_md_triggers_at_10_turns_and_logs_runtime_note(tmp_path, monkeypatch):
    clock = [5000.0]
    monkeypatch.setattr(agent_mod, "_monotonic", lambda: clock[0])

    assert STAGNATION_NOVELTY_TURNS == 10
    seen_tool_tail: list[str] = []

    class StagnatingLLM:
        def __init__(self):
            self.n = 0

        async def complete(self, history):
            self.n += 1
            if self.n > 1 and history[-1].get("role") == "tool_results":
                seen_tool_tail.append(history[-1]["results"][-1]["content"])
            if self.n <= 10:
                # Advance wall clock past 15m (900s) and 50% of 1800s budget while repeatedly editing notes.md!
                clock[0] += 100.0
                if self.n in (3, 6, 9):
                    return _reply(
                        None,
                        [{"id": f"w{self.n}", "name": "write", "arguments": {"path": str(agent.session_dir / "notes.md"), "content": f"note {self.n}\n"}}],
                    )
                return _reply(None, [{"id": f"b{self.n}", "name": "bash", "arguments": {"command": f"echo probe_{self.n}"}}])
            return _reply("Done.")

    events: list[dict[str, Any]] = []
    agent = MeshAgent(
        llm=StagnatingLLM(),
        emit=events.append,
        session_dir=tmp_path / "stag_sess",
        max_subagents=0,
        time_budget_s=1800.0,
    )
    assert await agent.run("investigate", asyncio.Event()) is True

    # Passive notes.md writes must NOT reset the stagnation novelty clock: triggers at turn 10 (>=15m & >=10 turns)!
    # With max_subagents=0, must NOT recommend scouts; and resetting _last_novelty_mono prevents spamming!
    assert any("no new files or hosts touched in" in t and "parameterized test script" in t for t in seen_tool_tail)
    assert not any("fresh-context scouts" in t for t in seen_tool_tail)
    assert any("[time checkpoint: 50% of 1800s" in t for t in seen_tool_tail)

    # Verify firing resets _last_novelty_mono / _last_novelty_turn so another call 10 turns later (with <15m elapsed) does NOT spam!
    clock[0] += 300.0  # only 5m elapsed since turn 10 reset
    agent.turn = 25
    notes_no_spam: list[str] = []
    agent._update_runtime_telemetry(
        [{"id": "b25", "name": "bash", "arguments": {"command": "echo ok"}}],
        [{"id": "b25", "name": "bash", "content": "ok", "is_error": False}],
        0,
        notes_no_spam,
    )
    assert not any("no new files or hosts touched" in n for n in notes_no_spam)

    # Every runtime tail_note is persisted to session.jsonl as type="runtime_note" (zero noisy stdout events).
    records = [json.loads(ln) for ln in agent.session_file.read_text(encoding="utf-8").splitlines()]
    rn_records = [r for r in records if r["type"] == "runtime_note"]
    assert len(rn_records) >= 2
    all_logged_notes = [n for r in rn_records for n in r["notes"]]
    assert any("parameterized test script" in n and "dead-end assumptions" in n for n in all_logged_notes)
    assert any("[time checkpoint: 50% of 1800s" in n for n in all_logged_notes)
    assert not any(e["type"] == "runtime_note" for e in events)


# ----- 3. Prompt Compression (<=3600 chars), 10KB Return Cap, 35-Turn Inspect Default -------


async def test_v097_constants_10kb_return_cap_and_compressed_prompts(tmp_path):
    assert __version__ == "0.9.9-rc2"
    assert SUBAGENT_DEFAULT_MAX_TURNS == 35
    assert SUBAGENT_RETURN_CAP == 10240

    # Parent prompt stays compact (<= 3700 chars canonical; <= 3950 chars with long Windows temp paths).
    p_std = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s").system_prompt()
    assert len(p_std) <= 3950
    # Verify with canonical /var/log/agent/sessions path too (without long Windows pytest temp prefix).
    a_len = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s")
    a_len.session_dir = Path("/var/log/agent/sessions")
    a_len.out_dir = Path("/var/log/agent/sessions/outputs")
    assert len(a_len.system_prompt()) <= 3700

    # Verify all new general SWE/seceng principles are present in parent, inspect, and worker prompts (textbook phrasing).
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

    assert "Raise `timeout_s` for long builds/tests" in p_std
    assert "never spend resumes on passive verification" in p_std
    assert "enumerate unauthenticated or public entrypoints in source" in p_std
    assert "object-level authorization" in p_std
    assert "both upstream input/parser validation and downstream wrappers, configs, or permissions" in p_std
    assert "negative malformed-input check" in p_std
    assert "tighten unsafe default or preconfigured settings whenever normal operation is preserved" in p_std
    assert "compact parameterized test scripts over manual ad-hoc retries" in p_std

    assert "batch 3-5 independent read/inspect commands per turn" in inspect_p
    assert "When finished, reply without a tool call concisely (<= 25 lines, no essays)" in inspect_p
    assert "batch 3-5 independent read/check calls per turn" in worker_p
    assert "When finished, reply without a tool call concisely (<= 25 lines)" in worker_p

    # Bash schema exposes allow_long_sleep boolean; subagent description matches 35 turns.
    bash_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "bash")
    assert bash_def["parameters"]["properties"]["allow_long_sleep"]["type"] == "boolean"
    sub_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "subagent")
    assert "35 turns" in sub_def["description"] and "25 turns" not in sub_def["description"]

    # 9KB scout report stays UNCLIPPED inline under 10KB SUBAGENT_RETURN_CAP, while 12KB report spills cleanly.
    report_9k = "\n".join(f"finding {i:03d}: /srv/app/handler_{i}.py line {i + 5} detail ok" for i in range(170))
    assert 8500 < len(report_9k.encode("utf-8")) < 10240
    report_12k = "\n".join(f"finding {i:03d}: /srv/app/handler_{i}.py line {i + 5} detail ok" for i in range(220))
    assert len(report_12k.encode("utf-8")) > 11_500

    cap_agent = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "cap10")
    assert cap_agent._cap_subagent_return(report_9k, "s1") == report_9k
    capped_12k = cap_agent._cap_subagent_return(report_12k, "s2")
    assert "... [spilled " in capped_12k
    assert len(capped_12k.encode("utf-8")) <= SUBAGENT_RETURN_CAP
    assert (cap_agent.out_dir / "subagent_s2.txt").is_file()
