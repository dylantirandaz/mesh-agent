"""Comprehensive tests for v0.9.4: batch local-edit integration, search pruning,
opt-in blind verification & verdict parsing, PID-1 container-safe guard, structured subagent status,
and warm-KV-cache resume with separate bounded budget.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

from mesh_agent import __main__ as cli, __version__
from mesh_agent.agent import (
    BLIND_CLEAN_TOKEN,
    SUBAGENT_DEFAULT_MAX_RESUMES,
    SUBAGENT_RESUME_TURNS,
    MeshAgent,
    _is_clean_blind_verdict,
)
from mesh_agent.tools import (
    MESH_TOOL_DEFS,
    SUBAGENT_ALLOWED_TOOLS,
    SUBAGENT_WORKER_ALLOWED_TOOLS,
    ToolExecutor,
    _check_pid1_guard,
)


def _reply(text=None, tool_calls=None, *, cost=0.002, **extra):
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {"input": 100, "cacheRead": 0, "output": 20, "cost": {"total": cost}},
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


# ----- 1. Batch local-edit + inline syntax hint + edit(revert=True) + scope fence -----------


async def test_batch_local_edits_syntax_hint_and_revert_keep_localfiles_in_sync(tmp_path):
    target = tmp_path / "app.py"
    orig = "a = 1\nb = 2\n"
    target.write_text(orig, encoding="utf-8")

    seen_results: list[list[dict]] = []

    class BatchRevertLLM:
        def __init__(self):
            self.turn = 0

        async def complete(self, history):
            self.turn += 1
            if self.turn == 1:
                # Two independent same-turn edits where the second breaks Python syntax.
                return _reply(
                    None,
                    [
                        {"id": "e1", "name": "edit", "arguments": {"path": str(target), "old_text": "a = 1", "new_text": "a = 10"}},
                        {"id": "e2", "name": "edit", "arguments": {"path": str(target), "old_text": "b = 2", "new_text": "b = (2 +"}},
                    ],
                )
            seen_results.append(history[-1]["results"])
            if self.turn == 2:
                # Revert + read in the same turn: revert runs first, read sees original bytes.
                return _reply(
                    None,
                    [
                        {"id": "rev", "name": "edit", "arguments": {"path": str(target), "revert": True}},
                        {"id": "rd", "name": "read", "arguments": {"path": str(target)}},
                    ],
                )
            if self.turn == 3:
                # Subsequent edit after revert MUST succeed cleanly (LocalFiles._seen updated by revert!).
                return _reply(
                    None,
                    [{"id": "e3", "name": "edit", "arguments": {"path": str(target), "old_text": "a = 1", "new_text": "a = 42"}}],
                )
            return _reply("all done")

    agent = MeshAgent(
        llm=BatchRevertLLM(),
        emit=lambda _: None,
        session_dir=tmp_path / "sessions",
        allowed_tools={"read", "edit", "write"},
        max_subagents=0,
    )
    assert await agent.run("Batch edit and revert", asyncio.Event()) is True

    # Turn 1: batched into 1 atomic save; e1 carries snippet + syntax warning; e2 gets concise header only.
    t1 = {r["id"]: r for r in seen_results[0]}
    assert t1["e1"]["is_error"] is False
    assert "2 edits" in t1["e1"]["content"]
    assert "[syntax warning (.py):" in t1["e1"]["content"]
    assert t1["e2"]["is_error"] is False
    assert "\n" not in t1["e2"]["content"]

    # Turn 2: revert restored original content and same-turn read observed the reverted lines.
    t2 = {r["id"]: r for r in seen_results[1]}
    assert t2["rev"]["is_error"] is False and "Reverted" in t2["rev"]["content"]
    assert t2["rd"]["is_error"] is False and "a = 1" in t2["rd"]["content"] and "b = 2" in t2["rd"]["content"]

    # Turn 3: post-revert edit succeeded without stale-file conflict.
    t3 = {r["id"]: r for r in seen_results[2]}
    assert t3["e3"]["is_error"] is False
    assert target.read_text(encoding="utf-8") == "a = 42\nb = 2\n"


async def test_same_turn_edit_and_revert_conflict_rejected_and_scope_fenced_batch(tmp_path):
    svc_a = tmp_path / "svc_a"
    svc_b = tmp_path / "svc_b"
    svc_a.mkdir()
    svc_b.mkdir()
    fa = svc_a / "a.txt"
    fb = svc_b / "b.txt"
    fa.write_text("x = 1\ny = 2\n", encoding="utf-8")
    fb.write_text("p = 1\nq = 2\n", encoding="utf-8")

    # 1. Same-turn edit + revert on same file fails atomically with no changes applied.
    class ConflictLLM:
        def __init__(self):
            self.n = 0
            self.res = None

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(None, [{"id": "e0", "name": "edit", "arguments": {"path": str(fa), "old_text": "x = 1", "new_text": "x = 2"}}])
            if self.n == 2:
                return _reply(
                    None,
                    [
                        {"id": "e1", "name": "edit", "arguments": {"path": str(fa), "old_text": "y = 2", "new_text": "y = 3"}},
                        {"id": "rv", "name": "edit", "arguments": {"path": str(fa), "revert": True}},
                    ],
                )
            self.res = {r["id"]: r for r in history[-1]["results"]}
            return _reply("done")

    llm = ConflictLLM()
    agent = MeshAgent(
        llm=llm,
        emit=lambda _: None,
        session_dir=tmp_path / "s1",
        allowed_tools={"read", "edit", "write"},
        max_subagents=0,
    )
    assert await agent.run("conflict", asyncio.Event()) is True
    assert llm.res["e1"]["is_error"] is True and llm.res["rv"]["is_error"] is True
    assert fa.read_text(encoding="utf-8") == "x = 2\ny = 2\n"

    # 2. Worker scope fence blocks out-of-scope same-turn batch edits cleanly.
    class OutOfScopeBatchLLM:
        def __init__(self):
            self.n = 0
            self.res = None

        async def complete(self, history):
            self.n += 1
            if self.n == 1:
                return _reply(
                    None,
                    [
                        {"id": "b1", "name": "edit", "arguments": {"path": str(fb), "old_text": "p = 1", "new_text": "p = 9"}},
                        {"id": "b2", "name": "edit", "arguments": {"path": str(fb), "old_text": "q = 2", "new_text": "q = 9"}},
                    ],
                )
            self.res = {r["id"]: r for r in history[-1]["results"]}
            return _reply("done")

    llm2 = OutOfScopeBatchLLM()
    worker = MeshAgent(
        llm=llm2,
        emit=lambda _: None,
        session_dir=tmp_path / "s2",
        depth=1,
        subagent_id="s1",
        allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS,
        subagent_mode="worker",
        subagent_scope=str(svc_a),
    )
    assert await worker.run("edit outside", asyncio.Event()) is True
    assert llm2.res["b1"]["is_error"] is True and "outside worker scope" in llm2.res["b1"]["content"]
    assert fb.read_text(encoding="utf-8") == "p = 1\nq = 2\n"


# ----- 2. Dead-weight pruning + clean blind verdict parser ----------------------------------


def test_clean_blind_verdict_matches_first_or_last_non_empty_line_safely():
    # First non-empty line matches (including markdown fences and bullet prefixes).
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\n\nVerified checks:\n- check 1 passed\n- check 2 passed") is True
    assert _is_clean_blind_verdict("\n  `NO_REPRODUCIBLE_GAP`\n\nAll endpoints healthy.") is True
    assert _is_clean_blind_verdict("Verdict: NO_REPRODUCIBLE_GAP\nDetails: tested auth and routes.") is True
    assert _is_clean_blind_verdict("## NO_REPRODUCIBLE_GAP\nChecked everything.") is True
    assert _is_clean_blind_verdict("```\nNO_REPRODUCIBLE_GAP\n```") is True
    assert _is_clean_blind_verdict("- NO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\nCouldn't reproduce any bypass") is True
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\nCannot reproduce any gap") is True
    # Last non-empty line still matches.
    assert _is_clean_blind_verdict("Checked all endpoints.\nNO_REPRODUCIBLE_GAP") is True
    assert _is_clean_blind_verdict("Summary of checks.\nFinal Verdict: `NO_REPRODUCIBLE_GAP`.") is True
    # Negations and multi-line contradiction/failure proofs are rejected.
    assert _is_clean_blind_verdict("NOT NO_REPRODUCIBLE_GAP\nFound bug in app.py:10") is False
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\nis not accurate; found bypass at app.py:12") is False
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\n**Cannot** confirm fix") is False
    assert _is_clean_blind_verdict("NO_REPRODUCIBLE_GAP\n\nHowever, app.py:42 returned 200") is False
    assert _is_clean_blind_verdict("1. auth.py:88 - REPRODUCED FAILING BYPASS\n2. health.py:12\nStatus: NO_REPRODUCIBLE_GAP") is False
    assert _is_clean_blind_verdict("Cannot return\nNO_REPRODUCIBLE_GAP") is False
    assert _is_clean_blind_verdict("Reproduced failure in app.py:42") is False


# ----- 3. Floor fix: Container-safe PID-1 pre-execution guard (local & host=) ---------------


@pytest.mark.parametrize(
    "cmd",
    [
        "kill 1",
        "kill 01",
        "kill +1",
        "kill -9 1",
        "kill -KILL 1",
        "kill -SIGKILL 1",
        "kill -TERM 1",
        "kill -15 1",
        "kill -s TERM 1",
        "kill -s 9 1",
        "kill --signal=KILL 1",
        "kill --signal 9 1",
        "kill -- 1",
        "kill -9 -1",
        "kill -TERM -1",
        "kill -- -1",
        "kill -9 -1 1",
        "kill 123 1",
        "/bin/kill -9 1",
        "busybox kill 1",
        "doas kill 1",
        "doas -u root kill -9 1",
        "runuser -u root -- kill 1",
        'runuser -u root -c "kill 1"',
        "sudo kill 1",
        "sudo -u root kill -TERM 1",
        "env FOO=1 kill 1",
        "FOO=bar kill 1",
        "cd /app && kill 1",
        "true; kill -9 1",
        "if true; then kill 1; fi",
        "echo $(kill 1)",
        'echo "$(kill -9 1)"',
        'bash -c "kill -9 1"',
        'sh -c "kill 1"',
        'ssh web01 "kill 1"',
        "ssh web01 -- kill 1",
        'ssh -o StrictHostKeyChecking=no root@web01 "kill -9 1"',
        'pkill -f "service -F"',
        'pkill -9 -f "sshd -D"',
        'pkill -ef "app --foreground"',
        'pkill -f "supervisord --nodaemon"',
        'pkill -f "httpd -DFOREGROUND"',
        'pkill -f "httpd -D FOREGROUND"',
        "pkill -f \"nginx -g 'daemon off;'\"",
        "pkill --full 'daemon -F'",
        'ssh mail "pkill -f \'daemon -F\'"',
    ],
)
def test_pid1_guard_blocks_terminating_pid1_and_foreground_pkill(cmd):
    err = _check_pid1_guard(cmd)
    assert err is not None, f"Expected guard to block: {cmd!r}"
    assert "blocked" in err.lower() and "allow_pid1=true" in err


@pytest.mark.parametrize(
    "cmd",
    [
        "kill -HUP 1",
        "kill -hup 1",
        "kill -SIGHUP 1",
        "kill -1 1",
        "kill -1 1234",
        "kill -HUP -1",
        "kill -0 1",
        "kill -USR1 1",
        "kill -SIGUSR1 1",
        "kill -USR2 1",
        "kill -s HUP 1",
        "kill -n 1 1",
        "kill --signal=HUP 1",
        "kill --signal 1 1",
        "kill -l 1",
        "kill -L",
        "kill 1234",
        "kill -9 1234",
        "kill -9 101",
        "kill -9 123 1>/dev/null",
        "kill -9 123 2>&1",
        "kill %1",
        "pkill worker",
        "pkill -9 worker",
        "pkill -f worker",
        "pkill -f my-Directory-app",
        "pkill -f my-File-svc",
        "pkill -F /var/run/app.pid",
        "pkill -f 'tail -F /var/log/syslog'",
        "pkill -f 'ssh -N -D 1080 user@host'",
        "pkill -f 'ssh -F /tmp/cfg host'",
        "pkill -f 'curl -F file=@a.txt http://x'",
        "pkill -f 'awk -F: {print $1}'",
        "pkill -f 'grep -F needle'",
        "pkill -HUP -f \"nginx -g 'daemon off;'\"",
        'pkill -HUP -f "daemon -F"',
        'pkill -1 -f "sshd -D"',
        'pkill --signal=HUP -f "app --foreground"',
        'pkill -USR1 -f "supervisord --nodaemon"',
        'echo "kill 1"',
        "echo '$(kill 1)'",
        "printf '%s\\n' 'pkill -f \"daemon -F\"'",
        "grep 'kill -9 1' /var/log/syslog",
        "python3 -c 'print(\"kill 1\")'",
        "# kill -9 1\necho ok",
        "cat <<'EOF'\nkill -9 1\npkill -f 'daemon -F'\nEOF",
        "command -v kill",
        'bash script.sh -c "kill 1"',
        'ssh web01 "kill -HUP 1"',
        'ssh web01 "echo \'kill 1\'"',
    ],
)
def test_pid1_guard_allows_safe_reloads_normal_pids_and_strings(cmd):
    err = _check_pid1_guard(cmd)
    assert err is None, f"Unexpected false positive on {cmd!r}: {err}"


async def test_pid1_guard_enforced_in_local_and_host_bash_with_allow_pid1_override(tmp_path, monkeypatch):
    ssh_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "mesh_agent.tools._ssh_run",
        lambda target, script, timeout_s=20.0, **kw: (ssh_calls.append((target, script)) or (0, b"ran\n", "")),
    )
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # Blocked locally without spawning any subprocess (commands counter NOT incremented).
    out_l, err_l = await ex.execute("bash", {"command": "kill -9 1"}, "b1")
    assert err_l is True and "allow_pid1=true" in out_l
    assert ex._bash_commands == 0

    # Blocked on host= without invoking SSH.
    out_r, err_r = await ex.execute("bash", {"command": "pkill -f 'daemon -F'", "host": "web01"}, "b2")
    assert err_r is True and "allow_pid1=true" in out_r
    assert ssh_calls == []

    # Invalid non-bool allow_pid1 rejected cleanly.
    out_bad, err_bad = await ex.execute("bash", {"command": "echo hi", "allow_pid1": "yes"}, "b3")
    assert err_bad is True and "boolean" in out_bad

    # Explicit allow_pid1=True overrides cleanly on host=.
    out_ok, err_ok = await ex.execute(
        "bash", {"command": "kill -9 1", "host": "web01", "allow_pid1": True}, "b4"
    )
    assert err_ok is False and "ran" in out_ok
    assert ssh_calls == [("web01", "kill -9 1")]
    assert ex._bash_commands == 1


# ----- 4. Ceiling fix: structured status header + warm resume + separate budget -------------


async def test_subagent_status_header_warm_resume_after_8of8_budget_and_task_alias(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_MAX_RESUMES", raising=False)

    monkeypatch.setattr(
        "mesh_agent.tools._ssh_run",
        lambda target, script, timeout_s=25.0, **kw: (0, b"port=80\n", "") if 'cat "$p"' in script else (0, b"ok\n", ""),
    )

    svc1 = tmp_path / "svc1"
    svc1.mkdir()
    f1 = svc1 / "app.py"
    f1.write_text("v = 1\n", encoding="utf-8")

    # Track forked LLM objects so we prove resume reuses the EXACT same sub_llm & warm history!
    forked_subs: list[object] = []

    class WarmResumeLLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_idx = 0
            self.parent_results: list[dict] = []

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                def __init__(self):
                    self.idx = idx
                    self.calls = 0
                    self.histories: list[list[dict]] = []

                async def complete(self, history, *, tool_choice=None):
                    self.calls += 1
                    self.histories.append(json.loads(json.dumps(history)))
                    if self.idx == 1:
                        # Worker s1 hits max_turns=2 with 0 files_modified -> TURN_CAP_REACHED!
                        if self.calls <= 2:
                            return _reply(None, [{"id": f"r{self.calls}", "name": "read", "arguments": {"path": str(f1)}}])
                        if tool_choice == "none":
                            return _reply("Wrapped up at turn cap; inspected app.py but not edited yet.")
                        # Resumed call #1 on warm KV cache!
                        if self.calls == 4:
                            return _reply(
                                None,
                                [
                                    {"id": "ed1", "name": "edit", "arguments": {"path": str(f1), "old_text": "v = 1", "new_text": "v = 2"}},
                                    {"id": "b1", "name": "bash", "arguments": {"command": "id", "host": "web01"}},
                                ],
                            )
                        return _reply("Resumed worker patched app.py and verified.")
                    if self.idx == 2:
                        # Remote worker s2 edits remote host file + runs remote bash -> DONE with files_modified=1 commands=1!
                        if self.calls == 1:
                            return _reply(
                                None,
                                [
                                    {"id": "re1", "name": "edit", "arguments": {"path": "/etc/app.conf", "old_text": "port=80", "new_text": "port=443", "host": "web02"}},
                                    {"id": "rb1", "name": "bash", "arguments": {"command": "id", "host": "web02"}},
                                ],
                            )
                        return _reply("Patched web02:/etc/app.conf.")
                    # Remaining fresh subagents finish quickly.
                    return _reply(f"Sub {self.idx} done.")

            sub_llm = Sub()
            forked_subs.append(sub_llm)
            return sub_llm

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                # Exhaust ALL 8/8 fresh subagent slots (s1 is local worker hitting max_turns=2, s2 is remote worker).
                return _reply(
                    None,
                    [
                        {"id": "p1", "name": "subagent", "arguments": {"mode": "worker", "scope": str(svc1), "prompt": "Audit svc1", "max_turns": 2}},
                        {"id": "p2", "name": "subagent", "arguments": {"mode": "worker", "scope": "web02", "prompt": "Audit web02"}},
                        *[
                            {"id": f"p{i}", "name": "subagent", "arguments": {"prompt": f"Inspect item {i}"}}
                            for i in range(3, 9)
                        ],
                    ],
                )
            self.parent_results.append({r["id"]: r for r in history[-1]["results"]})
            if self.parent_turn == 2:
                # Fresh 9th call hits fresh budget (8/8), while warm resume of s1 (using task= alias!) succeeds!
                return _reply(
                    None,
                    [
                        {"id": "extra_fresh", "name": "subagent", "arguments": {"prompt": "9th fresh"}},
                        {"id": "res1", "name": "subagent", "arguments": {"resume": "s1", "task": "Now patch v = 1 to v = 2 in app.py"}},
                    ],
                )
            return _reply("Parent complete.")

    llm = WarmResumeLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert agent.max_subagents == 8 and agent.max_resumes == SUBAGENT_DEFAULT_MAX_RESUMES == 4
    assert await agent.run("Full multi-host task", asyncio.Event()) is True

    # Turn 1 results: s1 hit TURN_CAP_REACHED (2/2, files_modified=0), s2 DONE (2/25, files_modified=1, commands=1).
    t1 = llm.parent_results[0]
    assert t1["p1"]["is_error"] is False
    assert t1["p1"]["content"].startswith("[subagent id=s1 mode=worker status=TURN_CAP_REACHED turns=2/2 files_modified=0 commands=0]\n")
    assert t1["p2"]["is_error"] is False
    assert t1["p2"]["content"].startswith("[subagent id=s2 mode=worker status=DONE turns=2/25 files_modified=1 commands=1]\n")

    # Turn 2 results: 9th fresh hit fresh budget; warm resume of s1 succeeded with +20 turns -> turns=4/22, files_modified=1!
    t2 = llm.parent_results[1]
    assert t2["extra_fresh"]["is_error"] is False
    assert "Subagent budget reached (8/8 used in this run)" in t2["extra_fresh"]["content"]
    assert "resume(s) available" in t2["extra_fresh"]["content"]

    assert t2["res1"]["is_error"] is False
    # Note: bash(host="web01") inside svc1 local worker was scope-blocked so commands=0, while edit(f1) succeeded -> files_modified=1!
    assert t2["res1"]["content"].startswith(
        f"[subagent id=s1 mode=worker status=DONE turns=4/{2 + SUBAGENT_RESUME_TURNS} files_modified=1 commands=0]\n"
    )
    assert "[subagent resume 1/4 used; fresh 8/8]" in t2["res1"]["content"]
    assert f1.read_text(encoding="utf-8") == "v = 2\n"

    # Proof of warm KV-cache reuse: s1 was NEVER re-forked (still 8 total forks) and received its prior history + resume banner!
    assert len(forked_subs) == 8
    s1_llm = forked_subs[0]
    assert len(s1_llm.histories) == 5  # 2 initial + 1 wrapup + 2 resumed
    resumed_hist = s1_llm.histories[3]
    assert any("Wrapped up at turn cap" in (m.get("text") or "") for m in resumed_hist)
    assert resumed_hist[-1]["role"] == "user"
    assert "[Resumed with +20 turns; tools are active again." in resumed_hist[-1]["text"]
    assert "prior interactive terminal sessions were closed between runs" in resumed_hist[-1]["text"]
    assert resumed_hist[-1]["text"].endswith("Now patch v = 1 to v = 2 in app.py")


async def test_resume_budget_lock_safety_double_resume_scope_collision_and_cli_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MESH_MAX_RESUMES", "2")
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)

    class ConcurrentResumeLLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_idx = 0
            self.resumed_calls = 0
            self.seen_results: list[dict] = []

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                def __init__(self):
                    self.calls = 0

                async def complete(self, history, *, tool_choice=None):
                    self.calls += 1
                    if self.calls > 1:
                        await asyncio.sleep(0.05)
                    return _reply(f"sub {idx} call {self.calls}")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [
                        {"id": "w1", "name": "subagent", "arguments": {"mode": "worker", "scope": "web01", "prompt": "a"}},
                        {"id": "i2", "name": "subagent", "arguments": {"prompt": "b"}},
                        {"id": "i3", "name": "subagent", "arguments": {"prompt": "c"}},
                    ],
                )
            if self.parent_turn == 2:
                # Fire concurrent double-resume of s1, colliding fresh worker on web01, unknown id, mode mismatch,
                # plus two more resumes exceeding MESH_MAX_RESUMES=2!
                return _reply(
                    None,
                    [
                        {"id": "r_s1_a", "name": "subagent", "arguments": {"resume": "s1", "prompt": "cont 1"}},
                        {"id": "r_s1_b", "name": "subagent", "arguments": {"resume": "s1", "prompt": "double"}},
                        {"id": "r_col", "name": "subagent", "arguments": {"mode": "worker", "scope": "web01", "prompt": "collide"}},
                        {"id": "r_unk", "name": "subagent", "arguments": {"resume": "s99", "prompt": "missing"}},
                        {"id": "r_badm", "name": "subagent", "arguments": {"resume": "s2", "mode": "worker", "prompt": "mismatch"}},
                        {"id": "r_s2", "name": "subagent", "arguments": {"resume": "s2", "prompt": "cont 2"}},
                        {"id": "r_s3", "name": "subagent", "arguments": {"resume": "s3", "prompt": "over budget"}},
                    ],
                )
            self.seen_results.append({r["id"]: r for r in history[-1]["results"]})
            return _reply("finished")

    llm = ConcurrentResumeLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert agent.max_resumes == 2
    assert await agent.run("concurrency test", asyncio.Event()) is True

    res = llm.seen_results[0]
    assert res["r_s1_a"]["is_error"] is False and "[subagent resume 1/2 used;" in res["r_s1_a"]["content"]
    assert res["r_s1_b"]["is_error"] is True and "currently running" in res["r_s1_b"]["content"]
    assert res["r_col"]["is_error"] is True and "collides with active worker scope" in res["r_col"]["content"]
    assert res["r_unk"]["is_error"] is True and "unknown subagent id" in res["r_unk"]["content"]
    assert res["r_badm"]["is_error"] is True and "cannot change mode" in res["r_badm"]["content"]
    assert res["r_s2"]["is_error"] is False and "[subagent resume 2/2 used;" in res["r_s2"]["content"]
    assert res["r_s3"]["is_error"] is False and "Subagent resume budget reached (2/2 resumes used" in res["r_s3"]["content"]

    # CLI rejects invalid maxResumes before emitting start.
    cfg = tmp_path / "bad_cfg.json"
    cfg.write_text(json.dumps({"provider": "openai", "model": "m", "baseUrl": "http://x/v1", "apiKey": "k", "maxResumes": -1}))
    with pytest.raises(SystemExit) as exc:
        await cli.amain(["--config", str(cfg)])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "maxResumes" in captured.err


def test_v094_prompt_upgrades_and_version(tmp_path, monkeypatch):
    monkeypatch.delenv("MESH_BLIND_FALSIFY", raising=False)
    monkeypatch.delenv("MESH_MAX_RESUMES", raising=False)
    assert __version__ == "0.9.5-rc2"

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

    # Parent surfaces bash(host=...), primary mode="worker" full fan-out, warm resume on TURN_CAP_REACHED, and PID-1 discipline.
    assert "bash(host=...)" in parent_p
    assert 'dispatch dedicated `mode="worker"` subagents across all of them' in parent_p
    assert "status=TURN_CAP_REACHED" in parent_p
    assert 'subagent(resume="<id>", prompt="...")' in parent_p
    assert "never `kill` or `pkill` PID 1" in parent_p

    # When max_resumes=0, resume instructions are omitted from parent prompt.
    no_res_p = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "p0", max_resumes=0).system_prompt()
    assert 'resume="<id>"' not in no_res_p
    assert "status=TURN_CAP_REACHED" not in no_res_p
    assert "(up to 8 fresh calls per run)." in no_res_p

    # Worker surfaces bash(host=...), 2-step ordering, sibling-path & cross-service auth check, no sleep loops, and PID-1 discipline.
    assert "bash(host=...)" in worker_p
    assert "Step 1 (first 1-3 turns):" in worker_p
    assert "Step 2: after finishing that quick surface pass, audit unmodified application code" in worker_p
    assert "Verify every fix across sibling callers/routes" in worker_p
    assert "never run passive `sleep` monitoring loops inside a worker" in worker_p
    assert "never `kill` or `pkill` PID 1" in worker_p


async def test_turn_cap_empty_wrapup_reports_turn_cap_reached_empty_asst_backfill_and_max_resumes_zero_schema(tmp_path, monkeypatch):
    import io

    from mesh_agent.llm import ProxyLLM

    # 1. Subagent hits max_turns=1 and wrap-up returns empty text -> status MUST still be TURN_CAP_REACHED,
    #    and resuming backfills empty trailing assistant text cleanly.
    seen_resume_histories: list[list[dict]] = []

    class EmptyWrapLLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_idx = 0
            self.results: list[dict] = []

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                def __init__(self):
                    self.calls = 0

                async def complete(self, history, *, tool_choice=None):
                    self.calls += 1
                    if idx == 1:
                        if self.calls == 1:
                            return _reply(None, [{"id": "r1", "name": "read", "arguments": {"path": str(tmp_path / "missing.txt")}}])
                        if tool_choice == "none":
                            return _reply("")  # empty wrap-up!
                        seen_resume_histories.append(json.loads(json.dumps(history)))
                        return _reply("Recovered on resume.")
                    # idx == 2: ends on empty text assistant turn, then resumed!
                    if self.calls == 1:
                        return _reply("")
                    seen_resume_histories.append(json.loads(json.dumps(history)))
                    return _reply("Resumed after empty assistant.")

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [
                        {"id": "c1", "name": "subagent", "arguments": {"prompt": "hit cap", "max_turns": 1}},
                        {"id": "c2", "name": "subagent", "arguments": {"prompt": "empty reply"}},
                    ],
                )
            self.results.append({r["id"]: r for r in history[-1]["results"]})
            if self.parent_turn == 2:
                return _reply(
                    None,
                    [
                        {"id": "r1", "name": "subagent", "arguments": {"resume": "s1", "prompt": "try again"}},
                        {"id": "r2", "name": "subagent", "arguments": {"resume": "s2", "prompt": "continue"}},
                    ],
                )
            return _reply("done")

    llm = EmptyWrapLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "s")
    assert await agent.run("test wrapup status", asyncio.Event()) is True
    assert llm.results[0]["c1"]["is_error"] is True
    assert "status=TURN_CAP_REACHED" in llm.results[0]["c1"]["content"].splitlines()[0]
    assert llm.results[1]["r1"]["is_error"] is False
    assert llm.results[1]["r2"]["is_error"] is False
    # s2 had an empty trailing assistant message -> backfilled to "[no text response]" before resumed user turn!
    s2_hist = seen_resume_histories[1]
    assert s2_hist[-2] == {"role": "assistant", "text": "[no text response]"}
    assert "[Resumed with +20 turns;" in s2_hist[-1]["text"]

    # 2. CLI with maxResumes=0 omits 'resume' from subagent schema without mutating global MESH_TOOL_DEFS.
    seen_tools: list[list[dict]] = []

    async def fake_complete(self, history, **kwargs):
        seen_tools.append(self.tools)
        return _reply("done")

    cfg = tmp_path / "cfg_no_res.json"
    cfg.write_text(json.dumps({"provider": "openai", "model": "m", "baseUrl": "http://127.0.0.1:9/v1", "apiKey": "k", "maxResumes": 0}))
    monkeypatch.setattr(ProxyLLM, "complete", fake_complete)
    monkeypatch.setattr(sys, "stdin", io.StringIO("run"))
    rc = await cli.amain(["--config", str(cfg), "--session-dir", str(tmp_path / "cli_s")])
    assert rc == 0
    sub_cli = next(t for t in seen_tools[0] if t["name"] == "subagent")
    assert "resume" not in sub_cli["parameters"]["properties"]
    assert "resume=" not in sub_cli["description"]
    # Global MESH_TOOL_DEFS remains unmutated.
    global_sub = next(t for t in MESH_TOOL_DEFS if t["name"] == "subagent")
    assert "resume" in global_sub["parameters"]["properties"]


async def test_revert_local_succeeds_after_bash_or_child_worker_edits_and_large_file_digest_checkpoint(tmp_path):
    from mesh_agent.local_edits import plan_edits

    # 1. Local revert after external/bash modification succeeds cleanly (explicit rollback).
    ex = ToolExecutor(out_dir=tmp_path / "out")
    f = tmp_path / "app.py"
    f.write_bytes(b"x = 1\n")
    _, e1 = await ex.execute("edit", {"path": str(f), "old_text": "x = 1", "new_text": "x = 2"}, "e1")
    assert not e1
    # Simulate external/bash sed edit on disk after our edit.
    f.write_bytes(b"x = 99\n")
    out_rev, err_rev = await ex.execute("edit", {"path": str(f), "revert": True}, "rev1")
    assert err_rev is False and "Reverted" in out_rev and f.read_bytes() == b"x = 1\n"

    # 2. Parent reads svc.py, child worker edits svc.py and rolls up snapshots, parent reverts svc.py cleanly!
    svc = tmp_path / "svc"
    svc.mkdir()
    sf = svc / "svc.py"
    sf.write_bytes(b"mode = 'a'\n")
    _, rd_err = await ex.execute("read", {"path": str(sf)}, "rd1")
    assert not rd_err
    worker_ex = ToolExecutor(
        out_dir=tmp_path / "wout",
        allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS,
        file_locks=ex._file_locks,
        write_scope=str(svc),
    )
    _, we_err = await worker_ex.execute("edit", {"path": str(sf), "old_text": "'a'", "new_text": "'b'"}, "we1")
    assert not we_err and sf.read_bytes() == b"mode = 'b'\n"
    ex.merge_tracking_from(worker_ex)
    out_prev, err_prev = await ex.execute("edit", {"path": str(sf), "revert": True}, "prev1")
    assert err_prev is False and "Reverted" in out_prev and sf.read_bytes() == b"mode = 'a'\n"

    # 3. Multi-hunk CRLF edit preserves \r\n even when hunk 1 removes the last \r in the buffer.
    updated, _ = plan_edits("eadc\r\nc", [[("dc\r\n", "X"), ("X", "XY\nY")]])
    assert updated == "eaXY\r\nYc"

    # 4. >64KB file digest tracking avoids false post-checkpoint dirtying on repeated merge_tracking_from.
    big = svc / "big.txt"
    big.write_bytes(b"HEAD\n" + b"a" * 70_000)
    _, be1 = await worker_ex.execute("edit", {"path": str(big), "old_text": "HEAD", "new_text": "HEAD2"}, "be1")
    assert not be1
    ex.merge_tracking_from(worker_ex)
    ex.checkpoint_modifications()
    assert ex.has_modifications_since_checkpoint() is False
    # Re-merging unchanged worker (e.g. after resume touched a different file) must NOT re-mark big.txt dirty!
    ex.merge_tracking_from(worker_ex)
    assert ex.has_modifications_since_checkpoint() is False
    # Modifying big.txt again DOES mark it dirty via its 32-byte digest!
    _, be2 = await worker_ex.execute("edit", {"path": str(big), "old_text": "HEAD2", "new_text": "HEAD3"}, "be2")
    assert not be2
    ex.merge_tracking_from(worker_ex)
    assert ex.has_modifications_since_checkpoint() is True
