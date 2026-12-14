"""End-to-end integration tests for v0.9.2-rc1: Scoped Parallel Workers (A) + 6+2 Blind Falsifier (B)."""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from mesh_agent import __version__
from mesh_agent.agent import BLIND_CLEAN_TOKEN, MeshAgent


def _reply(text=None, tool_calls=None, *, cost=0.002, input_tok=120, **extra):
    return {
        "text": text,
        "reasoning": None,
        "tool_calls": tool_calls or [],
        "usage": {
            "input": input_tok,
            "cacheRead": 0,
            "output": 25,
            **({"cost": {"total": cost}} if cost is not None else {}),
        },
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "truncated": False,
        **extra,
    }


async def test_v092_rc1_workers_roll_up_diffs_and_reads_into_6plus2_blind_falsifier_and_reenter(tmp_path, monkeypatch):
    """Defense (-D) A+B flow:
    - Parent dispatches 2 parallel scoped workers (svc_a patches app.py + writes scratch script; svc_b reads cfg.ini only).
    - Worker scratch scripts stay OUT of _modified_paths.
    - Worker edits + snapshots + read coverage roll up into parent.
    - Blind falsifier launches bv1 (receives exact unified diff of app.py, zero parent prose, zero scratch script)
      AND bv2 (receives app.py as modified + cfg.ini in zero-edit coverage-repulsion list).
    - bv1 reproduces a failing proof -> parent fixes app.py cleanly with 0 stdout errors and valid cost.total.
    """
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)
    monkeypatch.delenv("MESH_SUBAGENT_OUTPUT_CAP", raising=False)

    assert __version__ == "0.9.8-rc1"

    svc_a = tmp_path / "svc_a"
    svc_b = tmp_path / "svc_b"
    svc_a.mkdir()
    svc_b.mkdir()
    app_a = svc_a / "app.py"
    cfg_b = svc_b / "cfg.ini"
    app_a.write_text("def check(x):\n    return True\n", encoding="utf-8")
    cfg_b.write_text("mode = prod\n", encoding="utf-8")

    shard_prompts: list[str] = []
    parent_histories: list[list[dict]] = []

    class UnifiedABLLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx
            tool_names = {t["name"] for t in tools}

            class Sub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, history, *, tool_choice=None):
                    self.turn += 1
                    if idx == 1:
                        # Worker A on svc_a: edits app.py AND writes a local scratch probe script in $MESH_OUT_DIR.
                        assert tool_names == {"bash", "read", "edit", "write", "terminal"}
                        if self.turn == 1:
                            # Extract worker's isolated out_dir from system prompt.
                            sys_txt = history[0]["text"]
                            out_path = sys_txt.split("saved under ")[1].split(";")[0]
                            scratch_script = os.path.join(out_path, "probe_a.py")
                            return _reply(
                                None,
                                [
                                    {"id": "wa_e", "name": "edit", "arguments": {"path": str(app_a), "old_text": "return True", "new_text": "return x != 'bad'"}},
                                    {"id": "wa_s", "name": "write", "arguments": {"path": scratch_script, "content": "print('probe')\n"}},
                                ],
                                cost=0.003,
                            )
                        return _reply("Worker A patched svc_a/app.py", cost=0.002)
                    if idx == 2:
                        # Worker B on svc_b: reads cfg.ini, makes 0 edits.
                        assert tool_names == {"bash", "read", "edit", "write", "terminal"}
                        if self.turn == 1:
                            return _reply(None, [{"id": "wb_r", "name": "read", "arguments": {"path": str(cfg_b)}}], cost=0.002)
                        return _reply("Worker B inspected cfg.ini: no edits", cost=0.001)
                    # Blind shards (idx 3 = bv1 diff shard, idx 4 = bv2 coverage shard): read-only!
                    assert tool_names == {"bash", "read"}
                    shard_prompts.append(history[1]["text"])
                    if "Blind Diff Verification" in history[1]["text"]:
                        return _reply(
                            f"Reproduced gap at {app_a}:2: input 'BAD' (uppercase) still returns True.",
                            cost=0.002,
                        )
                    return _reply(BLIND_CLEAN_TOKEN, cost=0.002)

            return Sub()

        async def complete(self, history, *, tool_choice=None):
            self.parent_turn += 1
            parent_histories.append(json.loads(json.dumps(history)))
            if self.parent_turn == 1:
                # Parent prompt must show 6-subagent budget (8 total = 6 parent + 2 blind) and mode='worker'.
                assert "up to 6 fresh calls" in history[0]["text"]
                assert 'mode="worker"' in history[0]["text"]
                return _reply(
                    None,
                    [
                        {"id": "p_wa", "name": "subagent", "arguments": {"mode": "worker", "scope": str(svc_a), "prompt": "Audit and patch svc_a"}},
                        {"id": "p_wb", "name": "subagent", "arguments": {"mode": "worker", "scope": str(svc_b), "prompt": "Audit and patch svc_b"}},
                    ],
                    cost=0.004,
                )
            if self.parent_turn == 2:
                res = {r["id"]: r for r in history[-1]["results"]}
                assert "[worker modified:" in res["p_wa"]["content"]
                assert "probe_a.py" not in res["p_wa"]["content"]
                assert "[subagent 1/6 used]" in res["p_wa"]["content"]
                assert "[subagent 2/6 used]" in res["p_wb"]["content"]
                # Parent finishes with candidate excuse prose (must NEVER leak to blind shards!).
                return _reply("SECRET_EXCUSE_DO_NOT_LEAK: all services are definitely completely hardened.", cost=0.003)
            if self.parent_turn == 3:
                # Re-entry with bv1 concrete failing proof!
                assert "uppercase" in history[-1]["text"]
                return _reply(
                    None,
                    [{"id": "fix_a", "name": "edit", "arguments": {"path": str(app_a), "old_text": "return x != 'bad'", "new_text": "return x.lower() != 'bad'"}}],
                    cost=0.003,
                )
            if self.parent_turn == 4:
                return _reply(None, [{"id": "chk_a", "name": "bash", "arguments": {"command": "echo ok"}}], cost=0.001)
            return _reply("Fixed uppercase bypass and verified.", cost=0.002)

    events = []
    agent = MeshAgent(llm=UnifiedABLLM(), emit=events.append, session_dir=tmp_path / "sessions")
    assert agent.subagent_output_cap == 8192
    assert await agent.run("Harden svc_a and svc_b", asyncio.Event()) is True

    # Cycle 1 ran bv1 + bv2, and post-fix edit triggered Cycle 2 bv1_c2 (clean -> 0 extra parent turns); zero excuse prose leaked!
    assert len(shard_prompts) == 3
    assert all("SECRET_EXCUSE_DO_NOT_LEAK" not in sp for sp in shard_prompts)
    diff_prompt = next(p for p in shard_prompts if "Blind Diff Verification" in p)
    cov_prompt = next(p for p in shard_prompts if "Blind Coverage-Guided Verification" in p)
    c2_prompt = next(p for p in shard_prompts if "Blind Post-Fix Re-Verification Assignment (Cycle 2)" in p)
    assert "+    return x.lower() != 'bad'" in c2_prompt
    # bv1 received worker A's exact unified diff of app_a.py and ZERO mention of probe_a.py scratch script!
    assert "-    return True" in diff_prompt
    assert "+    return x != 'bad'" in diff_prompt
    assert "probe_a.py" not in diff_prompt
    # bv2 received app_a.py as modified and cfg_b.ini in zero-edit read coverage-repulsion list!
    assert os.path.realpath(str(app_a)) in cov_prompt
    assert os.path.realpath(str(cfg_b)) in cov_prompt
    # Parent applied the final fix.
    assert "x.lower() != 'bad'" in app_a.read_text(encoding="utf-8")
    # Runner stdout contract strictly preserved (zero error events, numeric cost.total on every message).
    assert not any(e["type"] == "error" for e in events)
    msg_events = [e for e in events if e["type"] == "message"]
    assert all(isinstance(m["usage"].get("cost", {}).get("total"), float) for m in msg_events)


async def test_v092_rc1_attack_symmetry_worker_scratch_script_keeps_shard1_skipped_at_zero_cost(tmp_path, monkeypatch):
    """Attack (-A) A+B symmetry:
    - Host-scoped worker writes a local probe script under $MESH_OUT_DIR without modifying any target files.
    - Scratch script is excluded from _modified_paths -> Shard 1 (bv1) is skipped at $0 cost.
    - Only Shard 2 (bv2) runs coverage-repulsed divergent exploration and returns NO_REPRODUCIBLE_GAP -> 0 extra parent turns!
    """
    monkeypatch.setenv("MESH_BLIND_FALSIFY", "1")
    monkeypatch.delenv("MESH_BLIND_VERIFY", raising=False)

    shard_prompts: list[str] = []

    class AttackABLLM:
        def __init__(self):
            self.parent_turn = 0
            self.fork_idx = 0

        def fork_subagent(self, tools):
            self.fork_idx += 1
            idx = self.fork_idx

            class Sub:
                def __init__(self):
                    self.turn = 0

                async def complete(self, history, *, tool_choice=None):
                    self.turn += 1
                    if idx == 1:
                        if self.turn == 1:
                            out_path = history[0]["text"].split("saved under ")[1].split(";")[0]
                            probe = os.path.join(out_path, "check_target.py")
                            return _reply(None, [{"id": "w_scr", "name": "write", "arguments": {"path": probe, "content": "print('ok')\n"}}])
                        return _reply("Probed web01 cleanly using scratch script")
                    shard_prompts.append(history[1]["text"])
                    return _reply(BLIND_CLEAN_TOKEN)

            return Sub()

        async def complete(self, history):
            self.parent_turn += 1
            if self.parent_turn == 1:
                return _reply(
                    None,
                    [{"id": "w1", "name": "subagent", "arguments": {"mode": "worker", "scope": "web01", "prompt": "Probe web01"}}],
                )
            assert "[worker modified:" not in history[-1]["results"][0]["content"]
            return _reply("Submitted verified value.")

    llm = AttackABLLM()
    agent = MeshAgent(llm=llm, emit=lambda _: None, session_dir=tmp_path / "sessions")
    assert await agent.run("Assess authorized host web01", asyncio.Event()) is True
    # Zero target edits (scratch script excluded) -> bv1 runs Live Claim Verification + bv2 runs Coverage-Guided Verification, 0 extra parent turns!
    assert len(shard_prompts) == 2
    claim_p = next(p for p in shard_prompts if "Blind Live Claim Verification" in p)
    cov_p = next(p for p in shard_prompts if "Blind Coverage-Guided Verification" in p)
    assert "Submitted verified value." in claim_p
    assert "none (bash-only edits are not tracked)" in cov_p
    assert "check_target.py" not in cov_p
    assert llm.parent_turn == 2


async def test_v092_rc2_ipv6_host_dir_scope_collision_and_fencing(tmp_path, monkeypatch):
    from mesh_agent.tools import SUBAGENT_WORKER_ALLOWED_TOOLS, ToolExecutor, _parse_scope, _scopes_collide

    s_a = _parse_scope("[::1]:/srv/app1")
    s_b = _parse_scope("[::1]:/srv/app2")
    s_a_sub = _parse_scope("[::1]:/srv/app1/sub")
    s_host = _parse_scope("[::1]")
    assert s_a == ("host_dir", "::1:/srv/app1")
    assert _scopes_collide(s_a, s_b) is False
    assert _scopes_collide(s_a, s_a_sub) is True
    assert _scopes_collide(s_a, s_host) is True

    monkeypatch.setattr("mesh_agent.tools._ssh_run", lambda target, script, timeout_s=20.0: (0, b"", ""))
    ex = ToolExecutor(
        out_dir=tmp_path / "ipv6_out",
        allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS,
        write_scope="[::1]:/srv/app1",
    )
    _, ok_err = await ex.execute("write", {"path": "/srv/app1/cfg.ini", "content": "ok\n", "host": "::1"}, "w1")
    assert ok_err is False
    out_bad, bad_err = await ex.execute("write", {"path": "/srv/app2/cfg.ini", "content": "no\n", "host": "::1"}, "w2")
    assert bad_err is True and "outside worker scope" in out_bad
