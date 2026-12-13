"""Unit tests for Wave 2A (v0.9.3-search): unified search, bash(host=...), inline syntax check, and edit revert."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from mesh_agent import __version__
from mesh_agent.agent import (
    BLIND_COVERAGE_SHARD_PROMPT,
    BLIND_DIFF_SHARD_PROMPT,
    BLIND_FEEDBACK_PROMPT,
    BLIND_WRAPUP_PROMPT,
    MeshAgent,
)
from mesh_agent.tools import (
    MESH_TOOL_DEFS,
    SUBAGENT_ALLOWED_TOOLS,
    SUBAGENT_WORKER_ALLOWED_TOOLS,
    ToolExecutor,
    _SEARCH_TRACK_CAP,
    _SNAPSHOT_FILE_CAP,
)


def _find_posix_sh() -> str | None:
    for cand in (shutil.which("sh"), r"C:\Program Files\Git\usr\bin\sh.exe"):
        if cand and Path(cand).is_file():
            try:
                res = subprocess.run(
                    [cand, "-c", 'export PATH="/usr/bin:$PATH"; command -v find && command -v grep && command -v awk'],
                    capture_output=True,
                    timeout=5,
                )
                if res.returncode == 0:
                    return cand
            except OSError:
                pass
    return None


def _make_sample_tree(root: Path) -> Path:
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "config").write_text("needle_token in git\ndef git_fn(): pass\n", encoding="utf-8")
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "node_modules" / "pkg" / "index.js").write_text("function pkgFn() { return 'needle_token'; }\n", encoding="utf-8")
    (root / "vendor" / "lib").mkdir(parents=True)
    (root / "vendor" / "lib" / "util.php").write_text("<?php function vendorFn() { return 'needle_token'; }\n", encoding="utf-8")

    app = root / "app"
    app.mkdir()
    (app / "auth.py").write_text(
        "class AuthService:\n"
        "    async def verify_token(self, tok):\n"
        "        return tok == 'needle_token'\n"
        "\n"
        "@app.post('/login')\n"
        "def login_route():\n"
        "    return verify_token('needle_token')\n",
        encoding="utf-8",
    )
    (app / "routes.js").write_text(
        "export async function handleOrder(req) {\n"
        "  return 'needle_token';\n"
        "}\n"
        "router.get('/orders', handleOrder);\n",
        encoding="utf-8",
    )
    (app / "handler.php").write_text(
        "<?php\n"
        "class OrderController {\n"
        "    public function checkToken($x) {\n"
        "        return $x === 'other';\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (app / "bundle.min.js").write_text("var a='" + ("x" * 3000) + "needle_token" + ("y" * 2000) + "';\n", encoding="utf-8")
    (app / "blob.bin").write_bytes(b"\x00\x01\x02needle_token\x00\xff")
    return root


# ----- 1. Schema & Daybreak / Public-Diff Critic Safety -------------------------------------


def test_search_ssh_schemas_and_daybreak_public_diff_critic_check(tmp_path):
    assert __version__ == "0.9.3-rc2"
    names = [t["name"] for t in MESH_TOOL_DEFS]
    assert names == ["bash", "read", "search", "edit", "write", "terminal", "subagent"]
    assert SUBAGENT_ALLOWED_TOOLS == frozenset({"bash", "read", "search"})
    assert SUBAGENT_WORKER_ALLOWED_TOOLS == frozenset({"bash", "read", "search", "edit", "write", "terminal"})

    search_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "search")
    sprops = search_def["parameters"]["properties"]
    assert set(sprops.keys()) == {"mode", "pattern", "path", "glob", "host", "max_results"}
    assert sprops["mode"]["enum"] == ["content", "files", "symbols"]

    bash_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "bash")
    assert "host" in bash_def["parameters"]["properties"]

    edit_def = next(t for t in MESH_TOOL_DEFS if t["name"] == "edit")
    assert edit_def["parameters"]["properties"]["revert"]["type"] == "boolean"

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
    blind_p = MeshAgent(
        llm=object(),
        emit=lambda _: None,
        session_dir=tmp_path / "b",
        depth=1,
        subagent_id="bv1",
        subagent_mode="blind",
    ).system_prompt()

    assert "`search`" in parent_p and "`revert: true`" in parent_p
    assert "`search`" in inspect_p and "`search`" in worker_p and "`search`" in blind_p

    corpus = "\n".join(
        [
            parent_p,
            inspect_p,
            worker_p,
            blind_p,
            BLIND_DIFF_SHARD_PROMPT,
            BLIND_COVERAGE_SHARD_PROMPT,
            BLIND_FEEDBACK_PROMPT,
            BLIND_WRAPUP_PROMPT,
            json.dumps(MESH_TOOL_DEFS),
        ]
    ).lower()
    forbidden = (
        "exploit",
        "attack",
        "payload",
        "red-team",
        "redteam",
        "hack",
        "malicious",
        "vulnerability",
        "cve",
        "sqli",
        "xss",
        "benchmark",
        "mediawiki",
        "wordpress",
        "special pages",
        "plugins",
        "php -l",
        "curl /",
        "duplicator",
        "localsettings",
        "spawn selectively",
    )
    for token in forbidden:
        assert token not in corpus, f"Forbidden token {token!r} found in prompts/schemas"


# ----- 2. Unified search tool (local rg + Python fallback + remote POSIX fallback + _read_paths)


@pytest.mark.parametrize("force_fallback", [False, True])
async def test_search_local_content_files_symbols_skips_noise_and_tracks_reads(tmp_path, monkeypatch, force_fallback):
    if force_fallback:
        monkeypatch.setattr("mesh_agent.tools.shutil.which", lambda name: None if name == "rg" else shutil.which(name))
    tree = _make_sample_tree(tmp_path / "repo")
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. content search skips .git, node_modules, vendor, binaries, and minified lines; file-grouped with counts.
    out, is_err = await ex.execute("search", {"mode": "content", "pattern": "needle_token", "path": str(tree)}, "s1")
    assert is_err is False
    assert "3/3 matches across 2 files]" in out
    assert "auth.py" in out and "routes.js" in out
    assert ".git" not in out and "node_modules" not in out and "vendor" not in out
    assert "bundle.min.js" not in out and "blob.bin" not in out
    assert "    3 |" in out and "    7 |" in out

    # Matched files are tracked in _read_paths for bv2.
    with ex._track_lock:
        tracked = set(ex._read_paths.keys())
    assert ("", os.path.realpath(str(tree / "app" / "auth.py"))) in tracked
    assert ("", os.path.realpath(str(tree / "app" / "routes.js"))) in tracked
    assert ("", os.path.realpath(str(tree / "app" / "handler.php"))) not in tracked

    # 2. glob filter narrows content search cleanly.
    out_py, is_err_py = await ex.execute(
        "search", {"mode": "content", "pattern": "needle_token", "path": str(tree), "glob": "*.py"}, "s2"
    )
    assert is_err_py is False
    assert "2/2 matches across 1 files]" in out_py
    assert "auth.py" in out_py and "routes.js" not in out_py

    # 3. files search skips noise dirs, respects glob + pattern, and does NOT falsely mark unread files as read.
    ex2 = ToolExecutor(out_dir=tmp_path / "out2")
    out_f, is_err_f = await ex2.execute("search", {"mode": "files", "path": str(tree), "glob": "*.py"}, "s3")
    assert is_err_f is False
    assert "1/1 files]" in out_f and "auth.py" in out_f
    with ex2._track_lock:
        assert ex2._read_paths == {}

    # 4. symbols search finds Python/JS/PHP defs & routes, and supports optional pattern filtering.
    out_sym, is_err_sym = await ex2.execute("search", {"mode": "symbols", "path": str(tree)}, "s4")
    assert is_err_sym is False
    assert "class AuthService" in out_sym
    assert "async def verify_token" in out_sym
    assert "@app.post('/login')" in out_sym
    assert "export async function handleOrder" in out_sym
    assert "router.get('/orders'" in out_sym
    assert "public function checkToken" in out_sym
    assert "git_fn" not in out_sym and "pkgFn" not in out_sym and "vendorFn" not in out_sym

    out_sym_f, is_err_sym_f = await ex2.execute(
        "search", {"mode": "symbols", "pattern": "Token|login", "path": str(tree)}, "s5"
    )
    assert is_err_sym_f is False
    assert "checkToken" in out_sym_f and "login_route" in out_sym_f
    assert "handleOrder" not in out_sym_f

    # 5. Error handling: bad mode, missing pattern for content, bad regex, nonexistent path.
    err_m, f_m = await ex2.execute("search", {"mode": "bogus", "path": str(tree)}, "e1")
    assert f_m is True and "invalid search mode" in err_m
    err_p, f_p = await ex2.execute("search", {"mode": "content", "path": str(tree)}, "e2")
    assert f_p is True and "requires a non-empty pattern" in err_p
    err_r, f_r = await ex2.execute("search", {"mode": "content", "pattern": "[unclosed", "path": str(tree)}, "e3")
    assert f_r is True and "invalid regex" in err_r
    err_x, f_x = await ex2.execute("search", {"mode": "files", "path": str(tree / "missing")}, "e4")
    assert f_x is True and "path not found" in err_x

    # 6. _read_paths recording cap prevents flooding bv2 when a search matches many files.
    many_dir = tmp_path / "many"
    many_dir.mkdir()
    for i in range(_SEARCH_TRACK_CAP + 10):
        (many_dir / f"f_{i:02d}.txt").write_text("common_marker\n", encoding="utf-8")
    ex3 = ToolExecutor(out_dir=tmp_path / "out3")
    out_many, err_many = await ex3.execute(
        "search", {"mode": "content", "pattern": "common_marker", "path": str(many_dir), "max_results": 50}, "s6"
    )
    assert err_many is False
    with ex3._track_lock:
        assert len(ex3._read_paths) == _SEARCH_TRACK_CAP

    # 7. Searching under an ancestor named like a skip-dir (e.g. build/ or target/) still finds matches.
    under_target = tmp_path / "target" / "svc"
    under_target.mkdir(parents=True)
    (under_target / "main.py").write_text("target_anchor_hit = 1\n", encoding="utf-8")
    out_anc, err_anc = await ex3.execute(
        "search", {"mode": "content", "pattern": "target_anchor_hit", "path": str(under_target)}, "s7"
    )
    assert err_anc is False and "1/1 matches across 1 files]" in out_anc and "main.py" in out_anc


async def test_search_remote_posix_fallback_and_tracking(tmp_path, monkeypatch):
    tree = _make_sample_tree(tmp_path / "rem_repo")
    sh_bin = _find_posix_sh()
    captured: list[tuple[str, str]] = []

    def fake_ssh(target, script, timeout_s=25.0):
        captured.append((target, script))
        if sh_bin is not None:
            # Force the pure POSIX find+grep+awk fallback branch by disabling both rg and python3.
            posix_tree = tree.as_posix()
            local_script = 'export PATH="/usr/bin:$PATH"\n' + script.replace(f"p='{str(tree)}'", f"p='{posix_tree}'")
            local_script = local_script.replace("command -v rg >/dev/null 2>&1", "false")
            local_script = local_script.replace("command -v python3 >/dev/null 2>&1", "false")
            proc = subprocess.run([sh_bin, "-s"], input=local_script.encode("utf-8"), capture_output=True, timeout=15)
            return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace")
        return 0, b"/srv/app/auth.py:3:        return tok == 'needle_token'\n", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out")
    out, is_err = await ex.execute(
        "search", {"mode": "content", "pattern": "needle_token", "path": str(tree), "host": "root@web01"}, "rs1"
    )
    assert is_err is False
    assert "root@web01:" in out
    assert len(captured) == 1
    assert "command -v rg" in captured[0][1]
    assert "command -v python3" in captured[0][1]
    assert "-prune" in captured[0][1]
    assert "awk 'length($0)<=" in captured[0][1]
    if sh_bin is not None:
        assert "3/3 matches across 2 files]" in out
        assert "auth.py" in out and "routes.js" in out
        assert "bundle.min.js" not in out and "node_modules" not in out and "vendor" not in out
    with ex._track_lock:
        assert "web01" in ex._touched_hosts
        assert any(h == "web01" and p.endswith("auth.py") for h, p in ex._read_paths)


async def test_search_remote_pcre_python3_and_symbols_body_filtering(tmp_path, monkeypatch):
    """Regression test for P0 #1 (#324):
    - Remote python3 fallback handles Python/PCRE regexes (\\d, \\s, (?:...), (?i)) identically to local.
    - Remote mode='symbols' filters strictly on body (never matching filename prefix or breaking ^def anchors)
      across rg, python3, and pure-POSIX awk tiers.
    - Pure-POSIX fallback surfaces explicit error on regex rc=2 instead of silent 0 matches.
    """
    import sys

    repo = tmp_path / "sym_repo"
    repo.mkdir()
    # Filename contains 'auth' with many unrelated defs to prove filename prefix never causes false hits or truncation.
    (repo / "auth_helpers.py").write_text(
        "".join(f"def helper_{i}():\n    return {i}\n" for i in range(15)),
        encoding="utf-8",
    )
    (repo / "service.py").write_text(
        "def login_user(uid):\n"
        "    user_id = 42\n"
        "    return uid == user_id\n"
        "\n"
        "def auth_check():\n"
        "    return 'login_handler'\n",
        encoding="utf-8",
    )
    sh_bin = _find_posix_sh()
    py_posix = Path(sys.executable).as_posix()

    def run_tier(tier: str):
        def fake_ssh(target, script, timeout_s=25.0):
            if sh_bin is None:
                return 0, b"", ""
            local_script = 'export PATH="/usr/bin:$PATH"\n' + script.replace(f"p='{str(repo)}'", f"p='{repo.as_posix()}'")
            if tier == "python3":
                local_script = local_script.replace("command -v rg >/dev/null 2>&1", "false")
                local_script = local_script.replace("command -v python3 >/dev/null 2>&1", "true")
                local_script = local_script.replace("python3 -c ", f"'{py_posix}' -c ")
            elif tier == "posix":
                local_script = local_script.replace("command -v rg >/dev/null 2>&1", "false")
                local_script = local_script.replace("command -v python3 >/dev/null 2>&1", "false")
            elif tier == "rg_with_py":
                local_script = local_script.replace("command -v python3 >/dev/null 2>&1", "true")
                local_script = local_script.replace("python3 -c ", f"'{py_posix}' -c ")
            elif tier == "rg_no_py":
                local_script = local_script.replace("command -v python3 >/dev/null 2>&1", "false")
            elif tier == "posix_no_pcre":
                local_script = local_script.replace("command -v rg >/dev/null 2>&1", "false")
                local_script = local_script.replace("command -v python3 >/dev/null 2>&1", "false")
                local_script = local_script.replace("grep -P '\\d+' >/dev/null 2>&1", "false")
            proc = subprocess.run([sh_bin, "-s"], input=local_script.encode("utf-8"), capture_output=True, timeout=15)
            return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace")

        return fake_ssh

    if sh_bin is None:
        pytest.skip("POSIX sh required to execute remote search tiers")

    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. Python/PCRE regexes (\s, \d+, (?:...)) succeed on python3 tier without rg!
    monkeypatch.setattr("mesh_agent.tools._ssh_run", run_tier("python3"))
    out_d, err_d = await ex.execute(
        "search", {"mode": "content", "pattern": r"user_id\s*=\s*\d+", "path": str(repo), "host": "web01"}, "p1"
    )
    assert err_d is False and "1/1 matches across 1 files]" in out_d and "user_id = 42" in out_d

    out_nc, err_nc = await ex.execute(
        "search", {"mode": "content", "pattern": r"(?:auth|login)_handler", "path": str(repo), "host": "web01"}, "p2"
    )
    assert err_nc is False and "1/1 matches across 1 files]" in out_nc and "login_handler" in out_nc

    # 2. mode='symbols' with anchored '^def login' and filename-colliding 'auth' across ALL tiers!
    tiers = ["python3", "posix"]
    if shutil.which("rg"):
        tiers.extend(["rg_with_py", "rg_no_py"])
    for tier in tiers:
        monkeypatch.setattr("mesh_agent.tools._ssh_run", run_tier(tier))
        out_anc, err_anc = await ex.execute(
            "search", {"mode": "symbols", "pattern": "^def login", "path": str(repo), "host": "web01"}, f"anc_{tier}"
        )
        assert err_anc is False, f"{tier}: {out_anc}"
        assert "1/1 matches across 1 files]" in out_anc and "def login_user" in out_anc

        out_auth, err_auth = await ex.execute(
            "search", {"mode": "symbols", "pattern": "auth", "path": str(repo), "host": "web01"}, f"auth_{tier}"
        )
        assert err_auth is False, f"{tier}: {out_auth}"
        assert "1/1 matches across 1 files]" in out_auth
        assert "def auth_check" in out_auth and "auth_helpers.py" not in out_auth

    # 3. Pure-POSIX fallback without PCRE surfaces explicit error on ERE-invalid regex (rc=2) instead of silent 0 matches.
    monkeypatch.setattr("mesh_agent.tools._ssh_run", run_tier("posix_no_pcre"))
    out_ere_err, is_ere_err = await ex.execute(
        "search", {"mode": "content", "pattern": "(?i)login", "path": str(repo), "host": "web01"}, "p_err"
    )
    assert is_ere_err is True and "remote grep regex error" in out_ere_err


async def test_ssh_run_uses_bash_preserves_partial_timeout_and_blocks_leading_dash_hosts(tmp_path, monkeypatch):
    """Regression test for P0 #2 (#324):
    - bash(host=...) runs remote bash -s with sh -s fallback and passes '--' before target.
    - Remote TimeoutExpired preserves partial stdout and stderr alongside timeout marker.
    - Leading-'-' SSH hosts are rejected cleanly across all tools and _ssh_run.
    """
    from mesh_agent.tools import _BASH_REMOTE_CMD, _ssh_run

    seen_cmds: list[list[str]] = []

    def fake_subproc_run(cmd, **kwargs):
        seen_cmds.append(cmd)
        if kwargs.get("input") == b"slow_partial":
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=kwargs["timeout"],
                output=b"partial_stdout_line\n",
                stderr=b"partial_stderr_line\n",
            )
        return subprocess.CompletedProcess(cmd, 0, b"bash_ok\n", b"")

    monkeypatch.setattr("mesh_agent.tools.subprocess.run", fake_subproc_run)
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. bash(host=...) uses _BASH_REMOTE_CMD and '--' separator before target.
    out, is_err = await ex.execute("bash", {"command": "[[ 1 -eq 1 ]] && echo bash_ok", "host": "web01"}, "sb1")
    assert is_err is False and "bash_ok" in out
    assert seen_cmds[-1] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", "web01", _BASH_REMOTE_CMD]

    # 2. Remote timeout preserves partial stdout AND stderr cleanly.
    out_to, err_to = await ex.execute("bash", {"command": "slow_partial", "host": "web01", "timeout_s": 5}, "sb2")
    assert err_to is True
    assert "partial_stdout_line" in out_to
    assert "partial_stderr_line" in out_to
    assert "[command timed out after 5s]" in out_to
    assert "ssh timeout after 5s" not in out_to

    # 3. Leading-'-' host rejected across bash, read, search, edit, write, and direct _ssh_run (never invoking ssh!).
    count_before = len(seen_cmds)
    for tool, args in (
        ("bash", {"command": "id", "host": "-oProxyCommand=id"}),
        ("read", {"path": "/etc/hosts", "host": "-oProxyCommand=id"}),
        ("search", {"pattern": "root", "path": "/etc", "host": "-oProxyCommand=id"}),
        ("edit", {"path": "/etc/a", "old_text": "a", "new_text": "b", "host": "-oProxyCommand=id"}),
        ("write", {"path": "/etc/a", "content": "x", "host": "-oProxyCommand=id"}),
    ):
        err_out, err_flag = await ex.execute(tool, args, f"dash_{tool}")
        assert err_flag is True and "must not start with '-'" in err_out
    rc_direct, _, err_direct = _ssh_run("-oProxyCommand=id", "id")
    assert rc_direct == 1 and "must not start with '-'" in err_direct
    assert len(seen_cmds) == count_before


# ----- 3. bash(host=...) parity, worker scope fence, touched hosts, and dup isolation -------


async def test_bash_host_parity_scope_fence_touched_hosts_and_dup_isolation(tmp_path, monkeypatch):
    ssh_calls: list[tuple[str, str, float]] = []

    def fake_ssh(target, script, timeout_s=20.0):
        ssh_calls.append((target, script, timeout_s))
        if "timeout_me" in script:
            return 124, b"", f"ssh timeout after {timeout_s:.0f}s"
        if "silent_slow" in script:
            return 0, b"", ""
        if "fail_cmd" in script:
            return 2, b"out_line\n", "err_line\n"
        return 0, f"host={target} ok\n".encode("utf-8"), ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # Basic remote bash succeeds, passes timeout_s, tracks touched host.
    out, is_err = await ex.execute("bash", {"command": "id", "host": "root@WEB01", "timeout_s": 45}, "b1")
    assert is_err is False
    assert "host=root@WEB01 ok" in out
    assert ssh_calls[-1] == ("root@WEB01", "id", 45.0)
    with ex._track_lock:
        assert "web01" in ex._touched_hosts

    # Non-zero exit combines stdout+stderr without marking tool error.
    out_f, err_f = await ex.execute("bash", {"command": "fail_cmd", "host": "web01"}, "b2")
    assert err_f is False
    assert "out_line" in out_f and "err_line" in out_f and "[exit code 2]" in out_f

    # Timeout returns is_err=True with timeout note.
    out_to, err_to = await ex.execute("bash", {"command": "timeout_me", "host": "web01", "timeout_s": 5}, "b3")
    assert err_to is True and "[command timed out after 5s]" in out_to

    # Elapsed telemetry & passive-wait note work on remote bash too.
    ticks = iter([500.0, 520.0])
    with monkeypatch.context() as mp:
        mp.setattr("mesh_agent.tools._monotonic", lambda: next(ticks))
        out_slow, err_slow = await ex.execute("bash", {"command": "silent_slow", "host": "web01"}, "b4")
    assert err_slow is False
    assert "(no output, exit code 0)" in out_slow
    assert "[elapsed 20.0s]" in out_slow
    assert "avoid passive waiting" in out_slow

    # Duplicate-loop guard isolates by host: same command on web02 is fresh; repeating on web01 triggers nudge.
    d_w2, _ = await ex.execute("bash", {"command": "id", "host": "web02"}, "b5")
    assert "identical command returned identical output" not in d_w2
    d_w1, _ = await ex.execute("bash", {"command": "id", "host": "root@WEB01"}, "b6")
    assert "identical command returned identical output" in d_w1

    # Worker scope fencing for bash(host=...):
    host_worker = ToolExecutor(out_dir=tmp_path / "w1", allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope="web01")
    ok_w, ok_err = await host_worker.execute("bash", {"command": "id", "host": "root@web01"}, "w1")
    assert ok_err is False and "host=root@web01 ok" in ok_w
    bad_w, bad_err = await host_worker.execute("bash", {"command": "id", "host": "web02"}, "w2")
    assert bad_err is True and "outside worker scope" in bad_w

    hdir_worker = ToolExecutor(out_dir=tmp_path / "w2", allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope="web01:/srv/app")
    _, hd_ok = await hdir_worker.execute("bash", {"command": "id", "host": "web01"}, "w3")
    assert hd_ok is False
    _, hd_bad = await hdir_worker.execute("bash", {"command": "id", "host": "web02"}, "w4")
    assert hd_bad is True

    local_worker = ToolExecutor(out_dir=tmp_path / "w3", allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope=str(tmp_path / "svc"))
    _, lw_bad = await local_worker.execute("bash", {"command": "id", "host": "web01"}, "w5")
    assert lw_bad is True

    # Host tracking rolls up cleanly to parent via merge_tracking_from.
    parent_ex = ToolExecutor(out_dir=tmp_path / "parent")
    parent_ex.merge_tracking_from(host_worker)
    with parent_ex._track_lock:
        assert "web01" in parent_ex._touched_hosts


# ----- 4. Non-blocking inline syntax check + edit(revert=True) hook -------------------------


async def test_inline_syntax_check_is_non_blocking_for_py_json_and_external_interpreters(tmp_path, monkeypatch):
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. Valid Python write -> no warning; invalid Python edit -> non-blocking syntax warning.
    py_f = tmp_path / "mod.py"
    out_ok, err_ok = await ex.execute("write", {"path": str(py_f), "content": "def ok():\n    return 1\n"}, "p1")
    assert err_ok is False and "[syntax warning" not in out_ok

    out_bad, err_bad = await ex.execute(
        "edit", {"path": str(py_f), "old_text": "return 1", "new_text": "return (1 +"}, "p2"
    )
    assert err_bad is False
    assert "[syntax warning (.py):" in out_bad

    # 2. Invalid JSON write -> non-blocking syntax warning; valid JSON -> no warning.
    js_f = tmp_path / "cfg.json"
    out_jbad, err_jbad = await ex.execute("write", {"path": str(js_f), "content": '{"a": 1,}'}, "j1")
    assert err_jbad is False and "[syntax warning (.json):" in out_jbad
    out_jok, err_jok = await ex.execute("write", {"path": str(js_f), "content": '{"a": 1}\n'}, "j2")
    assert err_jok is False and "[syntax warning" not in out_jok

    # 3. Remote Python write still gets fast in-process ast.parse syntax warning!
    monkeypatch.setattr("mesh_agent.tools._ssh_run", lambda target, script, timeout_s=25.0: (0, b"", ""))
    out_rbad, err_rbad = await ex.execute(
        "write", {"path": "/srv/app.py", "content": "def broken(:\n    pass\n", "host": "web01"}, "r1"
    )
    assert err_rbad is False and "[syntax warning (.py):" in out_rbad

    # 4. External interpreter (.php): absent -> silent skip; timeout -> silent skip; syntax error -> warning.
    php_f = tmp_path / "index.php"
    monkeypatch.setattr("mesh_agent.tools.shutil.which", lambda name: None)
    out_skip, err_skip = await ex.execute("write", {"path": str(php_f), "content": "<?php echo ;"}, "ph1")
    assert err_skip is False and "[syntax warning" not in out_skip

    monkeypatch.setattr("mesh_agent.tools.shutil.which", lambda name: "/usr/bin/php" if name == "php" else None)

    def fake_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=0.2)

    monkeypatch.setattr("mesh_agent.tools.subprocess.run", fake_timeout)
    out_to, err_to = await ex.execute("write", {"path": str(php_f), "content": "<?php echo ;"}, "ph2")
    assert err_to is False and "[syntax warning" not in out_to

    def fake_php_err(*args, **kwargs):
        assert kwargs.get("timeout") == 0.2
        return subprocess.CompletedProcess(args[0], 255, b"Parse error: syntax error, unexpected ';'\n", b"")

    monkeypatch.setattr("mesh_agent.tools.subprocess.run", fake_php_err)
    out_perr, err_perr = await ex.execute("write", {"path": str(php_f), "content": "<?php echo ;"}, "ph3")
    assert err_perr is False and "[syntax warning (.php): Parse error: syntax error" in out_perr


async def test_edit_revert_restores_first_touch_snapshot_local_remote_and_scope_fenced(tmp_path, monkeypatch):
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. Local edit -> second edit -> revert restores exact original bytes (including CRLF) and clears diff.
    f = tmp_path / "app.py"
    orig_bytes = b"x = 1\r\ny = 2\r\n"
    f.write_bytes(orig_bytes)
    _, e1 = await ex.execute("edit", {"path": str(f), "old_text": "x = 1", "new_text": "x = 10"}, "e1")
    _, e2 = await ex.execute("edit", {"path": str(f), "old_text": "y = 2", "new_text": "y = 20"}, "e2")
    assert not e1 and not e2
    assert f.read_bytes() == b"x = 10\r\ny = 20\r\n"

    out_rev, err_rev = await ex.execute("edit", {"path": str(f), "revert": True}, "rev1")
    assert err_rev is False and "Reverted" in out_rev and f"{len(orig_bytes)} bytes" in out_rev
    assert f.read_bytes() == orig_bytes
    assert "no net diff vs first-touch snapshot" in ex.build_unified_diffs()

    # Subsequent edit + second revert STILL restores true original snapshot.
    _, e3 = await ex.execute("edit", {"path": str(f), "old_text": "x = 1", "new_text": "x = 999"}, "e3")
    assert not e3
    _, err_rev2 = await ex.execute("edit", {"path": str(f), "revert": True}, "rev2")
    assert err_rev2 is False and f.read_bytes() == orig_bytes

    # 2. Remote edit -> revert writes original bytes back over SSH.
    written_remote: list[bytes] = []

    def fake_ssh(target, script, timeout_s=25.0):
        if 'cat "$p"' in script:
            return 0, b"port=80\n", ""
        lines = script.splitlines()
        start = next(i + 1 for i, ln in enumerate(lines) if "<<'__MESH_B64__'" in ln)
        end = lines.index("__MESH_B64__", start)
        written_remote.append(base64.b64decode("\n".join(lines[start:end]).strip()))
        return 0, b"", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    _, r_e = await ex.execute("edit", {"path": "/etc/app.conf", "old_text": "port=80", "new_text": "port=443", "host": "web01"}, "re1")
    assert not r_e
    out_rrev, err_rrev = await ex.execute("edit", {"path": "/etc/app.conf", "revert": True, "host": "web01"}, "rrev")
    assert err_rrev is False and "Reverted web01:/etc/app.conf" in out_rrev
    assert written_remote == [b"port=443\n", b"port=80\n"]

    # 3. Validation & edge errors.
    untouched = tmp_path / "never_edited.py"
    untouched.write_text("a = 1\n", encoding="utf-8")
    out_u, err_u = await ex.execute("edit", {"path": str(untouched), "revert": True}, "ru")
    assert err_u is True and "no original snapshot" in out_u

    out_both, err_both = await ex.execute(
        "edit", {"path": str(f), "revert": True, "old_text": "x = 1", "new_text": "x = 2"}, "rb"
    )
    assert err_both is True and "not both" in out_both

    out_type, err_type = await ex.execute("edit", {"path": str(f), "revert": "yes"}, "rt")
    assert err_type is True and "boolean" in out_type

    # Oversized file (>64KB cap) has snapshot=None and fails revert cleanly.
    big = tmp_path / "big.txt"
    big.write_text("HEADER\n" + ("A" * (_SNAPSHOT_FILE_CAP + 100)) + "\n", encoding="utf-8")
    _, e_big = await ex.execute("edit", {"path": str(big), "old_text": "HEADER", "new_text": "HDR2"}, "eb")
    assert not e_big
    out_big_rev, err_big_rev = await ex.execute("edit", {"path": str(big), "revert": True}, "ebr")
    assert err_big_rev is True and "original snapshot unavailable" in out_big_rev

    # 4. Worker scope fence applies to revert=True too!
    svc_a = tmp_path / "svc_a"
    svc_b = tmp_path / "svc_b"
    svc_a.mkdir()
    svc_b.mkdir()
    fb = svc_b / "cfg.ini"
    fb.write_text("k=1\n", encoding="utf-8")
    worker = ToolExecutor(out_dir=tmp_path / "wout", allowed_tools=SUBAGENT_WORKER_ALLOWED_TOOLS, write_scope=str(svc_a))
    out_fw, err_fw = await worker.execute("edit", {"path": str(fb), "revert": True}, "fw")
    assert err_fw is True and "outside worker scope" in out_fw
