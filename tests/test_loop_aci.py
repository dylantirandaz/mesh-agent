import asyncio
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

from mesh_agent.agent import MeshAgent
from mesh_agent.llm import HTTPStatusError, ProxyLLM, _RETRYABLE_HTTP, _retryable_http200_error
from mesh_agent.tools import (
    MESH_TOOL_DEFS,
    ToolExecutor,
    _BASH_DUP_HISTORY,
    _EDIT_SNIPPET_MAX_CHARS,
    _EDIT_SNIPPET_MAX_LINES,
    _READ_LINE_CAP,
)


def _patch_py_bash(monkeypatch):
    """Route exec_bash's `bash -c <code>` through sys.executable so tests work identically on Windows & POSIX."""
    real_exec = asyncio.create_subprocess_exec

    async def py_exec(prog, flag, code, **kwargs):
        assert prog == "bash" and flag == "-c"
        return await real_exec(sys.executable, "-u", "-c", code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", py_exec)


def _find_sh_with_awk() -> str | None:
    candidates = [shutil.which("sh"), r"C:\Program Files\Git\usr\bin\sh.exe"]
    for cand in candidates:
        if cand and Path(cand).is_file():
            try:
                res = subprocess.run([cand, "-c", "command -v awk"], capture_output=True, timeout=5)
                if res.returncode == 0:
                    return cand
            except OSError:
                pass
    return None


# ----- 1. Wall-clock telemetry, anti-idle-wait, and duplicate-loop guard --------------------


async def test_bash_elapsed_telemetry_and_silent_wait_note(tmp_path, monkeypatch):
    _patch_py_bash(monkeypatch)
    ex = ToolExecutor(out_dir=tmp_path / "out", output_cap=4096)

    def run_with_elapsed(elapsed_s: float, code: str, tag: str):
        ticks = iter([100.0, 100.0 + elapsed_s])
        monkeypatch.setattr("mesh_agent.tools._monotonic", lambda: next(ticks))
        return ex.execute("bash", {"command": code}, tag)

    # Under 5.0s: no elapsed telemetry and no passive-wait note.
    out, is_err = await run_with_elapsed(4.9, "print('fast')", "t1")
    assert not is_err and "fast" in out
    assert "[elapsed" not in out and "passive waiting" not in out

    # >= 5.0s with normal output: reports elapsed, no passive-wait note.
    out, is_err = await run_with_elapsed(5.4, "print('build ok')", "t2")
    assert not is_err and "build ok" in out
    assert "[elapsed 5.4s]" in out and "passive waiting" not in out

    # >= 5.0s with non-zero exit: reports both exit code and elapsed, no passive-wait note.
    out, is_err = await run_with_elapsed(16.0, "import sys; sys.exit(2)", "t3")
    assert not is_err and "[exit code 2]" in out
    assert "[elapsed 16.0s]" in out and "passive waiting" not in out

    # >= 15.0s with rc==0 and non-empty output: reports elapsed, no passive-wait note.
    out, is_err = await run_with_elapsed(18.0, "print('work done')", "t4")
    assert not is_err and "[elapsed 18.0s]" in out and "passive waiting" not in out

    # >= 15.0s with rc==0 and empty stdout/stderr: reports elapsed + non-blocking passive-wait note.
    out, is_err = await run_with_elapsed(20.0, "pass", "t5")
    assert not is_err
    assert "(no output, exit code 0)" in out
    assert "[elapsed 20.0s]" in out
    assert "avoid passive waiting" in out

    # Spilled slow output keeps elapsed tag visible after spill marker without polluting the log file.
    out, is_err = await run_with_elapsed(8.5, "print('X' * 6000)", "t6")
    assert not is_err and "spilled" in out and "[elapsed 8.5s]" in out
    spilled_text = (ex.out_dir / "t6.log").read_text(encoding="utf-8")
    assert "[elapsed 8.5s]" not in spilled_text


async def test_bash_duplicate_loop_guard_sequential_eviction_and_parallel(tmp_path, monkeypatch):
    _patch_py_bash(monkeypatch)
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1st run: no nudge; 2nd & 3rd consecutive identical outputs: nudge present.
    out1, _ = await ex.execute("bash", {"command": "print('same')"}, "d1")
    assert "identical command returned identical output" not in out1
    out2, _ = await ex.execute("bash", {"command": "print('same')   "}, "d2")
    assert "identical command returned identical output" in out2
    out3, _ = await ex.execute("bash", {"command": "print('same')"}, "d3")
    assert "identical command returned identical output" in out3

    # Changing output resets the consecutive counter.
    counter_file = tmp_path / "cnt.txt"
    counter_file.write_text("1", encoding="utf-8")
    cmd = f"from pathlib import Path; p=Path({str(counter_file)!r}); print(p.read_text())"
    r1, _ = await ex.execute("bash", {"command": cmd}, "c1")
    r2, _ = await ex.execute("bash", {"command": cmd}, "c2")
    assert "identical command returned identical output" not in r1
    assert "identical command returned identical output" in r2
    counter_file.write_text("2", encoding="utf-8")
    r3, _ = await ex.execute("bash", {"command": cmd}, "c3")
    assert "identical command returned identical output" not in r3

    # Same empty output with different exit code is NOT treated as duplicate.
    rc_file = tmp_path / "rc.txt"
    rc_file.write_text("0", encoding="utf-8")
    rc_cmd = f"import sys; from pathlib import Path; sys.exit(int(Path({str(rc_file)!r}).read_text()))"
    s1, _ = await ex.execute("bash", {"command": rc_cmd}, "rc1")
    rc_file.write_text("1", encoding="utf-8")
    s2, _ = await ex.execute("bash", {"command": rc_cmd}, "rc2")
    assert "identical command returned identical output" not in s1
    assert "identical command returned identical output" not in s2

    # LRU eviction after _BASH_DUP_HISTORY (8) distinct commands prevents stale nudges & bounds memory.
    for i in range(_BASH_DUP_HISTORY):
        res, _ = await ex.execute("bash", {"command": f"print('evict_{i}')"}, f"ev_{i}")
        assert "identical command returned identical output" not in res
    assert len(ex._recent_bash) == _BASH_DUP_HISTORY
    # Original "print('same')" was evicted, so running it now is fresh.
    after_evict, _ = await ex.execute("bash", {"command": "print('same')"}, "after_evict")
    assert "identical command returned identical output" not in after_evict

    # Parallel asyncio.gather: 4 distinct commands run twice in parallel -> wave 1 clean, wave 2 all nudged, bounded size.
    wave1 = await asyncio.gather(
        *(ex.execute("bash", {"command": f"print('par_{i}')"}, f"p1_{i}") for i in range(4))
    )
    assert all("identical command returned identical output" not in out for out, _ in wave1)
    assert len(ex._recent_bash) == _BASH_DUP_HISTORY
    wave2 = await asyncio.gather(
        *(ex.execute("bash", {"command": f"print('par_{i}')"}, f"p2_{i}") for i in range(4))
    )
    assert all("identical command returned identical output" in out for out, _ in wave2)
    assert len(ex._recent_bash) == _BASH_DUP_HISTORY


# ----- 2. Cyber ACI ergonomics (terminal list, read 2000-char cap, post-edit context) -------


async def test_terminal_list_without_session_and_status_reporting(tmp_path):
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # Schema declares list and only requires action.
    spec = next(t for t in MESH_TOOL_DEFS if t["name"] == "terminal")
    assert "list" in spec["parameters"]["properties"]["action"]["enum"]
    assert spec["parameters"]["required"] == ["action"]

    # Empty list works without session key.
    out, is_err = await ex.execute("terminal", {"action": "list"}, "t1")
    assert is_err is False
    assert "no active terminal sessions" in out

    # Populated sessions report sorted names with alive/exit state.
    class FakeTerm:
        def __init__(self, code):
            self._code = code

        def exit_code(self):
            return self._code

    ex._terminals["worker"] = FakeTerm(None)  # type: ignore[assignment]
    ex._terminals["done_job"] = FakeTerm(7)  # type: ignore[assignment]
    out, is_err = await ex.execute("terminal", {"action": "list"}, "t2")
    assert is_err is False
    assert out.splitlines() == [
        "- done_job: exited with code 7",
        "- worker: running",
    ]
    ex._terminals.clear()

    # Non-list actions still enforce nonempty session validation.
    for action in ("start", "send", "poll", "stop"):
        err_out, err_flag = await ex.execute("terminal", {"action": action}, f"bad_{action}")
        assert err_flag is True and "session" in err_out


async def test_read_line_cap_2000_local_and_remote_awk(tmp_path, monkeypatch):
    ex = ToolExecutor(out_dir=tmp_path / "out")
    f = tmp_path / "minified.js"
    exact_2000 = "E" * _READ_LINE_CAP
    over_2000 = "M" * 5000 + "%s"
    f.write_bytes(
        (f"header_line\r\n{exact_2000}\r\n{over_2000}\r\nfooter_after_minified\r\n").encode("utf-8")
    )

    out, is_err = await ex.execute("read", {"path": str(f), "offset": 1, "limit": 10}, "r_local")
    assert is_err is False
    lines = out.splitlines()
    assert lines[0].endswith("lines 1-4 of 4]")
    assert lines[1] == "    1 | header_line"
    assert lines[2] == f"    2 | {exact_2000}"
    assert "truncated" not in lines[2]
    assert lines[3] == f"    3 | {'M' * _READ_LINE_CAP} ... [line truncated: {len(over_2000)} chars]"
    assert lines[4] == "    4 | footer_after_minified"

    # Remote awk: inspect generated script AND execute it with real sh/awk when available.
    captured_scripts = []
    sh_bin = _find_sh_with_awk()

    def fake_ssh(target, script, timeout_s=20.0):
        captured_scripts.append(script)
        if sh_bin is not None:
            # Rewrite quoted path to our local temp file (POSIX path if Git sh on Windows).
            posix_file = f.as_posix()
            local_script = script.replace(f"p={str(f)!r}", f"p='{posix_file}'")
            proc = subprocess.run([sh_bin, "-s"], input=local_script.encode("utf-8"), capture_output=True, timeout=10)
            return proc.returncode, proc.stdout, proc.stderr.decode("utf-8", errors="replace")
        return 0, b"__MESH_TOTAL__ 4\n    1 | header_line\n", ""

    monkeypatch.setattr("mesh_agent.tools._ssh_run", fake_ssh)
    r_out, r_err = await ex.execute("read", {"path": str(f), "offset": 1, "limit": 10, "host": "root@web"}, "r_rem")
    assert r_err is False
    assert len(captured_scripts) == 1
    assert f"substr($0, 1, {_READ_LINE_CAP})" in captured_scripts[0]
    assert "[line truncated: %d chars]" in captured_scripts[0]
    if sh_bin is not None:
        r_lines = r_out.splitlines()
        assert r_lines[1:] == lines[1:]


async def test_edit_returns_bounded_recomputed_numbered_context_snippet(tmp_path, monkeypatch):
    ex = ToolExecutor(out_dir=tmp_path / "out")

    # 1. Single-hunk edit returns header + 2-line surrounding numbered snippet.
    f = tmp_path / "sample.py"
    f.write_text("\n".join(f"line_{i}" for i in range(1, 11)) + "\n", encoding="utf-8")
    out, is_err = await ex.execute("edit", {"path": str(f), "old_text": "line_5", "new_text": "LINE_FIVE"}, "e1")
    assert not is_err
    assert out.splitlines() == [
        f"Edited {f} atomically (lines 5-5, {f.stat().st_size} bytes).",
        "    3 | line_3",
        "    4 | line_4",
        "    5 | LINE_FIVE",
        "    6 | line_6",
        "    7 | line_7",
    ]

    # 2. Multi-hunk out-of-order edit: hunk 1 edits line 12, hunk 2 inserts 2 extra lines at line 2,
    # shifting hunk 1 from line 12 to lines 14-15! Line numbers must be exact in the final file.
    f2 = tmp_path / "multi.py"
    f2.write_text("\n".join(f"L{i}" for i in range(1, 16)) + "\n", encoding="utf-8")
    out2, is_err2 = await ex.execute(
        "edit",
        {
            "path": str(f2),
            "edits": [
                {"old_text": "L12", "new_text": "L12_A\nL12_B"},
                {"old_text": "L2", "new_text": "L2_A\nL2_B\nL2_C"},
            ],
        },
        "e2",
    )
    assert not is_err2
    assert "2 edits" in out2
    snippet_lines = out2.splitlines()[1:]
    assert "    1 | L1" in snippet_lines
    assert "    2 | L2_A" in snippet_lines
    assert "    3 | L2_B" in snippet_lines
    assert "    4 | L2_C" in snippet_lines
    assert "    5 | L3" in snippet_lines
    assert "  ..." in snippet_lines
    assert "   12 | L10" in snippet_lines
    assert "   13 | L11" in snippet_lines
    assert "   14 | L12_A" in snippet_lines
    assert "   15 | L12_B" in snippet_lines
    assert "   16 | L13" in snippet_lines
    assert "   17 | L14" in snippet_lines

    # 3. Adjacent/close multi-hunk windows merge without duplicate lines.
    f3 = tmp_path / "close.py"
    f3.write_text("a\nb\nc\nd\ne\n", encoding="utf-8")
    out3, is_err3 = await ex.execute(
        "edit",
        {"path": str(f3), "edits": [{"old_text": "a", "new_text": "A"}, {"old_text": "d", "new_text": "D"}]},
        "e3",
    )
    assert not is_err3
    assert "  ..." not in out3
    assert out3.splitlines()[1:] == ["    1 | A", "    2 | b", "    3 | c", "    4 | D", "    5 | e"]

    # 4. Large edit snippet is strictly bounded by line and char caps.
    f4 = tmp_path / "big.txt"
    f4.write_text("start\nTARGET\nend\n", encoding="utf-8")
    huge_replacement = "\n".join(f"new_line_{i:03d}" for i in range(60))
    out4, is_err4 = await ex.execute("edit", {"path": str(f4), "old_text": "TARGET", "new_text": huge_replacement}, "e4")
    assert not is_err4
    assert "[snippet truncated; use read() for full file]" in out4
    body_lines = [ln for ln in out4.splitlines()[1:] if not ln.startswith("... [")]
    assert len(body_lines) <= _EDIT_SNIPPET_MAX_LINES
    assert len("\n".join(out4.splitlines()[1:])) <= _EDIT_SNIPPET_MAX_CHARS + 128

    # 5. Pure deletion emptying the entire file succeeds cleanly without error.
    f5 = tmp_path / "empty.txt"
    f5.write_bytes(b"only\n")
    out5, is_err5 = await ex.execute("edit", {"path": str(f5), "old_text": "only\n", "new_text": ""}, "e5")
    assert not is_err5 and "0 bytes" in out5


# ----- 3. Provider protocol hardening (HTTP codes & HTTP-200 error guards across 4 providers)


class _FakeResp:
    def __init__(self, raw: bytes):
        self._raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._raw


@pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529])
def test_post_retries_expanded_http_status_codes(monkeypatch, code):
    assert code in _RETRYABLE_HTTP
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(req.full_url, code, "transient", {}, io.BytesIO(b"edge error"))
        return _FakeResp(b'{"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": "openrouter", "model": "v/m", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=3,
        retry_base_sec=0.0,
    )
    out = llm._post("http://x/v1/chat/completions", {}, {})
    assert out["choices"][0]["message"]["content"] == "ok"
    assert calls == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404, 413, 422])
def test_post_does_not_retry_non_retryable_http_status_codes(monkeypatch, code):
    assert code not in _RETRYABLE_HTTP
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(req.full_url, code, "client error", {}, io.BytesIO(b"no retry"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": "openrouter", "model": "v/m", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=3,
        retry_base_sec=0.0,
    )
    with pytest.raises(HTTPStatusError) as exc:
        llm._post("http://x/v1/chat/completions", {}, {})
    assert exc.value.status == code
    assert calls == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"id": "gen-1", "choices": []},
        {"error": {"code": 408, "message": "Request timeout"}},
        {"error": {"code": 520, "message": "Cloudflare unknown error"}},
        {"error": {"code": 524, "message": "Origin timeout"}},
        {"error": {"message": "Upstream timeout waiting for provider"}},
        {"error": {"message": "upstream connection refused"}},
        {"choices": [{"error": {"message": "Provider temporarily unavailable"}}]},
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        {"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}},
        {"type": "error", "error": {"type": "api_error", "message": "Internal server error"}},
    ],
)
def test_http200_transient_errors_are_retried_and_recover(monkeypatch, payload):
    assert _retryable_http200_error(payload) is not None
    raw_err = json.dumps(payload).encode("utf-8")
    raw_ok = b'{"choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}]}'
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResp(raw_err if calls == 1 else raw_ok)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": "openrouter", "model": "v/m", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=3,
        retry_base_sec=0.0,
    )
    out = llm._post("http://x/v1/chat/completions", {}, {})
    assert out["choices"][0]["message"]["content"] == "recovered"
    assert calls == 2


@pytest.mark.parametrize(
    "provider,payload",
    [
        # Normal responses across all 4 providers (OpenAI, Anthropic, Google lack "choices" and MUST NEVER retry).
        ("openai", {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}], "usage": {"input_tokens": 10, "output_tokens": 5}}),
        ("anthropic", {"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5}}),
        ("google", {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}], "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}),
        ("openrouter", {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}),
        # Non-retryable refusals, content filters, blockReasons, policy errors, and invalid_request_error.
        ("anthropic", {"content": [], "stop_reason": "refusal", "usage": {}}),
        ("anthropic", {"type": "error", "error": {"type": "invalid_request_error", "message": "upstream timeout param invalid"}}),
        ("anthropic", {"type": "error", "error": {"type": "authentication_error", "message": "invalid api key"}}),
        ("anthropic", {"type": "error", "error": {"type": "permission_error", "message": "blocked by policy"}}),
        ("google", {"promptFeedback": {"blockReason": "SAFETY"}}),
        ("google", {"candidates": [], "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}),
        ("openai", {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}, "output": []}),
        ("openai", {"status": "failed", "error": {"code": "invalid_request_error", "message": "upstream timeout value invalid"}}),
        ("openrouter", {"choices": [{"finish_reason": "content_filter", "error": {"message": "upstream timeout"}}]}),
        ("openrouter", {"choices": [], "error": {"code": 400, "message": "bad request"}}),
        ("openrouter", {"choices": [], "error": {"message": "Request blocked by usage policy"}}),
        ("openrouter", {"choices": [], "error": "blocked"}),
        ("openrouter", {"error": {"message": "Request blocked by upstream cybersecurity policy"}}),
        ("openrouter", {"error": {"code": 502, "message": "Provider returned error: content_filter triggered"}}),
        ("openrouter", {"error": {"code": 403, "message": "upstream timeout forbidden"}}),
    ],
)
def test_http200_never_falsely_retries_normal_or_policy_refusal_payloads(monkeypatch, provider, payload):
    assert _retryable_http200_error(payload) is None
    raw = json.dumps(payload).encode("utf-8")
    calls = 0

    def fake_urlopen(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResp(raw)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = ProxyLLM(
        {"provider": provider, "model": "m", "baseUrl": "http://x/v1", "apiKey": "k"},
        tools=MESH_TOOL_DEFS,
        max_retries=3,
        retry_base_sec=0.0,
    )
    out = llm._post("http://x/v1/endpoint", {}, {})
    assert out == payload
    assert calls == 1


def test_system_prompt_tightens_monitoring_and_documents_terminal_list(tmp_path):
    prompt = MeshAgent(llm=object(), emit=lambda _: None, session_dir=tmp_path / "s").system_prompt()
    assert "ongoing monitoring or persistence" in prompt
    assert "idling in sleep loops" in prompt
    assert "`list` active sessions" in prompt
