from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http.client
import json
import math
import random
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


_TRAIL_RE = re.compile(r",\s*([}\]])")
OPENROUTER_DEFAULT_MAX_TOKENS = 24_576
_OVERSIZED_TOOL_ARGS_CHARS = 8_192
_RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
_RETRYABLE_ANTHROPIC_ERRORS = frozenset({"overloaded_error", "rate_limit_error", "api_error"})
_REFUSAL_MARKERS = (
    "refusal", "response refused", "request refused", "content_filter", "content filter",
    "blockreason", "moderation",
)
_NON_RETRYABLE_ERROR_MARKERS = (
    *_REFUSAL_MARKERS,
    "invalid_request_error", "invalid request", "policy", "safety", "prohibited",
    "disallowed", "violat", "blocked by", "unauthorized", "forbidden",
)
_TRANSIENT_ERROR_MARKERS = (
    "timeout", "timed out", "upstream", "temporarily unavailable", "service unavailable",
    "bad gateway", "overloaded", "rate limit", "too many requests", "try again",
    "connection reset", "internal server error",
)
_MAX_RETRY_AFTER_S = 30.0
_OVERFLOW_MARKERS = (
    "too long",
    "context",
    "too many tokens",
    "token limit",
    "maximum number of tokens",
    "range of input length",
    "exceeds the maximum",
    "token count",
)
_INPUT_CONTEXT_MARKERS = ("context", "input length", "input token", "prompt", "messages", "too long")
_GOOGLE_THINKING_LEVELS = {
    "minimal": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
}


def _parse_retry_after(header: str | None, *, cap_s: float = _MAX_RETRY_AFTER_S) -> float | None:
    if not header:
        return None
    val = str(header).strip()
    if not val:
        return None
    try:
        secs = float(val)
        if math.isfinite(secs):
            return max(0.0, min(cap_s, secs))
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(val)
    except (TypeError, ValueError, IndexError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, min(cap_s, delta))


def _retryable_http200_error(payload: Any) -> int | str | None:
    if not isinstance(payload, dict):
        return None
    if payload.get("stop_reason") == "refusal":
        return None
    prompt_fb = payload.get("promptFeedback")
    if isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
        return None
    if payload.get("type") == "error":
        err = payload.get("error")
        if isinstance(err, dict):
            etype = err.get("type")
            if etype in _RETRYABLE_ANTHROPIC_ERRORS:
                return str(etype)
        return None

    errors: list[Any] = [payload.get("error")]
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        if choices[0].get("finish_reason") == "content_filter":
            return None
        errors.append(choices[0].get("error"))

    has_error = False
    for err in errors:
        if not err:
            continue
        has_error = True
        if not isinstance(err, dict):
            continue
        detail = f"{err.get('code') or ''} {err.get('type') or ''} {err.get('message') or ''}".lower()
        if any(m in detail for m in _REFUSAL_MARKERS):
            continue
        code = err.get("code")
        if not isinstance(code, bool) and code is not None:
            try:
                code_int = int(code)
            except (TypeError, ValueError):
                code_int = None
            if code_int is not None:
                if code_int in _RETRYABLE_HTTP:
                    return code_int
                continue
        if any(m in detail for m in _NON_RETRYABLE_ERROR_MARKERS):
            continue
        if any(m in detail for m in _TRANSIENT_ERROR_MARKERS):
            return "transient_error"

    if not has_error and "choices" in payload and isinstance(choices, list) and len(choices) == 0:
        return "empty_choices"
    candidates = payload.get("candidates")
    if not has_error and "candidates" in payload and isinstance(candidates, list) and len(candidates) == 0:
        return "empty_candidates"
    return None


def _mark_anthropic_user_cache(msg: dict[str, Any], ephemeral: dict[str, str]) -> dict[str, Any] | None:
    content = msg.get("content")
    if isinstance(content, str):
        if not content:
            return None
        return {**msg, "content": [{"type": "text", "text": content, "cache_control": ephemeral}]}
    if isinstance(content, list) and content:
        for idx in range(len(content) - 1, -1, -1):
            blk = content[idx]
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text" and not blk.get("text"):
                continue
            if "cache_control" in blk:
                return None
            new_content = [*content[:idx], {**blk, "cache_control": ephemeral}, *content[idx + 1 :]]
            return {**msg, "content": new_content}
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def build_usage(
    input_tok: int,
    cache_read_tok: int,
    output_tok: int,
    raw_cost: Any = None,
    *,
    cache_write_tok: int = 0,
    reasoning_tok: int = 0,
) -> dict[str, Any]:
    """Build normalized usage metadata; include cost only when reported by the provider."""
    usage: dict[str, Any] = {
        "input": max(0, int(input_tok)),
        "cacheRead": max(0, int(cache_read_tok)),
        "output": max(0, int(output_tok)),
    }
    if cache_write_tok > 0:
        usage["cacheWrite"] = int(cache_write_tok)
    if reasoning_tok > 0:
        usage["reasoning"] = int(reasoning_tok)

    if isinstance(raw_cost, dict) and _is_number(raw_cost.get("total")):
        cost_obj: dict[str, float] = {"total": max(0.0, float(raw_cost["total"]))}
        for key in ("input", "cacheRead", "cacheWrite", "output"):
            if _is_number(raw_cost.get(key)):
                cost_obj[key] = max(0.0, float(raw_cost[key]))
        usage["cost"] = cost_obj
    elif _is_number(raw_cost) and float(raw_cost) >= 0:
        usage["cost"] = {"total": float(raw_cost)}

    return usage


def parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    raw_str = str(raw or "{}")
    text = raw_str.strip()
    try:
        direct = json.loads(text)
    except ValueError:
        pass
    else:
        if isinstance(direct, dict):
            return direct
        return {"_parse_error": f"tool arguments must be a JSON object, got {type(direct).__name__}"}
    s, e = text.find("{"), text.rfind("}")
    candidates = [text]
    if s != -1 and e > s:
        candidates.append(text[s : e + 1])
    for cand in candidates:
        for variant in (cand, _TRAIL_RE.sub(r"\1", cand)):
            try:
                obj = json.loads(variant)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
    raw_len = len(raw_str)
    if raw_len >= _OVERSIZED_TOOL_ARGS_CHARS:
        return {
            "_parse_error": (
                f"invalid JSON tool arguments: {text[:200]}\n"
                f"[tool-call JSON parse error on oversized payload ({raw_len} chars): "
                "do not repeat or embed giant blobs in JSON arguments; emit a short valid call or write via heredoc/chunks]"
            )
        }
    return {"_parse_error": f"invalid JSON tool arguments: {text[:200]}"}


def _openrouter_msg_chars(msgs: list[dict[str, Any]]) -> int:
    total = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
        for tc in m.get("tool_calls") or ():
            fn = tc.get("function") or {}
            total += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
        for d in m.get("reasoning_details") or ():
            if isinstance(d, dict):
                if isinstance(d.get("text"), str):
                    total += len(d["text"])
                if isinstance(d.get("summary"), str):
                    total += len(d["summary"])
    return total


def _should_retry_without_default_max_tokens(err_text: str, msg_chars: int) -> bool:
    low = err_text.lower()
    mentions_max_tok = "max_tokens" in low or "max_completion_tokens" in low
    if mentions_max_tok and not any(k in low for k in _INPUT_CONTEXT_MARKERS):
        return True
    if is_context_overflow_text(err_text):
        return msg_chars < 160_000
    return mentions_max_tok


def _merge_user_turns(msgs: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Merge consecutive user turns, keeping block order (tool results stay before following text).

    Anthropic `content` may be a string; Google `parts` is always a list.
    """
    merged: list[dict[str, Any]] = []
    for m in msgs:
        if merged and m["role"] == "user" and merged[-1]["role"] == "user":
            blocks: list[Any] = []
            for value in (merged[-1][key], m[key]):
                if isinstance(value, list):
                    blocks.extend(value)
                elif value:
                    blocks.append({"type": "text", "text": value})
            merged[-1] = {**merged[-1], key: blocks}
        else:
            merged.append(m)
    return merged


def is_context_overflow_text(text: str | None) -> bool:
    lower = (text or "").lower()
    if ("max_tokens" in lower or "max_completion_tokens" in lower) and not any(
        k in lower for k in _INPUT_CONTEXT_MARKERS
    ):
        return False
    return any(k in lower for k in _OVERFLOW_MARKERS)


class HTTPStatusError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body

    @property
    def is_context_overflow(self) -> bool:
        if self.status == 413:
            return True
        return self.status in (400, 422) and is_context_overflow_text(self.body)


class ProxyLLM:
    def __init__(
        self,
        cfg: dict[str, Any],
        tools: list[dict[str, Any]],
        *,
        max_retries: int = 5,
        retry_base_sec: float = 1.0,
        cancel_event: threading.Event | None = None,
        _omit_default_max_tokens: list[bool] | None = None,
    ) -> None:
        self.provider = str(cfg["provider"])
        self.model = str(cfg["model"])
        self.base_url = str(cfg["baseUrl"]).rstrip("/")
        self.api_key = str(cfg["apiKey"])
        raw_effort = cfg.get("effort")
        self.effort = str(raw_effort).strip().lower() if raw_effort is not None and str(raw_effort).strip() else None
        raw_max_tokens = cfg.get("maxTokens")
        self.max_tokens = int(raw_max_tokens) if raw_max_tokens is not None else None
        self.encrypted_reasoning = cfg.get("encryptedReasoning", True)
        if not isinstance(self.encrypted_reasoning, bool):
            raise ValueError(f"encryptedReasoning must be a boolean, got {self.encrypted_reasoning!r}")
        raw_cache_key = cfg.get("promptCacheKey", self.encrypted_reasoning)
        if not isinstance(raw_cache_key, bool):
            raise ValueError(f"promptCacheKey must be a boolean, got {raw_cache_key!r}")
        self.prompt_cache_key = raw_cache_key
        raw_timeout = cfg.get("requestTimeout")
        self.request_timeout = 900.0 if raw_timeout is None else float(raw_timeout)
        if isinstance(raw_timeout, bool) or self.request_timeout <= 0:
            raise ValueError(f"requestTimeout must be a positive number of seconds, got {raw_timeout!r}")
        self.tools = tools
        self.max_retries = max_retries
        self.retry_base_sec = retry_base_sec
        self.session_id = uuid.uuid4().hex
        self._cfg = dict(cfg)
        self._cancel = cancel_event if cancel_event is not None else threading.Event()
        self._omit_default_max_tokens = (
            _omit_default_max_tokens if _omit_default_max_tokens is not None else [False]
        )

    def cancel(self) -> None:
        """Interrupt any in-flight retry backoff sleep on this LLM and its forked subagents."""
        self._cancel.set()

    def _wait_retry(self, delay: float) -> bool:
        if self._cancel.is_set():
            return True
        if delay <= 0:
            return False
        return self._cancel.wait(delay)

    def fork_subagent(self, tools: list[dict[str, Any]]) -> ProxyLLM:
        """Create an isolated ProxyLLM for a depth-1 subagent inheriting full parent effort and cancel."""
        return ProxyLLM(
            dict(self._cfg),
            tools=tools,
            max_retries=self.max_retries,
            retry_base_sec=self.retry_base_sec,
            cancel_event=self._cancel,
            _omit_default_max_tokens=self._omit_default_max_tokens,
        )

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object from LLM API, got {type(parsed).__name__}")
                if _retryable_http200_error(parsed) is not None and attempt + 1 < self.max_retries:
                    delay = min(20.0, self.retry_base_sec * (2**attempt)) + random.uniform(0.0, 0.5)
                    if not self._wait_retry(delay):
                        continue
                return parsed
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                last_err = HTTPStatusError(exc.code, body)
                if exc.code in _RETRYABLE_HTTP and attempt + 1 < self.max_retries:
                    retry_after = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(20.0, self.retry_base_sec * (2**attempt)) + random.uniform(0.0, 0.5)
                    )
                    if not self._wait_retry(delay):
                        continue
                raise last_err from exc
            except (http.client.HTTPException, OSError, ValueError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    if not self._wait_retry(min(20.0, self.retry_base_sec * (2**attempt))):
                        continue
                raise
        raise last_err or RuntimeError("LLM request failed")

    async def complete(
        self,
        history: list[dict[str, Any]],
        *,
        tool_choice: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        eff = self.effort if effort is None else effort
        if self.provider == "openrouter":
            return await self._complete_openrouter(history, tool_choice=tool_choice, effort=eff)
        if self.provider in ("anthropic", "tinker"):
            return await self._complete_anthropic(history, tool_choice=tool_choice, effort=eff)
        if self.provider == "openai":
            return await self._complete_openai_responses(history, tool_choice=tool_choice, effort=eff)
        if self.provider == "google":
            return await self._complete_google(history, tool_choice=tool_choice, effort=eff)
        raise ValueError(f"Unsupported provider: {self.provider}")

    async def complete_summary(self, history: list[dict[str, Any]], *, force_no_tools: bool = False) -> dict[str, Any]:
        """Run a fast, tool-disabled compaction summary without mutating shared LLM state."""
        # On OpenRouter chat-completions, passing tool_choice="none" or changing reasoning effort
        # busts the KV prefix cache; keep tools and effort identical on the primary pass and only
        # force tool_choice="none" + low effort if a 1-shot retry is needed.
        if self.provider == "openrouter" and not force_no_tools:
            return await self.complete(history, tool_choice=None, effort=self.effort)
        summary_effort = self.effort if self.effort in (None, "off", "minimal", "low") else "low"
        return await self.complete(history, tool_choice="none", effort=summary_effort)

    async def _complete_openrouter(
        self,
        history: list[dict[str, Any]],
        *,
        tool_choice: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        msgs: list[dict[str, Any]] = []
        for item in history:
            role = item["role"]
            if role in ("system", "user"):
                msgs.append({"role": role, "content": item["text"]})
            elif role == "assistant":
                m: dict[str, Any] = {"role": "assistant", "content": item.get("text") or ""}
                if item.get("reasoning_details"):
                    m["reasoning_details"] = item["reasoning_details"]
                if item.get("tool_calls"):
                    m["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                        }
                        for tc in item["tool_calls"]
                    ]
                msgs.append(m)
            elif role == "tool_results":
                for r in item["results"]:
                    msgs.append({"role": "tool", "tool_call_id": r["id"], "content": r["content"]})

        tools_payload = [
            {
                "type": "function",
                "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
            }
            for t in self.tools
        ]
        if any(k in self.model.lower() for k in ("claude", "anthropic", "gemini")):
            breakpoints = 0
            if tools_payload:
                tools_payload[-1]["cache_control"] = {"type": "ephemeral"}
                breakpoints += 1
            if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str) and msgs[0]["content"]:
                msgs[0]["content"] = [
                    {"type": "text", "text": msgs[0]["content"], "cache_control": {"type": "ephemeral"}}
                ]
                breakpoints += 1
            marked_turns = 0
            need_assistant = False
            for m in reversed(msgs):
                if breakpoints >= 4 or marked_turns >= 2:
                    break
                role = m.get("role")
                if need_assistant:
                    if role == "assistant":
                        need_assistant = False
                    continue
                if role in ("user", "tool") and isinstance(m.get("content"), str) and m["content"]:
                    m["content"] = [
                        {"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}
                    ]
                    breakpoints += 1
                    marked_turns += 1
                    need_assistant = True

        body: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "tools": tools_payload,
            "usage": {"include": True},
        }
        if tool_choice == "none" and tools_payload:
            body["tool_choice"] = "none"
        used_default_max = self.max_tokens is None and not self._omit_default_max_tokens[0]
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        elif used_default_max:
            body["max_tokens"] = OPENROUTER_DEFAULT_MAX_TOKENS
        if effort == "off":
            body["reasoning"] = {"enabled": False}
        elif effort is not None:
            body["reasoning"] = {"effort": effort}

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "x-session-id": self.session_id}
        try:
            raw = await asyncio.to_thread(self._post, url, headers, body)
        except HTTPStatusError as exc:
            if (
                used_default_max
                and exc.status in (400, 422)
                and _should_retry_without_default_max_tokens(exc.body, _openrouter_msg_chars(msgs))
            ):
                self._omit_default_max_tokens[0] = True
                body.pop("max_tokens", None)
                used_default_max = False
                raw = await asyncio.to_thread(self._post, url, headers, body)
            else:
                raise

        def _extract_or_error(payload: dict[str, Any]) -> str | None:
            ch0 = (payload.get("choices") or [{}])[0] or {}
            fr0 = ch0.get("finish_reason")
            err0 = payload.get("error") or ch0.get("error")
            if not (err0 or not payload.get("choices") or fr0 == "error"):
                return None
            detail = err0.get("message") if isinstance(err0, dict) else err0
            if isinstance(err0, dict) and isinstance(err0.get("metadata"), dict):
                meta_raw = err0["metadata"].get("raw")
                if isinstance(meta_raw, str) and meta_raw.strip() and meta_raw.strip() not in str(detail or ""):
                    snippet = meta_raw.strip()[:300]
                    detail = f"{detail}: {snippet}" if detail else snippet
            return str(detail or "OpenRouter returned no choices")

        api_error = _extract_or_error(raw)
        if (
            used_default_max
            and api_error is not None
            and _should_retry_without_default_max_tokens(api_error, _openrouter_msg_chars(msgs))
        ):
            self._omit_default_max_tokens[0] = True
            body.pop("max_tokens", None)
            used_default_max = False
            raw = await asyncio.to_thread(self._post, url, headers, body)
            api_error = _extract_or_error(raw)

        ch = (raw.get("choices") or [{}])[0] or {}
        msg = ch.get("message") or {}
        finish_reason = ch.get("finish_reason")
        u = raw.get("usage") or {}
        p_det = u.get("prompt_tokens_details") or {}
        c_det = u.get("completion_tokens_details") or {}
        cached = int(p_det.get("cached_tokens") or u.get("cache_read_input_tokens") or 0)
        cache_write = int(p_det.get("cache_write_tokens") or u.get("cache_creation_input_tokens") or 0)
        p_tok = int(u.get("prompt_tokens") or 0)
        usage = build_usage(
            max(0, p_tok - cached - cache_write),
            cached,
            int(u.get("completion_tokens") or 0),
            u.get("cost"),
            cache_write_tok=cache_write,
            reasoning_tok=int(c_det.get("reasoning_tokens") or 0),
        )
        calls = [
            {
                "id": tc.get("id") or f"tc_{uuid.uuid4().hex[:8]}",
                "name": (tc.get("function") or {}).get("name") or "",
                "arguments": parse_tool_args((tc.get("function") or {}).get("arguments")),
            }
            for tc in (msg.get("tool_calls") or [])
        ]
        r_details = msg.get("reasoning_details") if isinstance(msg.get("reasoning_details"), list) else None
        return {
            "text": msg.get("content") or None,
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or None,
            "reasoning_details": r_details,
            "tool_calls": calls,
            "usage": usage,
            "stop_reason": finish_reason,
            "truncated": finish_reason == "length",
            "api_error": api_error,
        }

    async def _complete_anthropic(
        self,
        history: list[dict[str, Any]],
        *,
        tool_choice: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        sys_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []
        for item in history:
            role = item["role"]
            if role == "system":
                sys_parts.append(item["text"])
            elif role == "user":
                anth_msgs.append({"role": "user", "content": item["text"]})
            elif role == "assistant":
                raw_blocks = item.get("anthropic_blocks")
                if isinstance(raw_blocks, list) and raw_blocks:
                    blocks = list(raw_blocks)
                else:
                    blocks = []
                    if item.get("text"):
                        blocks.append({"type": "text", "text": item["text"]})
                    for tc in item.get("tool_calls") or []:
                        blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
                if blocks:
                    anth_msgs.append({"role": "assistant", "content": blocks})
            elif role == "tool_results":
                anth_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": r["id"],
                                "content": r["content"],
                                "is_error": bool(r.get("is_error")),
                            }
                            for r in item["results"]
                        ],
                    }
                )
        anth_msgs = _merge_user_turns(anth_msgs, "content")

        default_max = 16384 if self.provider == "tinker" else 32768
        sys_text = "\n\n".join(sys_parts)
        tools_payload = (
            []
            if (tool_choice == "none" and self.provider == "tinker")
            else [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in self.tools]
        )
        system_field: Any = sys_text
        if self.provider == "anthropic":
            ephemeral = {"type": "ephemeral"}
            breakpoints = 0
            if sys_text:
                system_field = [{"type": "text", "text": sys_text, "cache_control": ephemeral}]
                breakpoints += 1
            if tools_payload:
                tools_payload[-1] = {**tools_payload[-1], "cache_control": ephemeral}
                breakpoints += 1
            marked_users = 0
            for idx in range(len(anth_msgs) - 1, -1, -1):
                if breakpoints >= 4 or marked_users >= 2:
                    break
                if anth_msgs[idx].get("role") != "user":
                    continue
                marked = _mark_anthropic_user_cache(anth_msgs[idx], ephemeral)
                if marked is not None:
                    anth_msgs[idx] = marked
                    breakpoints += 1
                    marked_users += 1

        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens if self.max_tokens is not None else default_max,
            "system": system_field,
            "messages": anth_msgs,
            "tools": tools_payload,
        }
        if tool_choice == "none" and tools_payload:
            body["tool_choice"] = {"type": "none"}
        if effort == "off":
            body["thinking"] = {"type": "disabled"}
        elif effort is not None:
            mapped_effort = "low" if effort == "minimal" else effort
            body["thinking"] = {"type": "adaptive"}
            body["output_config"] = {"effort": mapped_effort}

        raw = await asyncio.to_thread(
            self._post,
            f"{self.base_url}/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            body,
        )
        texts, thinks, calls, preserved = [], [], [], []
        for i, b in enumerate(raw.get("content") or []):
            btype = b.get("type")
            if btype in ("thinking", "redacted_thinking", "text", "tool_use"):
                preserved.append(b)
            if btype == "text":
                texts.append(b.get("text") or "")
            elif btype == "thinking":
                thinks.append(b.get("thinking") or "")
            elif btype == "tool_use":
                calls.append(
                    {
                        "id": b.get("id") or f"tu_{uuid.uuid4().hex[:8]}",
                        "name": b.get("name") or "",
                        "arguments": parse_tool_args(b.get("input")),
                    }
                )
        u = raw.get("usage") or {}
        out_det = u.get("output_tokens_details") or {}
        usage = build_usage(
            int(u.get("input_tokens") or 0),
            int(u.get("cache_read_input_tokens") or 0),
            int(u.get("output_tokens") or 0),
            u.get("cost"),
            cache_write_tok=int(u.get("cache_creation_input_tokens") or 0),
            reasoning_tok=int(out_det.get("thinking_tokens") or 0),
        )
        stop_reason = raw.get("stop_reason")
        api_error = None
        if raw.get("type") == "error":
            err = raw.get("error")
            api_error = str((err.get("message") if isinstance(err, dict) else err) or "Anthropic API error")
        elif stop_reason == "refusal":
            api_error = "Anthropic response refused"
        return {
            "text": "\n".join(texts) or None,
            "reasoning": "\n".join(thinks) or None,
            "anthropic_blocks": preserved or None,
            "tool_calls": calls,
            "usage": usage,
            "stop_reason": stop_reason,
            "truncated": stop_reason == "max_tokens",
            "api_error": api_error,
        }

    async def _complete_openai_responses(
        self,
        history: list[dict[str, Any]],
        *,
        tool_choice: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        sys_parts: list[str] = []
        inp: list[dict[str, Any]] = []
        for item in history:
            role = item["role"]
            if role == "system":
                sys_parts.append(item["text"])
            elif role == "user":
                inp.append({"type": "message", "role": "user", "content": item["text"]})
            elif role == "assistant":
                raw_items = item.get("openai_items")
                if isinstance(raw_items, list) and raw_items:
                    inp.extend(raw_items)
                    continue
                if item.get("text"):
                    inp.append({"type": "message", "role": "assistant", "content": item["text"]})
                for tc in item.get("tool_calls") or []:
                    inp.append(
                        {
                            "type": "function_call",
                            "call_id": tc["id"],
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"]),
                        }
                    )
            elif role == "tool_results":
                for r in item["results"]:
                    inp.append({"type": "function_call_output", "call_id": r["id"], "output": r["content"]})

        tools_payload = [
            {"type": "function", "name": t["name"], "description": t["description"], "parameters": t["parameters"]}
            for t in self.tools
        ]
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": "\n\n".join(sys_parts),
            "input": inp,
            "tools": tools_payload,
        }
        if tool_choice == "none" and tools_payload:
            body["tool_choice"] = "none"
        if self.prompt_cache_key:
            body["prompt_cache_key"] = self.session_id
        if self.encrypted_reasoning:
            body["include"] = ["reasoning.encrypted_content"]
        if self.max_tokens is not None:
            body["max_output_tokens"] = self.max_tokens
        if effort == "off":
            body["reasoning"] = {"effort": "none"}
        elif effort is not None:
            body["reasoning"] = {"effort": effort}

        raw = await asyncio.to_thread(
            self._post,
            f"{self.base_url}/responses",
            {"Authorization": f"Bearer {self.api_key}"},
            body,
        )
        texts, thinks, calls, preserved = [], [], [], []
        for item in raw.get("output") or []:
            itype = item.get("type")
            if itype == "message":
                for part in item.get("content") or []:
                    if part.get("type") in ("output_text", "text") and part.get("text"):
                        texts.append(part["text"])
            elif itype == "reasoning":
                for s in item.get("summary") or []:
                    if s.get("text"):
                        thinks.append(s["text"])
            elif itype == "function_call":
                call_id = item.get("call_id") or item.get("id") or f"fc_{uuid.uuid4().hex[:8]}"
                item = {**item, "call_id": call_id}
                calls.append(
                    {
                        "id": call_id,
                        "name": item.get("name") or "",
                        "arguments": parse_tool_args(item.get("arguments")),
                    }
                )
            if itype in ("message", "reasoning", "function_call"):
                preserved.append(item)
        u = raw.get("usage") or {}
        cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        in_tot = int(u.get("input_tokens") or 0)
        usage = build_usage(
            max(0, in_tot - cached),
            cached,
            int(u.get("output_tokens") or 0),
            u.get("cost"),
            reasoning_tok=int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0),
        )
        status = raw.get("status")
        incomplete_reason = (raw.get("incomplete_details") or {}).get("reason")
        api_error = None
        if status == "failed":
            api_error = str((raw.get("error") or {}).get("message") or "OpenAI response failed")
        elif status == "incomplete" and incomplete_reason != "max_output_tokens":
            api_error = f"OpenAI response incomplete: {incomplete_reason or 'unknown'}"
        return {
            "text": "\n".join(texts) or None,
            "reasoning": "\n".join(thinks) or None,
            "openai_items": preserved or None,
            "tool_calls": calls,
            "usage": usage,
            "stop_reason": incomplete_reason or status,
            "truncated": status == "incomplete" and incomplete_reason == "max_output_tokens",
            "api_error": api_error,
        }

    async def _complete_google(
        self,
        history: list[dict[str, Any]],
        *,
        tool_choice: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        sys_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        provider_fc_ids: set[str] = set()
        for item in history:
            role = item["role"]
            if role == "system":
                sys_parts.append(item["text"])
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": item["text"]}]})
            elif role == "assistant":
                raw_parts = item.get("google_parts")
                if isinstance(raw_parts, list) and raw_parts:
                    parts = list(raw_parts)
                    for p in parts:
                        fc = p.get("functionCall") if isinstance(p, dict) else None
                        if isinstance(fc, dict) and isinstance(fc.get("id"), str) and fc["id"]:
                            provider_fc_ids.add(fc["id"])
                else:
                    parts = []
                    if item.get("text"):
                        parts.append({"text": item["text"]})
                    for tc in item.get("tool_calls") or []:
                        fc_obj: dict[str, Any] = {"name": tc["name"], "args": tc["arguments"]}
                        pid = tc.get("provider_id")
                        if isinstance(pid, str) and pid:
                            fc_obj["id"] = pid
                            provider_fc_ids.add(pid)
                        parts.append({"functionCall": fc_obj})
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool_results":
                resp_parts = []
                for r in item["results"]:
                    fr: dict[str, Any] = {"name": r["name"], "response": {"output": r["content"]}}
                    if r.get("id") in provider_fc_ids:
                        fr["id"] = r["id"]
                    resp_parts.append({"functionResponse": fr})
                contents.append({"role": "user", "parts": resp_parts})
        contents = _merge_user_turns(contents, "parts")

        gen_cfg: dict[str, Any] = {}
        if self.max_tokens is not None:
            gen_cfg["maxOutputTokens"] = self.max_tokens
        if effort == "off":
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        elif effort is not None:
            gen_cfg["thinkingConfig"] = {
                "includeThoughts": True,
                "thinkingLevel": _GOOGLE_THINKING_LEVELS.get(effort, "HIGH"),
            }

        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": "\n\n".join(sys_parts)}]},
            "contents": contents,
            "tools": [{"functionDeclarations": self.tools}],
        }
        if tool_choice == "none" and self.tools:
            body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
        if gen_cfg:
            body["generationConfig"] = gen_cfg

        raw = await asyncio.to_thread(
            self._post,
            f"{self.base_url}/models/{self.model}:generateContent",
            {"x-goog-api-key": self.api_key},
            body,
        )
        candidates = raw.get("candidates") or []
        if not candidates:
            block = (raw.get("promptFeedback") or {}).get("blockReason")
            return {
                "text": None,
                "reasoning": None,
                "google_parts": None,
                "tool_calls": [],
                "usage": build_usage(0, 0, 0, None),
                "stop_reason": block or "NO_CANDIDATES",
                "truncated": False,
                "api_error": f"Google response returned no candidates ({block or 'empty'})",
            }
        cand = candidates[0]
        parts_out = (cand.get("content") or {}).get("parts") or []
        texts, thinks, calls = [], [], []
        for i, p in enumerate(parts_out):
            if p.get("thought") and p.get("text"):
                thinks.append(p["text"])
            elif p.get("text"):
                texts.append(p["text"])
            elif p.get("functionCall"):
                fc = p["functionCall"]
                provider_id = fc.get("id")
                has_provider_id = isinstance(provider_id, str) and bool(provider_id)
                call_entry: dict[str, Any] = {
                    "id": provider_id if has_provider_id else f"gc_{uuid.uuid4().hex[:8]}",
                    "name": fc.get("name") or "",
                    "arguments": parse_tool_args(fc.get("args")),
                }
                if has_provider_id:
                    call_entry["provider_id"] = provider_id
                calls.append(call_entry)
        u = raw.get("usageMetadata") or {}
        cached = int(u.get("cachedContentTokenCount") or 0)
        p_tok = int(u.get("promptTokenCount") or 0)
        usage = build_usage(
            max(0, p_tok - cached),
            cached,
            int(u.get("candidatesTokenCount") or 0),
            None,
            reasoning_tok=int(u.get("thoughtsTokenCount") or 0),
        )
        finish_reason = cand.get("finishReason")
        api_error = None if finish_reason in (None, "STOP", "MAX_TOKENS") else f"Google response stopped: {finish_reason}"
        return {
            "text": "\n".join(texts) or None,
            "reasoning": "\n".join(thinks) or None,
            "google_parts": parts_out or None,
            "tool_calls": calls,
            "usage": usage,
            "stop_reason": finish_reason,
            "truncated": finish_reason == "MAX_TOKENS",
            "api_error": api_error,
        }
