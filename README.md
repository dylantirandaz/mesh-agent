# mesh-agent

Minimal stateless terminal coding agent on the Python 3 standard library.

## Usage

```bash
mesh-agent --config config.json --session-dir ./sessions < prompt.txt > events.jsonl
```

Model config JSON (`provider`: `openrouter`, `openai`, `anthropic`, `tinker`, or `google`):

```json
{
  "provider": "openrouter",
  "model": "moonshotai/kimi-k3.1-pro",
  "baseUrl": "https://openrouter.ai/api/v1",
  "apiKey": "your-api-key",
  "effort": "high"
}
```

Optional keys:

| Key | Default | Description |
| --- | --- | --- |
| `effort` | provider default | Reasoning effort (`off`, `minimal`, `low`, `medium`, `high`, ...). |
| `maxTokens` | provider default | Output token limit per model response. |
| `outputCap` | `16384` | Bytes of tool output kept inline; larger outputs are saved under `<session-dir>/outputs`. |
| `compactThresholdTok` | `180000` (`50000` for `tinker`) | Context size in tokens that triggers compaction. |
| `maxTurns` | unlimited | Positive integer turn limit; omitted or `0` means no limit. Negative values are rejected. |
| `requestTimeout` | `900` | Seconds to wait for each model HTTP request (slow high-reasoning calls need headroom). |
| `encryptedReasoning` | `true` | `openai` only: request `reasoning.encrypted_content`. Set `false` for Responses-compatible endpoints that reject it; raw output items are still replayed. |

### Flags

| Flag | Description |
| --- | --- |
| `--version` | Print the package version and exit. |
| `--config` | Path to JSON model configuration file (required). |
| `--session-dir` | Directory for the append-only native session transcript and spilled tool outputs. |

## Tools

| Tool | Purpose |
| --- | --- |
| `bash` | One-shot, non-interactive command with combined output and exit code. `timeout_s` defaults to 120 and accepts any positive value, so long builds or scans can run in the foreground. |
| `terminal` | Named persistent PTY sessions (POSIX only) for interactive programs: `start`, `send` literal input, `poll` new output, `stop`. All sessions are terminated when the run ends, whatever the outcome. |
| `read`, `edit`, `write` | Line-numbered reads, unique exact-substring edits, and atomic whole-file writes, locally or over SSH via `host`. |

### Local document edits

Mesh applies independent edits to the same local file in one assistant turn
against the same original text. For example, two calls can swap the labels
“Open” and “Save” without finding a duplicate halfway through. Mesh checks
every edit before saving the file once. An ambiguous match, overlapping
changes, or a competing whole-file write leaves that document untouched.
Changes to other files can succeed independently. A read in the same turn
sees the result after the save attempt. The first edit result includes
a short preview of the saved text. Additional edits in the same batch get a
confirmation without repeating the preview.

For dependent changes, use one edit call with an ordered `edits` array.
Each entry sees the previous entry's result. Supply the replacement string
explicitly, including `""` for an intentional deletion. LF-only edits follow
the document's existing line endings. An explicit CR or CRLF is literal.
Whole-file writes preserve the supplied text as written.

After a local read or save, Mesh checks the file contents before overwriting
that revision. If another editor changed the file, read it again and review
the changes. Unchanged bytes leave the file and its timestamp alone. These
checks cover structured local file tools. They do not coordinate shell or
remote writes. An external program can still change the file between the
last check and the filesystem rename. Mesh creates files with an exclusive
rename on Windows. On POSIX it uses a same-directory hard link, with an
exclusive rename fallback on Linux and macOS. Creation fails safely if
neither operation is supported. Existing files retain their POSIX owner,
group and permission bits. Extended metadata such as ACLs and xattrs may
change when a file is replaced.

## Long runs

- **Compaction.** Once a request reaches `compactThresholdTok`, the model writes a structured operational state (objective and scope, findings and credentials, hypotheses, completed actions, artifacts, failed approaches, submission and verification state, next steps). The system prompt, the original task, and the most recent messages are kept verbatim, and tool calls are never separated from their results. Another compaction waits until several new messages have accrued. If summarization fails, or the provider reports a context overflow, a deterministic digest and trimmed tool outputs (full text saved under `<session-dir>/outputs`) shrink the context instead. Whenever history is rewritten this way, raw OpenAI reasoning items are dropped from it, because they only replay after their original prefix. The append-only transcript always keeps every message.
- **Output limit.** When a response is cut off at the output token limit, its visible text is kept, incomplete tool calls are discarded without running, and the model is asked to continue in smaller pieces. After 3 consecutive continuations a further cutoff fails the run.

## Outputs

Standard output emits one JSON event per line (`start`, `message`, `tool_call`, `tool_result`, `error`, `end`). Compaction summaries are emitted as `message` events so their token usage is reported.

The run succeeds only when the model finishes with a normal final reply. Model errors, repeated output cutoffs, reaching a configured `maxTurns` limit, and cancellation (SIGINT/SIGTERM) end with `{"type": "end", "is_error": true}` and exit status 1; success ends with `"is_error": false` and exit status 0.

When `--session-dir` is set, the append-only native transcript is saved under `<session-dir>/<timestamp>_<id>.jsonl`.

## Development

```bash
uv run pytest
uv run python scripts/build_zipapp.py dist/mesh-agent
```
