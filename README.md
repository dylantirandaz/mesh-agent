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

### Flags

| Flag | Description |
| --- | --- |
| `--version` | Print the package version and exit. |
| `--config` | Path to JSON model configuration file (required). |
| `--session-dir` | Directory for the append-only native session transcript and spilled tool outputs. |

## Outputs

Standard output emits one JSON event per line (`start`, `message`, `tool_call`, `tool_result`, `error`, `end`).
When `--session-dir` is set, the append-only native transcript is saved under `<session-dir>/<timestamp>_<id>.jsonl`.

## Development

```bash
uv run pytest
uv run python scripts/build_zipapp.py dist/mesh-agent
```
