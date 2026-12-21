# Operating Shikhi

## Exit codes

| Code | Meaning | Error code(s) |
|---|---|---|
| 0 | success | |
| 1 | runtime, data, configuration or security error | `E_RUNTIME` `E_DATA` `E_CONFIG` `E_SECURITY` |
| 2 | syntax or command-line usage error | `E_SYNTAX` |
| 3 | missing optional dependency or external tool | `E_DEPENDENCY` |
| 130 | interrupted (Ctrl-C) | |

## Machine-readable output

`--json` prints one JSON object on stdout for success:
`{"ok": true, "version": "...", "mode": "run|plan|check", "mission": "...", "steps": [{"kind": "...", "message": "..."}]}`.
On failure it prints `{"ok": false, "errors": [{"code","message","line","column","source","hint"}]}` to **stderr**. `--check` lists every syntax error (up to 20).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `SHIKHI_MAX_DATA_MB` | 256 | maximum size of one dataset file |
| `SHIKHI_MAX_ROWS` | 2000000 | maximum rows per dataset |
| `SHIKHI_SUBPROCESS_TIMEOUT` | 7200 | seconds allowed for GGUF convert/quantise |
| `SHIKHI_AGENT_TIMEOUT` | 120 | seconds per helper-model request |
| `SHIKHI_MAX_AGENT_BYTES` | 4194304 | maximum helper-model response size |
| `LLAMA_CPP_DIR` | unset | llama.cpp checkout for `export` / `quantize` |
| `BITNET_RUNNER` | unset | path to BitNet.cpp `run_inference.py` |
| `GROQ_API_KEY` `GEMINI_API_KEY` `OPENAI_API_KEY` | unset | helper-model providers |

Invalid values fail loudly instead of being ignored. API keys are read from the environment only and are never written to logs, reports or adapters.

## Files Shikhi writes

All paths are relative to the working directory. Absolute paths, `..`, symlink escapes and overwrites are refused.

| Path | Written by |
|---|---|
| `.shikhi/trained_adapter/`, `.shikhi/checkpoints/` | `teach` (adapter metadata includes dataset SHA-256, library versions, configuration) |
| `--to` / `publish` directory (+ `shikhi_publish_manifest.json`) | `publish` |
| merge directory, `.gguf` files | `merge`, `export`, `quantize` |
| `save "file.json"` | `quiz` report |
| `NAME.csv`, `suggested.ai` | `agent make`, `agent suggest` |

On ephemeral hosts (Kaggle, CI) keep `.shikhi/` on persistent storage if you need resumable training.

## Docker (core interpreter)

```bash
docker build -t shikhi .
docker run --rm -v "$PWD":/work shikhi run examples/test.ai --plan
```

The image contains only the standard-library core (no ML stack) and runs as a non-root user. Training needs a GPU-capable image you build yourself.

## CI usage

```yaml
- run: pip install shikhi-lang   # or: pip install -e .
- run: shikhi run pipeline.ai --check --json
```

Gate pull requests on `--check` (exit 2 on syntax errors) and review `--plan --json` output before approving live runs.

## Logging

`--log-level info` logs each executed line to stderr; `debug` adds tracebacks for unexpected internal failures that are otherwise reported as `E_RUNTIME`.
