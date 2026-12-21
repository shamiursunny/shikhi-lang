# Shikhi language reference (0.4.0)

## Lexical rules

- One statement per line. Leading whitespace is ignored.
- `# comment` runs to the end of the line; `#` inside a double-quoted string is text.
- A line consisting of one word ending in `:` (for example `training:`) is a section label and is ignored.
- Strings use double quotes. Escapes: `\"`  `\\`  `\n`  `\t`. Any other backslash is kept literally, so `"data\new.csv"` is **not** a newline; prefer forward slashes in paths.
- Commas after names and values are optional separators. Keywords are case-insensitive. Bangla and English keywords are interchangeable in the same program.
- Dataset names, and other handles, may contain only letters, digits, `_` and `-`.
- Unknown commands, unknown options, wrongly-typed values, duplicated `teach` options and stray words are **syntax errors**, reported with line, column and, when close, a suggestion.

## Data

Records are dictionaries of strings. A dataset must have **`instruction` and `output`** columns (optional `input`, `system`), or **exactly one `text`** column.

Supported files: `.csv` `.tsv` (UTF-8, header row), `.json` (list of objects), `.jsonl` (one object per line), `.txt` `.md` (paragraphs separated by blank lines become `text` rows). Limits: 256 MB per file and 2,000,000 rows by default (`SHIKHI_MAX_DATA_MB`, `SHIKHI_MAX_ROWS`).

### knowledge / তথ্য
`knowledge "file.csv" [named NAME]` Load a file. `NAME` defaults to the sanitised file name. Reads local files in `--plan` mode.

### download / ডাউনলোড
`download "org/dataset" [split train] named NAME [limit N] [revision "REV"]`
Requires the `datasets` package. No network in `--plan`/`--check`. Records source, split, revision and reported licence. A reported licence is not a legal assessment; review it yourself. Pin `revision` for reproducibility.

### clean / পরিষ্কার
`clean NAME remove_empty` · `clean NAME remove_duplicates` · `clean NAME max_chars N`

### report / প্রতিবেদন
`report NAME` Rows, columns, empty cells, duplicates, characters.

### divide / ভাগ
`divide SOURCE 80/20 into train, test [seed N]` or `divide SOURCE 80/10/10 into train, valid, test [seed N]`. Percentages must be positive integers summing to 100. Shuffling is deterministic for a given seed (default 42). Every split gets at least one row or the command fails.

## Models

### brain / মস্তিষ্ক
`brain "org/model"` Select the base model (a single identifier, no spaces).

### teach / শেখাও
`teach brain with DATASET [options]`. Defaults in brackets.

| Option | Meaning |
|---|---|
| `epochs N` / `N epochs` / `for N epochs` / `N বার` | 1–100 [3] |
| `lora N` | LoRA rank 1–256 [16] |
| `bits N` / `বিট N` | 4, 8, 16 or 32 [4] |
| `lr X` | learning rate, 0 < X ≤ 1 [0.0002] |
| `batch N` | per-device batch 1–1024 [2] |
| `device auto\|cpu\|gpu\|tpu` | [auto]; `tpu` fails fast if TorchTPU is unusable |
| `validation NAME` | separate validation dataset; best-validation checkpoint is kept |
| `save_steps N`, `keep_checkpoints N` | checkpoint interval [200] and retention [3] |
| `resume auto\|none\|PATH` | [auto]; manual paths must be inside `.shikhi/checkpoints` |
| `seed N` | trainer seed [42] |
| `max_length N` | token truncation 8–131072 [1024] |
| `grad_accum N` | gradient accumulation 1–1024 [1] |

Hardware rules: CPU = `bits 32` only; 4/8-bit need CUDA + bitsandbytes; 16-bit needs CUDA or TPU; TPU accepts 16/32 only. Instruction/output rows use the model's chat template when it has one (prompt tokens masked from the loss); otherwise a documented `### Instruction / ### Response` fallback. Output goes to `.shikhi/trained_adapter`; an existing one is never overwritten. Checkpoints carry a manifest (model, config, dataset hashes) and mismatched resumes are refused.

### quiz / পরীক্ষা
`quiz brain on DATASET [save "reports/eval.json"]` Greedy-decodes every row and reports exact match and whitespace-token F1. These are overlap metrics, not semantic quality. The JSON report records version, base model, dataset and metrics, and is never overwritten.

### load · merge · export · quantize · smoke_test
- `load "adapter_dir" [base "org/model"]` base is read from the adapter's `shikhi_model.json` when omitted.
- `merge [brain] [to "dir"]` reloads the base model in full precision, merges, saves a standalone model (default `merged_model`).
- `export [brain] format gguf [precision f16|bf16|f32] to "model.gguf"` needs `LLAMA_CPP_DIR`.
- `quantize "in.gguf" to q4_k_m "out.gguf"` types: Q2_K Q3_K_M Q4_0 Q4_K_M Q5_K_M Q6_K Q8_0; needs a built `llama-quantize` under `$LLAMA_CPP_DIR/build/bin`.
- `smoke_test [brain] ["prompt"]` one short generation.

### publish / প্রকাশ
`publish brain [to "dir"]` (default `shikhi_output`) copies the adapter and writes `shikhi_publish_manifest.json` with a SHA-256 for every file. Refuses to overwrite.

### talk / কথা
`talk "question"` Uses the low-bit backend if one is configured, otherwise the trained/loaded adapter.

### lowbit / লোবিট
`lowbit "model.gguf" precision 2 backend llamacpp device cpu|gpu` (needs `llama-cpp-python`) or `lowbit "model.gguf" precision 1.58 backend bitnet device cpu` (needs `BITNET_RUNNER`). Inference only; Shikhi does not quantise for you and does not validate tensor formats.

## Utilities

- `mission "text"` sets the goal shown in reports.
- `show NAME` / `show mission` inspects state. `help` prints command help.
- `agent "pollinations|groq|gemini|openai"`, then `agent make N examples about "topic" named NAME` or `agent suggest`. Sends your topic/mission to a third-party API (HTTPS, max 3 attempts, response size capped). Hosted providers need `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY`. Output files are never overwritten; generated data and programs must be reviewed before use. `--plan` makes no network call.

## Execution modes

| Mode | Parses | Reads local data | Network / training / writes |
|---|---|---|---|
| `--check` | yes (all errors reported) | no | no |
| `--plan` | yes | yes | no |
| (default) | yes | yes | **yes** |
