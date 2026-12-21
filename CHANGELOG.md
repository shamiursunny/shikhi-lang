# Changelog

## 0.4.0

Engineering-hardening release. The `.ai` language is source-compatible with 0.3.x except where noted under **Breaking**.

### Breaking
- **Unknown or malformed options are now syntax errors.** Previously a mistyped option (e.g. `epohcs 3`) or a bad value (`epochs abc`) was silently ignored and the default used. Stray trailing words in `knowledge`, `merge`, `publish`, `export`, `lowbit`, `clean`, `report`, `quiz`, `load`, `download` and `agent make` are rejected too. Run `shikhi run file.ai --check` to find them.
- A lone `word:` line is an ignored section label; other lines ending in `:` are no longer silently skipped.
- The module `shikhi.py` is now the package `src/shikhi/`. Install with `pip install -e .`; `python shikhi.py` no longer exists (use `shikhi` or `python -m shikhi`). Old names (`shikhi.State`, `shikhi.parse_statement`, `shikhi.do_*`, …) are still re-exported, but monkeypatching them no longer affects internals; patch the defining module instead.
- Missing API keys for `agent` providers now fail immediately instead of sending an unauthenticated request.
- Training and inference of **chat-template models** tokenise the rendered template text (see Fixed).

### Fixed
- **Bangla text corruption:** any string containing `\\` was decoded through a byte codec and turned into mojibake. Strings now use explicit escapes (`\"`, `\\`, `\n`, `\t`; other backslashes stay literal, so Windows paths work).
- **Train/inference mismatch:** models with a chat template were trained on that template but queried with the Alpaca prompt. Inference now uses the same template.
- Chat-template tokenisation no longer depends on the return type of `apply_chat_template(tokenize=True)`, which changed in Transformers 5 (mapping instead of list).
- `export`/`quantize` created parent directories before validating the output filename.
- Low-bit llama.cpp engine was rebuilt on every call; it is now cached.
- Resume option validation (`resume ""`) and boolean-as-integer settings are rejected.

### Added
- Package layout (`src/shikhi/`), single-source version, `py.typed`, `python -m shikhi`.
- Located errors with column carets, "did you mean" hints, stable error codes and exit codes (`0/1/2/3/130`); `--check` reports every syntax error, not just the first.
- `--json` output, `--log-level`, `--workdir`, and `shikhi doctor`.
- `.jsonl` datasets; `download ... revision "<rev>"` for reproducible Hugging Face pulls.
- Safety: dataset size/row limits (`SHIKHI_MAX_DATA_MB`, `SHIKHI_MAX_ROWS`), atomic never-overwrite writes, symlink-escape rejection, HTTPS-only agent calls with bounded responses and retries, configurable subprocess timeouts.
- `publish` writes `shikhi_publish_manifest.json` with SHA-256 of every file.
- Tests: 120+ (was 67), opt-in live CPU smoke test, CI for lint, tests on Python 3.10–3.13, build, dependency audit and CodeQL.
- Documentation set: language reference, operations, validation, security, contributing.

### Not changed
- `real_train` and the TPU/GPU/CPU routing are carried over from 0.3.0 unmodified apart from error classes. They have **not** been re-run on hardware for 0.4.0.


## 0.3.0-dev1

- Add English and Bangla clean / পরিষ্কার commands for empty-row removal, exact duplicate removal and maximum character-length filtering.
- Add English and Bangla report / প্রতিবেদন commands for dataset quality summaries.
- Make two-way dataset splits seeded and shuffled.
- Add three-way train/validation/test splits with explicit reproducible seed.
- Add standard-library regression tests for the new data-preparation behaviour.
- Add configurable Trainer checkpoint intervals, retention limits and automatic/manual resume selection.
- Add optional validation-dataset wiring and reproducible Trainer seed configuration.
- Add chat-template-aware supervised fine-tuning with prompt-token loss masking; retain full-sequence training for text-only corpora.
- Add configurable maximum sequence length and gradient accumulation.
- Add checkpoint run manifests with model, configuration and dataset fingerprints; reject unsafe resume attempts.
- Evaluate the validation set during training, select the best validation-loss checkpoint, and persist training/validation metrics including perplexity.
- Reduce save/evaluation intervals for small validation datasets so short runs still produce evaluation checkpoints.
- Add saved-adapter loading, full-precision merge, GGUF conversion through local llama.cpp, GGUF quantisation and inference smoke-test commands.
- Add Hugging Face dataset split downloads with optional row limits and source/licence metadata capture.
- Add JSON final-evaluation reports with explicit metric limitations.
- Record dataset fingerprint, Python/PyTorch/Transformers versions and training configuration in adapter metadata.
- Add an end-to-end .ai preview example and CI syntax/plan checks.

This is a development milestone, not a stable release. CI validates parser behaviour, data operations, mocked training control flow and mocked GGUF command wiring. A live model-training run and real GGUF conversion/quantisation on a specific Kaggle runtime have not been independently executed in this development cycle. Hosted serving, API deployment and additional task-specific evaluation suites remain future work.
