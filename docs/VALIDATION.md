# Validation status

This page separates what automated tests prove from what only real hardware can.

## Proven by automated tests (every CI run)

Lexer and parser behaviour, error locations, dataset loading/cleaning/splitting and limits, safe path and overwrite rules, atomic writes, CLI modes and exit codes, JSON output, publish manifests, chat-template prompt construction, low-bit dispatch, configuration validation, and mocked control flow of training (`scripts/simulate_training.py`) and low-bit inference (`scripts/simulate_lowbit.py`).

## Not proven by CI (needs you, on real hardware)

The simulators mock torch, CUDA and the Hugging Face stack. They validate Shikhi's branching, not real model quality, driver compatibility, memory use or throughput. Specifically unverified for 0.4.0:

| # | Check | How |
|---|---|---|
| 1 | CPU training end to end | `SHIKHI_LIVE=1 python -m pytest tests/live -m live -v` (downloads `sshleifer/tiny-gpt2`) |
| 2 | GPU training with your intended QLoRA/bitsandbytes config | run your program; record versions with `shikhi doctor` |
| 3 | TPU workflow still works | `python scripts/tpu_smoke_test.py`, then a small `device tpu` program |
| 4 | Interrupt and resume | stop a run mid-training; rerun with `resume auto`; confirm it resumes from the checkpoint |
| 5 | Merge a real adapter and compare outputs before/after | `merge`, then `smoke_test` on both |
| 6 | GGUF convert + quantise with a pinned llama.cpp revision | `export`, `quantize`, then load the file in llama.cpp |
| 7 | Chat-template model round trip | train a model that ships a chat template (e.g. an instruct model) and confirm answers use the template |

Item 7 matters in 0.4.0: inference now renders the same template used in training, and chat-template tokenisation was reimplemented to be Transformers-5-safe. Both are covered by unit tests with fake tokenizers but have not run against a real tokenizer.

## Recording a result

For each check, record: date, hardware and driver, Python, `shikhi doctor` output, model id and revision, the `.ai` file, and pass/fail. Keep records in `docs/validation-log/` (one file per run). Only then update the status table in the README. Do not generalise a result beyond the exact configuration tested.
