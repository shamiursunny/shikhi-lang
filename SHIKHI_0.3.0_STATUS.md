# Shikhi 0.3.0 development status — historical snapshot

> **Historical note:** This document describes the pre-release development branch and is retained for history. Its `0.3.0.dev1` metadata and pre-release checklist are superseded by the published 0.3.0 release. For the recorded real-model experiment and current evidence boundaries, see [MODEL_DEVELOPMENT_STATUS.md](MODEL_DEVELOPMENT_STATUS.md) and [README.md](README.md). Do not use the old checklist below as the current release status.

Branch: feature/shikhi-0.3.0-end-to-end

Package version: 0.3.0.dev1

This is an experimental development branch. The default main branch and the existing 0.2.1 release baseline have not been changed.

## Implemented on this branch

- Hugging Face dataset split download with optional row limits and source/licence metadata capture.
- Dataset cleaning for null/empty rows, exact duplicates and maximum character length.
- Dataset quality reports and deterministic shuffled two-way or three-way splits.
- Chat-template-aware supervised fine-tuning, with prompt/user tokens masked from causal-language-model loss.
- Plain-text corpus training fallback.
- Separate validation dataset, validation loss/perplexity recording and best-validation-checkpoint selection.
- Configurable checkpoint interval, retention, automatic/manual resume and run-manifest checks against model/configuration/dataset fingerprints.
- Configurable maximum sequence length, gradient accumulation and random seed.
- Training, validation, environment and dataset provenance metadata in the saved adapter.
- JSON final evaluation report.
- Saved-adapter loading, full-precision model merge, local llama.cpp GGUF conversion, GGUF quantisation and inference smoke test.
- Kaggle guide and .ai examples for the new workflow.

## Automated verification

Latest verified CI run: https://github.com/shamiursunny/shikhi-lang/actions/runs/48972801909

- Python 3.10: passed.
- Python 3.11: passed.
- Python 3.12: passed.
- 67 unit tests passed in each matrix job.
- Example syntax and plan checks passed.
- Mocked training and low-bit simulation checks passed.

The simulation harness mocks model loading, CUDA and memory. It is not a physical GPU/TPU test and does not prove training quality or performance.

## Required before a stable 0.3.0 release

1. Run a live CPU training smoke test with a small model and dataset.
2. Run a live Kaggle GPU training test with the intended QLoRA/bitsandbytes configuration.
3. Re-run the supported Kaggle TPU workflow and verify it remains compatible with the new tokenisation/collation path.
4. Interrupt and resume a real training run; verify checkpoint state, optimiser state and best-checkpoint restoration.
5. Merge a real adapter into its base model and compare inference before/after merging.
6. Convert and quantise a real merged model with a pinned llama.cpp revision; load the result in a real local runtime.
7. Add broader task-specific evaluation, regression tests and a deployment/serving workflow.

Do not describe the 0.3.0 branch as production-ready until the applicable live hardware and export tests have passed. The maintainer-reported Kaggle GPU/TPU results for 0.2.1 do not automatically validate the 0.3.0 code.
