# Changelog

## 0.3.0-dev1

- Add English and Bangla clean / পরিষ্কার commands for empty-row removal, exact duplicate removal and maximum character-length filtering.
- Add English and Bangla report / প্রতিবেদন commands for dataset quality summaries.
- Make two-way dataset splits seeded and shuffled.
- Add three-way train/validation/test splits with explicit reproducible seed.
- Add standard-library regression tests for the new data-preparation behaviour.
- Add configurable Trainer checkpoint intervals, retention limits and automatic/manual resume selection.
- Add optional validation-dataset wiring and reproducible Trainer seed configuration.
- Add chat-template-aware supervised fine-tuning with prompt-token loss masking; retain full-sequence training for text-only corpora.\n- Add configurable maximum sequence length and gradient accumulation.\n- Add checkpoint run manifests with model, configuration and dataset fingerprints; reject unsafe resume attempts.\n- Evaluate the validation set during training, select the best validation-loss checkpoint, and persist training/validation metrics including perplexity.\n- Reduce save/evaluation intervals for small validation datasets so short runs still produce evaluation checkpoints.\n- Add saved-adapter loading, full-precision merge, GGUF conversion through local llama.cpp, GGUF quantisation and inference smoke-test commands.\n- Add Hugging Face dataset split downloads with optional row limits and source/licence metadata capture.\n- Add JSON final-evaluation reports with explicit metric limitations.
- Record dataset fingerprint, Python/PyTorch/Transformers versions and training configuration in adapter metadata.
- Add an end-to-end .ai preview example and CI syntax/plan checks.

This is a development milestone, not a stable release. CI validates parser behaviour, data operations, mocked training control flow and mocked GGUF command wiring. A live model-training run and real GGUF conversion/quantisation on a specific Kaggle runtime have not been independently executed in this development cycle. Hosted serving, API deployment and additional task-specific evaluation suites remain future work.
