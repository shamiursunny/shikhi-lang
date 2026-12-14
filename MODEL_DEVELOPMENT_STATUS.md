# Shikhi 0.3.0 — real model-development evidence

**Evidence source:** Maintainer-supplied Kaggle notebook `shikhi-test-01.ipynb` and its saved outputs.  
**Evidence review:** 2026-12-12.  
**Scope:** This document reports recorded outputs; the notebook was not rerun while preparing this report.

## Executive status

Shikhi 0.3.0 completed a real, small LoRA fine-tuning smoke test on a Kaggle Tesla T4 GPU. The run saved and published an adapter, and the published adapter was subsequently reloaded successfully.

This establishes that the training and adapter-artifact path executed in that particular environment. It does **not** establish useful learning, answer-quality improvement, generalisation, production readiness, CPU training, TPU training, or multi-GPU training.

## Recorded environment

| Component | Recorded value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA runtime | 13.0 |
| Transformers | 5.20.2 |
| PEFT | 0.21.2 |
| Datasets | 4.8.5 |
| Accelerate | 1.15.0 |
| TorchAO after correction | 0.18.0 |
| GPU | Tesla T4 (GPU 0) |
| CUDA visible | True |
| GPU count reported | 2; participation of both devices was not demonstrated |

The notebook metadata said the accelerator was disabled while its executed output reported CUDA available. The runtime output supports GPU visibility for that session, but the metadata inconsistency should be corrected in a future saved run.

## Recorded training run

- Base model: `distilgpt2`
- Dataset: `examples/sample_qa.csv`, four records
- Split: seed 42, 75/25; three training records and one test record
- Epochs: 1
- Optimiser steps: 1
- LoRA rank: 8; alpha: 16; dropout: 0.05
- Target module: `c_attn`
- Requested device: GPU
- Published adapter: `kaggle_shikhi_gpu_output`

| Metric | Recorded value |
|---|---:|
| Training runtime | 2.327 seconds |
| Samples/second | 1.289 |
| Steps/second | 0.43 |
| Training loss | 5.744 |
| Exact match on one test record | 0.000 |
| Token F1 on one test record | 0.035 |

These are smoke-test observations, not reliable performance or model-quality benchmarks. The test set contains only one example.

## Adapter artifact and inference checks

The notebook recorded the adapter configuration, weights, Shikhi metadata and tokenizer files in the published directory. It then reported a successful PEFT reload of that adapter.

A base-versus-adapter comparison over five prompts produced identical greedy decoded continuations. A separate logit comparison recorded a non-zero maximum absolute difference of 0.0268173 and a mean absolute difference of 0.00851763. The adapter therefore affected numerical outputs in that comparison, but the measured change did not produce different greedy text for those five prompts. No answer-quality improvement was demonstrated.

An earlier standalone generation attempt produced newline-only output. This failure is retained as part of the evidence rather than omitted.

## Dependency issue

The first live training attempt failed because the installed TorchAO 0.10.0 did not meet the version requirement reported by the Transformers stack. The notebook then installed TorchAO 0.18.0 with `--no-deps`, after which the recorded training run completed.

This is a successful correction in one environment, not a universal dependency recipe. A clean-session dependency lock and compatibility test remain necessary.

## Other recorded checks

- 67/67 standard tests passed in the notebook.
- Python compilation, Shikhi syntax validation and plan preview passed.
- Five virtual-GPU and four low-bit simulator checks passed; these are mocked software tests, not physical accelerator tests.
- The notebook did not establish CPU training, TPU training, or distributed multi-GPU training.
- Two visible GPUs do not prove both GPUs participated in training.

## Evidence classification

| Claim | Status |
|---|---|
| Real Shikhi GPU training completed on the recorded Tesla T4 session | Supported |
| Adapter saved, published and reloaded in that session | Supported |
| Adapter changed logits in the measured comparison | Supported |
| Fine-tuning improved answer quality | Not demonstrated |
| Model generalises to unseen examples | Not established |
| Both visible GPUs trained together | Not established |
| CPU or TPU training passed | Not established by this notebook |
| Production readiness | Not established |

## Next validation required

1. Repeat the GPU experiment in a fresh session and retain complete logs, runtime metadata and dependency versions.
2. Use a larger, documented and licensed dataset with fixed train/validation/test splits and leakage checks.
3. Audit rendered training examples, tokenisation, labels, masking, collator, optimiser settings and loss progression.
4. Compare base and adapted models with identical prompts and decoding settings on a representative held-out evaluation suite.
5. Preserve the current adapter and write any new experiment to a separate output directory.
6. Test CPU, TPU, multi-GPU, checkpoint resume, merge/export and low-bit inference as separate claims, each with its own reproducible evidence.

**Interpretation:** Shikhi 0.3.0 has demonstrated a real end-to-end GPU training and adapter-artifact smoke test in one recorded Kaggle environment. The current evidence does not justify claiming that the resulting model learned the intended task or that Shikhi is generally production-ready.
