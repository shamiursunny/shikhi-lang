# Shikhi 0.3.0 Kaggle GPU Notebook Evidence Report

**Evidence source:** user-provided `shikhi-test-01.ipynb`  
**Review date:** 2026-12-12  
**Scope:** Recorded outputs in the supplied notebook. This report does not claim that the notebook was rerun during this review.

## Executive summary

The notebook records a successful, real Shikhi 0.3.0 training smoke test on a Kaggle Tesla T4 GPU. The training job completed, wrote a LoRA adapter, published the adapter, and subsequently reloaded it for inference.

This is useful evidence that the end-to-end GPU training and adapter-artifact path worked in that particular Kaggle session. It is **not** evidence of useful model learning, generalisation, production readiness, multi-GPU scaling, CPU training, or TPU training.

## Recorded environment

| Component | Notebook output |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA runtime | 13.0 |
| Transformers | 5.20.2 |
| PEFT | 0.21.2 |
| Datasets | 4.8.5 |
| Accelerate | 1.15.0 |
| TorchAO after correction | 0.18.0 |
| CUDA available | True |
| GPU 0 | Tesla T4 |
| GPU count reported by PyTorch | 2 |

The notebook metadata says `accelerator: none` and `isGpuEnabled: false`, while the executed output reports CUDA available and two GPUs. Treat this as a notebook metadata inconsistency. The executed runtime output is the evidence for GPU visibility in that session; the metadata should be refreshed on a future saved Kaggle run.

The notebook reports GPU 0 by name, but does not provide a complete per-GPU inventory or evidence that both GPUs participated in training.

## Training program and data

The recorded Shikhi program used:

- Mission: `Shikhi 0.3.0 physical Kaggle GPU validation`
- Dataset: `examples/sample_qa.csv`
- Dataset size: 4 rows with `instruction` and `output` columns
- Split: seed 42, 75/25, giving 3 training rows and 1 test row
- Base model: `distilgpt2`
- Epochs: 1
- Recorded training steps: 1
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Target module: `c_attn`
- Requested device: GPU
- Published output directory: `kaggle_shikhi_gpu_output`

The run output recorded:

| Metric | Recorded value |
|---|---:|
| Training runtime | 2.327 seconds |
| Training samples/second | 1.289 |
| Training steps/second | 0.43 |
| Training loss | 5.744 |
| Epoch | 1 |
| Exact match on one test example | 0.000 |
| Token F1 on one test example | 0.035 |

These values describe a one-step run on three training examples. They must not be interpreted as a robust benchmark or a reliable estimate of model quality.

## Dependency issue observed

The first training attempt failed with a TorchAO compatibility error. The notebook reports that the installed TorchAO 0.10.0 was rejected because the installed Transformers stack required a version above 0.16.0. The notebook then installed TorchAO 0.18.0 using `--no-deps`, after which the recorded training run completed.

This documents a successful correction in this specific runtime only. It does not establish a universally compatible dependency set. Future setup guidance should pin and test a complete package combination in a clean Kaggle session rather than assume that upgrading TorchAO with `--no-deps` is safe in every environment.

## Artifact evidence

The notebook confirms that both `.shikhi/trained_adapter` and `kaggle_shikhi_gpu_output` existed after training. The published directory contained:

- `adapter_config.json`
- `adapter_model.safetensors`
- `shikhi_model.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `README.md`

The notebook then loaded the published adapter with PEFT and reported `PUBLISHED ADAPTER RELOAD: SUCCESS`. This is evidence of artifact creation and reload in that session. It is not an independent clean-machine portability test.

## Inference and learning diagnostics

An initial inference prompt, `What is artificial intelligence?`, generated 40 newline tokens. That output is a poor generation result and should not be hidden.

A later base-versus-adapter comparison used the same deterministic decoding settings for both models. Across five prompts, the decoded continuations were identical between the base model and the adapted model.

The notebook also measured a numerical difference between base and adapter logits:

| Diagnostic | Recorded value |
|---|---:|
| Maximum absolute logit difference | 0.0268173218 |
| Mean absolute logit difference | 0.00851762947 |
| Difference L2 norm | 7.2002253532 |
| Base logits L2 norm | 48335.50390625 |
| Relative difference | 0.00014896349 |
| Maximum next-token probability difference | 0.0009884238 |
| Base next-token top probability | 0.1648435891 |
| Adapter next-token top probability | 0.1658320129 |

The adapter therefore changed numerical model outputs; it was not simply absent from the loaded model. However, the same greedy token sequences were produced for the five tested prompts. A numerical change alone does not demonstrate better answers. The notebook does not establish useful learning or generalisation.

## Test and simulator evidence

The notebook records:

- 67/67 standard test cases passing.
- Python compilation passing.
- Shikhi `.ai` syntax validation passing.
- `--plan` completing as a preview without training or network calls.
- Five mocked virtual-GPU scenarios passing.
- Four mocked low-bit scenarios passing.

The simulator outputs explicitly describe mocked model loading, CUDA, and memory behaviour. These are software-path tests, not physical GPU measurements. The low-bit results likewise do not establish real 1-bit or 2-bit model execution on hardware.

## Multi-GPU, CPU, and TPU limits

- **Multi-GPU:** PyTorch reported two visible GPUs, but the notebook does not prove that both devices were used by the training process. It contains no distributed launch evidence, world-size/rank record, per-GPU utilisation, or measured two-GPU throughput.
- **CPU:** No real CPU training benchmark is recorded. Mocked CPU scenarios are not physical CPU training.
- **TPU:** The notebook's TPU audit found neither `torch_tpu` nor `torch_xla` installed and found no `torch.tpu` API in that GPU session. This means no TPU was available in this session; it does not disprove a separate TPU run performed in another environment. No physical TPU training result is contained in this notebook.

## Evidence classification

| Claim | Status | Reason |
|---|---|---|
| Shikhi 0.3.0 completed a Kaggle GPU training run | Supported for this recorded session | Training output reports completion on a CUDA-enabled Tesla T4 runtime |
| LoRA adapter was saved and published | Supported for this recorded session | Files and output directories were listed |
| Published adapter reloaded | Supported for this recorded session | Notebook reports successful PEFT adapter reload |
| Adapter numerically changes logits | Supported for the measured prompt | Non-zero logit differences were recorded |
| Adapter improves answer quality | Not established | Five greedy outputs were identical; tiny evaluation set and weak metrics |
| Two GPUs trained together | Not established | No distributed training evidence |
| CPU training works | Not established | No physical CPU training run |
| TPU training works | Not established by this notebook | No TPU backend was present in this session |
| Real 1-bit/2-bit hardware execution works | Not established | Low-bit tests were mocked |

## Recommended next validation

1. Repeat the GPU run in a fresh Kaggle session and save the complete notebook outputs, package versions, GPU inventory, and corrected Kaggle accelerator metadata.
2. Use a larger, documented dataset with a fixed train/validation/test split and leakage checks. Record dataset provenance and licence.
3. Add a controlled baseline-versus-adapter evaluation using the same model revision, prompts, decoding parameters, and evaluation code. Report both quantitative metrics and representative outputs.
4. Capture loss progression over enough optimiser steps to assess whether training is behaving sensibly.
5. Benchmark one GPU first. Only claim two-GPU training after a real distributed launch and per-rank/device evidence.
6. Treat CPU and TPU as separate experiments with their own recorded environments. Do not infer either result from simulator output or GPU visibility.
7. Keep benchmark outputs separate from the original adapter and the released Shikhi 0.3.0 source.

## Reproducibility note

This report is a review of the saved outputs in the supplied notebook. The original notebook itself was not added to this repository by this change, and the experiments were not rerun as part of preparing this report. The recorded results are therefore attributed to the supplied notebook, not presented as a new CI result or a fresh independent reproduction.
