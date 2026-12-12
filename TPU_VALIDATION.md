# Shikhi 0.2.1 hardware validation record

## Implementation

- Added `device tpu` to the `teach` DSL options.
- Added a TorchTPU device probe that performs and materialises a 2x2 matrix operation.
- TPU requests fail closed if the TPU backend is absent or the probe fails.
- Standard model training routes 16-bit requests to BF16 and 32-bit requests to FP32, with explicit TPU model placement.
- TPU generation uses explicit `device_map="tpu"`; input tensors remain on CPU for the Hugging Face generation path.
- 4-bit/8-bit TPU training is rejected. Existing 1.58-bit/2-bit inference backends are not TPU backends.

## Maintainer-reported hardware testing

The project maintainer reports that Shikhi has been tested successfully on CPU, GPU and TPU, and that the tested workflows are working as expected.

This is a maintainer-reported result. The repository currently does not include the exact CPU/GPU/TPU models, accelerator generations, model checkpoints, precision settings, dependency versions, command transcripts or run logs. Consequently, this record does not establish universal compatibility or independently reproducible performance results. Add those details and logs when available so that the hardware claims can be reproduced by other users.

## GitHub Actions evidence

The GitHub Actions workflow on the repository's main branch completed successfully for Python 3.10, 3.11 and 3.12. Its latest reported run executed 44 unit tests in each matrix job, syntax checks, preview checks and deterministic simulator scripts.

The simulator scripts deliberately use mocks and fixtures. They remain useful for testing parser/control-flow behaviour, dispatch decisions and failure handling in a repeatable CI environment. They do not represent physical CPU/GPU/TPU execution and must not be described as hardware benchmarks.

## Precision and backend boundaries

The hardware report above does not change the implementation's declared backend boundaries:

- TPU: the current documented route is standard BF16/FP32 training and TPU inference, subject to model/runtime compatibility.
- TPU 4-bit/8-bit training: rejected by the current implementation.
- TPU 2-bit and 1.58-bit inference: not implemented by the current TPU route.
- 2-bit GGUF inference: delegated to llama.cpp on supported CPU or CUDA-enabled GPU builds.
- 1.58-bit BitNet inference: delegated to the configured BitNet.cpp CPU runner; GPU is explicitly rejected.
- Literal 1-bit binary model support: not implemented.

Do not infer that a successful test of one device, model or precision establishes support for every combination.

## Reproduction checklist

For a reproducible hardware-validation record, capture:

1. Device model and accelerator generation.
2. Operating system, Python, PyTorch, CUDA or TorchTPU versions as applicable.
3. Model identifier and exact precision/quantisation format.
4. Exact Shikhi command and configuration.
5. Training/inference completion status and relevant output.
6. Relevant logs, memory use and performance measurements, where measured.

For TPU smoke testing, run `python tpu_smoke_test.py` on a provisioned supported TPU VM. A successful matrix smoke test confirms a basic TPU tensor operation; model-level training and inference should be recorded separately.
