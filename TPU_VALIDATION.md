# Shikhi 0.2.1 TPU validation record

## Implementation

- Added `device tpu` to the `teach` DSL options.
- Added a TorchTPU device probe that performs and materialises a 2x2 matrix operation.
- TPU requests fail closed if the TPU backend is absent or the probe fails.
- Standard model training routes 16-bit requests to BF16 and 32-bit requests to FP32, with explicit TPU model placement.
- TPU generation uses explicit `device_map="tpu"`; input tensors remain on CPU for the Hugging Face generation path.
- 4-bit/8-bit TPU training is rejected. Existing 1.58-bit/2-bit inference backends are not TPU backends.

## Local test evidence

Executed in the available Linux container (CPU-only; no TPU, CUDA GPU, or model runtime installed):

- Python compilation: passed.
- Unit tests: 43/43 passed.
- TPU fail-fast and mocked probe tests: passed.
- TPU `.ai` example syntax check: passed.
- Mocked virtual-GPU scenarios: 5/5 passed.
- Mocked low-bit dispatch scenarios: 4/4 passed.

## Not validated

No physical TPU was available in this environment. Therefore no real TPU matrix operation, model loading, LoRA training, inference, model quality, memory consumption, performance, or throughput result is claimed.

## Required hardware validation

On a provisioned supported Google Cloud TPU VM:

1. Install the CPU PyTorch wheel and `torch_tpu` using the official TorchTPU instructions.
2. Install Shikhi and its Transformers/PEFT/datasets dependencies.
3. Run `python tpu_smoke_test.py`.
4. Run `shikhi run examples/tpu_bf16.ai --plan`, inspect the plan, then run it live only when ready to download the model and train.
5. Verify adapter files, then test `talk` and `quiz` on the trained model.

A successful matrix smoke test alone does not establish model-level compatibility.
