# Run Shikhi in Kaggle Notebooks

This guide explains how to install Shikhi, create and run `.ai` programs, and check Kaggle CPU, GPU and TPU environments.

> **Validation status (scoped):** The repository contains a maintainer-supplied Kaggle GPU notebook recording a small Tesla T4 training smoke test. The maintainer also reports a successful TPU test, but the original TPU logs and full runtime configuration were not retained. These reports are not independent certification and do not establish production readiness, model quality or support for every Kaggle runtime. The TPU path in Shikhi 0.3.0 requires the native `torch_tpu` device interface and a compatible Transformers 5.x runtime; a `torch_xla`-only environment is not interchangeable.

## 1. Create a Kaggle Notebook

1. Sign in to [Kaggle](https://www.kaggle.com/) and create a Notebook from the Code menu.
2. Open **Settings**. Start with **Accelerator: None** for the CPU test.
3. Enable **Internet** when you need to clone the repository, install dependencies or download model weights. Internet may be restricted by competition rules.
4. Run notebook cells with **Shift + Enter**.
5. Select GPU or TPU in Settings only when you are ready to test that accelerator. Kaggle availability and quota vary.

Official guides: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Kaggle TPU](https://www.kaggle.com/docs/tpu).

## 2. Clone and install Shikhi

Run this cell in a fresh notebook:

```python
!git clone https://github.com/shamiursunny/shikhi-lang.git /kaggle/working/shikhi-lang
%cd /kaggle/working/shikhi-lang
!python -m pip install --upgrade pip
!python -m pip install -e .
```

Check the installation:

```python
!python --version
!python shikhi.py --version
!shikhi --help
```

If the shell says `shikhi: command not found`, use `!python shikhi.py run ...` from the repository directory. Keep the current directory at `/kaggle/working/shikhi-lang`: the sample programs refer to files using relative paths.

## 3. Shikhi 0.3.0 stable release

Shikhi 0.3.0 is now merged into the default `main` branch. The dataset preparation, training, checkpoint, evaluation and model-lifecycle features documented in the repository are part of this version; you no longer need to clone the old development feature branch.

For a guided, ready-to-run notebook, open **[KAGGLE_QUICKSTART.ipynb](KAGGLE_QUICKSTART.ipynb)** in Kaggle or download it from the repository. It installs Shikhi, verifies the CLI, checks and previews a sample `.ai` program, detects CUDA, and provides an optional live-training cell that is disabled by default.

The full end-to-end example is available at `examples/end_to_end_preview.ai`. Check and preview it before any live run:

```python
!shikhi run examples/end_to_end_preview.ai --check
!shikhi run examples/end_to_end_preview.ai --plan
```

This example includes a Hugging Face dataset download statement, data cleaning and splitting, fine-tuning, evaluation, adapter merging and GGUF export. The preview does not perform the network download or training. A live run requires the appropriate optional packages, model/dataset access, compute, disk space and a local llama.cpp build for GGUF conversion. Do not treat mocked CI or preview mode as evidence of a completed live training/export run.

## 4. Three ways to run a .ai program

A Shikhi program is a text file with the `.ai` extension. You can create one with a notebook cell using `%%writefile`, upload one through Kaggle's Add Input panel, or use a repository example.

### A. Syntax check (safe)

Checks syntax only. It does not load data, download a model, train, call an AI provider or publish an adapter.

```python
!shikhi run examples/test.ai --check
# Equivalent:
!python shikhi.py run examples/test.ai --check
```

### B. Preview the plan (safe preview)

Shows the intended operations. It can read the referenced local dataset, but it does not train a model or make network/provider calls.

```python
!shikhi run examples/test.ai --plan
```

### C. Live execution

Runs the program's real operations. Depending on its commands, it can download model weights, consume accelerator time and disk, call an external service, train a model and write output files.

```python
!shikhi run examples/test.ai
```

**Important:** `examples/test.ai` is a real training example: it downloads `distilgpt2`, requests LoRA fine-tuning and publishes an adapter. Always run `--check` and `--plan` first. Only run live when you intend to train.

## 5. Create your own Kaggle .ai program

This example uses the small CSV shipped with the repository. First create the file:

```python
%%writefile kaggle_demo.ai
mission "My first Shikhi Kaggle experiment"

knowledge "examples/sample_qa.csv" named mydata
divide mydata 75/25 into trainset, testset

brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 32 device cpu

quiz brain on testset
talk "What is Shikhi?"
publish brain to "kaggle_shikhi_output"
```

Check and preview:

```python
!shikhi run kaggle_demo.ai --check
!shikhi run kaggle_demo.ai --plan
```

The training line above selects CPU FP32. For a GPU example, replace it with:

```ai
teach brain with trainset epochs 1 lora 8 bits 16 device gpu
```

Save that alternative as `kaggle_gpu.ai` (or edit the file), then check, preview and run it as described below. The final command without `--plan` performs actual training.

## 6. CPU test

Select **Settings → Accelerator → None**. Check the environment:

```python
import torch, platform
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
```

Install the model-training libraries. This command does not explicitly ask pip to replace Kaggle's existing PyTorch build:

```python
!python -m pip install "transformers>=4.45" "peft>=0.13" "datasets>=3.0" "accelerate>=1.0"
```

Use this Shikhi training configuration:

```ai
teach brain with trainset epochs 1 lora 8 bits 32 device cpu
```

Then run a real CPU training test:

```python
!shikhi run kaggle_demo.ai --check
!shikhi run kaggle_demo.ai --plan
!shikhi run kaggle_demo.ai
```

CPU training can be slow. Start with a small dataset and one epoch. A passing syntax check or preview is not proof that training completed.

## 7. GPU test

1. Select **Settings → Accelerator → GPU** and wait for the session to restart.
2. Confirm that PyTorch can see CUDA:

```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)
```

If CUDA is unavailable, stop and check the accelerator setting. Install training dependencies:

```python
!python -m pip install "transformers>=4.45" "peft>=0.13" "datasets>=3.0" "accelerate>=1.0"
```

Create a GPU-specific program:

```python
%%writefile kaggle_gpu.ai
mission "Shikhi Kaggle GPU smoke test"
knowledge "examples/sample_qa.csv" named trainset
brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 16 device gpu
```

Run the three stages:

```python
!shikhi run kaggle_gpu.ai --check
!shikhi run kaggle_gpu.ai --plan
!shikhi run kaggle_gpu.ai
```

Only the final command runs training. A visible CUDA GPU proves device availability; a completed live Shikhi training run is needed to validate that specific Shikhi/model/dependency/GPU combination. Monitor GPU memory and session limits.

### Optional 4-bit/8-bit GPU training

This is not needed for the first GPU test. Shikhi's bitsandbytes route requires a compatible CUDA environment:

```python
!python -m pip install bitsandbytes
```

After confirming compatibility, change the training command to `bits 4` or `bits 8`. Do not assume all Kaggle GPU models or package versions support every configuration.

## 8. Kaggle TPU runtime validation (configuration-specific)

The maintainer reports a successful Kaggle TPU test, but the original TPU run logs and full environment details were not retained. Treat this as a maintainer-reported smoke-test result, not an independently reproducible result or a production-readiness certification.

Shikhi 0.3.0's TPU training path expects the native `torch_tpu` integration, a `torch` device named `tpu`, and a compatible Transformers 5.x runtime. A Kaggle session that exposes only PyTorch/XLA (`torch_xla`) is not interchangeable with this backend. Do not infer compatibility from the Kaggle TPU accelerator label alone.

1. In Kaggle Notebook **Settings**, select TPU only if the runtime is available to your account, then allow the session to restart.
2. Clone/install Shikhi using Sections 1–2.
3. Record the environment and run the repository's actual device probe:

```python
import platform, torch
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
try:
    import transformers
    print("Transformers:", transformers.__version__)
except ImportError as exc:
    print("Transformers unavailable:", exc)

!python tpu_smoke_test.py
```

The smoke-test script attempts a tensor operation on `device="tpu"` and materialises the result on CPU. A pass confirms a basic TorchTPU tensor operation only; it does not validate Shikhi model training or inference.

4. Create a TPU `.ai` program only after the probe succeeds and the Transformers version meets the implementation requirement:

```python
%%writefile kaggle_tpu.ai
mission "Shikhi TPU training smoke test"
knowledge "examples/sample_qa.csv" named trainset
brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 16 device tpu
```

5. Check and preview the program:

```python
!python shikhi.py run kaggle_tpu.ai --check
!python shikhi.py run kaggle_tpu.ai --plan
```

6. Run live training only when you intend to consume TPU resources:

```python
!python shikhi.py run kaggle_tpu.ai
```

A successful Shikhi TPU training test requires the live training command to complete and save an adapter. Device visibility, the tensor smoke test, syntax validation and plan preview are separate checks and must not be reported as model-training success.

### TPU implementation boundaries and evidence

- The current native TPU training route accepts BF16 (`bits 16`) and FP32 (`bits 32`).
- 4-bit and 8-bit TPU training are rejected by the current implementation.
- The 2-bit GGUF and 1.58-bit BitNet inference routes are separate backends, not TPU training modes.
- Record Kaggle TPU generation, Python/PyTorch/Transformers/PEFT versions, model ID, precision, dataset size, exact program and command, logs, completion status and adapter path.
- Until those logs are retained, describe the prior Kaggle TPU result as maintainer-reported and not independently reproducible.
## 9. Run tests in Kaggle (no model training)

The unit tests and syntax checks are designed to run without downloading model weights or requiring an accelerator:

```python
!python -m py_compile shikhi.py
!python -m unittest discover -s tests -p "test_*.py" -v
!python shikhi.py run examples/test.ai --check
!python shikhi.py run examples/test.ai --plan
!python simulate_shikhi.py
!python simulate_lowbit.py
```

Unit-test mocks and simulator scripts check deterministic software behaviour. They are not GPU/TPU benchmarks and do not prove physical accelerator execution.

## 10. Low-bit inference examples

Low-bit inference is separate from `teach` fine-tuning.

### 2-bit GGUF on CPU

Install the optional binding:

```python
!python -m pip install -e ".[lowbit-cpu]"
```

Place or attach a compatible 2-bit GGUF model, update the model path in `examples/lowbit_2bit_cpu.ai`, then run:

```python
!shikhi run examples/lowbit_2bit_cpu.ai --check
!shikhi run examples/lowbit_2bit_cpu.ai
```

### 2-bit GGUF on GPU

This requires a `llama-cpp-python` build compiled with CUDA support for the Kaggle GPU/CUDA environment. A standard CPU wheel does not provide GPU offload. The repository's `examples/lowbit_2bit_gpu.ai` is a template: set the real model path and install a matching CUDA-enabled build before running. Do not report GPU inference if the installed binding has no GPU support.

### 1.58-bit BitNet on CPU

This requires Microsoft's BitNet.cpp to be built separately and `BITNET_RUNNER` to point to its `run_inference.py`. Set the model path in `examples/lowbit_158_cpu.ai`. This is 1.58-bit ternary inference, not literal binary 1-bit inference. The current BitNet runner is CPU-only.

## 11. Data, output and Kaggle session storage

- Upload a CSV through **Add Input** or attach a Kaggle Dataset. Reference its full path, usually under `/kaggle/input/<dataset-name>/...`, in the `knowledge` command.
- Keep files you want to retain under `/kaggle/working`.
- Shikhi's default adapter workspace is `.shikhi/` under the current directory. The `publish` command copies the adapter to the destination in the program.
- Kaggle sessions can reset. Save important outputs as notebook outputs or create a Kaggle Dataset/version before ending the session.
- Never place API keys directly in a public notebook. Use Kaggle Secrets and environment variables for provider credentials.

## 11. What does each test prove?

| Test | Proves | Does not prove |
|---|---|---|
| `--check` | Program syntax parses | Data loading, training or accelerator use |
| `--plan` | Planned operations/data references can be previewed | Model training or provider calls |
| Unit tests | Tested software logic works under test conditions | Real GPU/TPU execution |
| CUDA visible | PyTorch can see a CUDA GPU | Shikhi training completed |
| Kaggle TPU visible | Kaggle allocated a TPU runtime | TorchTPU/Shikhi compatibility |
| Live Shikhi GPU training completes | That particular model/software/GPU configuration ran | Every GPU or precision is supported |
| Live Shikhi training completes on supported TorchTPU VM | That particular TPU configuration ran | Kaggle TPU compatibility |

When reporting hardware testing, record the accelerator model, Python/PyTorch/Transformers/PEFT versions, model ID, precision, exact `.ai` file and command, completion status and logs.

## Troubleshooting

- **Command not found:** run `!python shikhi.py run ...` from the repository root.
- **File not found:** return to `/kaggle/working/shikhi-lang` and verify the data path.
- **CUDA unavailable:** check Settings → Accelerator and `torch.cuda.is_available()`.
- **Out of memory:** use a smaller model/dataset, fewer epochs and a smaller batch; restart the session to clear memory.
- **Missing packages:** install the training dependencies above and restart if imports remain stale.
- **TPU run fails:** compare the Kaggle runtime, model and precision with the maintainer-tested configuration; do not generalise a failed alternative configuration to all Kaggle TPU setups.
- **Adapter already exists:** move or remove `.shikhi/trained_adapter` before another run.

## References

- [Shikhi repository](https://github.com/shamiursunny/shikhi-lang)
- [Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks)
- [Kaggle TPU documentation](https://www.kaggle.com/docs/tpu)
- [Kaggle package/dependency documentation](https://www.kaggle.com/docs/packages)
- [PyTorch TPU platform documentation](https://docs.pytorch.org/get-started/additional-platforms/)
