# Run Shikhi in Kaggle Notebooks

This guide explains how to install Shikhi, create and run `.ai` programs, and check Kaggle CPU, GPU and TPU environments.

> **TPU compatibility warning:** Kaggle's TPU v3-8 notebook accelerator is not automatically compatible with Shikhi 0.2.1's TPU training route. Shikhi currently expects the TorchTPU runtime and a PyTorch device named `tpu`. Kaggle's published TPU notebook instructions describe a separate runtime/API. The TPU section below shows how to check the Kaggle environment without claiming that Shikhi training is supported there.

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

## 3. Three ways to run a .ai program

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

## 4. Create your own Kaggle .ai program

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

## 5. CPU test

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

## 6. GPU test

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

## 7. Kaggle TPU: test the accelerator and understand Shikhi compatibility

1. Select **Settings → Accelerator → TPU** (the exact TPU generation shown depends on Kaggle availability) and wait for the session to restart.
2. First check which TPU software interface Kaggle provides. Kaggle TPU notebooks commonly use PyTorch/XLA; this is not the same interface as Shikhi 0.2.1's current TorchTPU `device="tpu"` route.

Run this hardware/runtime probe in a notebook Python cell:

```python
import torch
print("PyTorch:", torch.__version__)

try:
    import torch_xla
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()
    x = torch.ones((2, 2), device=device)
    result = (x @ x).cpu()  # materialise the result before reporting success
    assert tuple(result.shape) == (2, 2)
    assert bool(torch.all(result == 2))
    print("PASS: Kaggle PyTorch/XLA tensor operation executed")
    print("XLA device:", device)
    print(result)
except Exception as exc:
    print("PyTorch/XLA TPU probe did not pass:")
    print(type(exc).__name__ + ":", exc)
    print("Check Kaggle's TPU accelerator setting and its preinstalled runtime.")
```

A successful PyTorch/XLA probe confirms that this notebook can execute a basic operation through the Kaggle TPU runtime. It does **not** confirm that Shikhi can train on that TPU.

### Shikhi-specific TPU compatibility check

Shikhi 0.2.1 currently expects TorchTPU and a PyTorch device named `tpu`; it does not yet include a Kaggle PyTorch/XLA adapter. Run this separate probe to check the exact interface Shikhi currently requires:

```python
try:
    probe = torch.ones((2, 2), device="tpu")
    result = (probe @ probe).cpu()
    assert tuple(result.shape) == (2, 2)
    print("PASS: Shikhi TorchTPU device probe")
    print(result)
except Exception as exc:
    print("FAIL: Shikhi's current TorchTPU interface is unavailable:")
    print(type(exc).__name__ + ":", exc)
    print("Kaggle TPU may still work through PyTorch/XLA; Shikhi has no XLA adapter yet.")
```

Do not install an arbitrary `torch_tpu` wheel into Kaggle or force a live `device tpu` training run when this probe fails. A Kaggle TPU allocation or a successful PyTorch/XLA probe is not a Shikhi TPU training result.

You can still validate the Shikhi TPU program's syntax and preview its plan:

```python
!python shikhi.py run examples/tpu_bf16.ai --check
!python shikhi.py run examples/tpu_bf16.ai --plan
```

These commands do not train on TPU. For the current Shikhi TPU route, use a supported Google Cloud TPU VM with TorchTPU as documented in the main README. Run `python tpu_smoke_test.py` there before attempting model training. Record the runtime versions and logs.

## 8. Run tests in Kaggle (no model training)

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

## 9. Low-bit inference examples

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

## 10. Data, output and Kaggle session storage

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
- **TPU probe fails:** do not run live Shikhi TPU training in that runtime; use a supported TorchTPU VM instead.
- **Adapter already exists:** move or remove `.shikhi/trained_adapter` before another run.

## References

- [Shikhi repository](https://github.com/shamiursunny/shikhi-lang)
- [Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks)
- [Kaggle TPU documentation](https://www.kaggle.com/docs/tpu)
- [Kaggle package/dependency documentation](https://www.kaggle.com/docs/packages)
- [PyTorch TPU platform documentation](https://docs.pytorch.org/get-started/additional-platforms/)
