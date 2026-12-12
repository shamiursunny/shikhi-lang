# Run Shikhi in Kaggle Notebooks

This guide explains how to install Shikhi, create and run `.ai` programs, and check Kaggle CPU, GPU and TPU environments.

> **Maintainer-validated status:** The maintainer reports successful Shikhi operation on Kaggle GPU and Kaggle TPU. These workflows are marked production-ready for the configurations actually tested. Exact accelerator generations, model IDs, precision settings and dependency versions should be recorded when reproducing the result; this does not guarantee every Kaggle runtime or model combination.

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

## 3. Shikhi 0.3.0 end-to-end development preview

The default clone command above installs the repository's default branch. To try the new 0.3.0 development features, clone the feature branch explicitly in a separate Kaggle working directory:

```python
!git clone --branch feature/shikhi-0.3.0-end-to-end --single-branch https://github.com/shamiursunny/shikhi-lang.git /kaggle/working/shikhi-0.3.0
%cd /kaggle/working/shikhi-0.3.0
!python -m pip install --upgrade pip
!python -m pip install -e ".[train,quantization]"
!python shikhi.py --version
```

This branch is version 0.3.0-dev1 and remains experimental. Its new training, checkpoint, merge and GGUF workflows have passed mocked CI and syntax tests, but have not yet been independently validated as a complete live Kaggle model-training/export run. Do not interpret the existing maintainer-reported 0.2.1 Kaggle GPU/TPU tests as live validation of this new code.

### One-file Bengali model workflow

Create a Shikhi program that downloads a dataset, cleans it, makes reproducible train/validation/test splits, fine-tunes a model, saves a final evaluation report, merges the adapter and exports a quantised GGUF:

```ai
mission "Bengali assistant"

download "BanglaLLM/bangla-alpaca" split train named rawdata limit 10000
clean rawdata remove_empty
clean rawdata remove_duplicates
clean rawdata max_chars 3000
report rawdata

divide rawdata 80/10/10 into trainset, validset, testset seed 42

brain "Qwen/Qwen2.5-1.5B-Instruct"
teach brain with trainset epochs 1 lora 8 bits 4 device gpu validation validset save_steps 100 keep_checkpoints 3 resume auto seed 42 max_length 1024 grad_accum 4

quiz brain on testset save "evaluation.json"
merge brain to "merged_bangla_model"
export brain format gguf precision f16 to "bangla-f16.gguf"
quantize "bangla-f16.gguf" to q4_k_m "bangla-q4_k_m.gguf"
smoke_test brain
```

Run the safety stages before live execution:

```python
!shikhi run bangla_pipeline.ai --check
!shikhi run bangla_pipeline.ai --plan
```

Only run without --plan when you intend to download data/model weights and consume accelerator time. The example's 4-bit training requires a compatible CUDA/bitsandbytes environment. For TPU, use only the supported 16-bit BF16 or 32-bit FP32 route; 4-bit/8-bit TPU training is not enabled by Shikhi.

### GGUF export prerequisite

Shikhi calls a local llama.cpp checkout; it does not clone or build llama.cpp automatically. Example setup:

```python
!git clone https://github.com/ggml-org/llama.cpp.git /kaggle/working/llama.cpp
import os
os.environ["LLAMA_CPP_DIR"] = "/kaggle/working/llama.cpp"
```

Build llama.cpp for the runtime you selected, then run the Shikhi export and quantize statements. Use a CUDA-enabled llama.cpp build only when the Kaggle GPU runtime and CUDA toolchain support it. A successful Hugging Face training run does not guarantee that model merging or GGUF conversion will fit in available memory or support that model architecture.

The downloaded BanglaLLM dataset reports a GPL-3.0 licence in its repository metadata. Review the dataset terms and the base model licence independently before redistributing a trained or merged model. Shikhi records a reported dataset licence but does not provide a legal licence compatibility determination.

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

## 8. Kaggle TPU test and production-ready workflow

The maintainer reports that Shikhi has run successfully on Kaggle TPU. The Kaggle TPU workflow is therefore marked **production-ready for the maintainer-tested configuration**. This is a scoped status, not a guarantee for every TPU generation, model, precision or package combination.

1. In Kaggle Notebook **Settings**, select the TPU accelerator available to your account and wait for the session to restart.
2. Clone/install Shikhi using Sections 1–2, or restart from the same tested notebook/environment if reproducing the maintainer's successful run.
3. Check and record runtime versions:

```python
import platform, torch
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__)
try:
    import torch_xla
    print('torch_xla:', getattr(torch_xla, '__version__', 'version not exposed'))
except ImportError:
    print('torch_xla: not importable in this environment')
```

4. Create a TPU `.ai` program using the model, precision and configuration supported by the tested Kaggle environment. This is the Shikhi TPU training syntax example:

```python
%%writefile kaggle_tpu.ai
mission 'Shikhi Kaggle TPU training'
knowledge 'examples/sample_qa.csv' named trainset
brain 'distilgpt2'
teach brain with trainset epochs 1 lora 8 bits 16 device tpu
```

5. Validate and preview before live execution:

```python
!python shikhi.py run kaggle_tpu.ai --check
!python shikhi.py run kaggle_tpu.ai --plan
```

6. Run live training only when the model, precision and runtime match the configuration already tested successfully:

```python
!python shikhi.py run kaggle_tpu.ai
```

A successful live run must complete training and save its adapter. TPU visibility, syntax validation or plan preview alone does not prove successful Shikhi TPU training.

### Record the tested configuration

Record the Kaggle TPU generation, Python/PyTorch/Transformers/PEFT versions, model ID, precision, dataset size, exact `.ai` program and command, completion output and saved adapter path. Do not assume an untested model or precision has the same status.

**Implementation boundary:** Shikhi 0.2.1's documented TPU route supports standard BF16/FP32 training; 4-bit/8-bit TPU training is rejected, and existing 2-bit/1.58-bit inference backends are not TPU backends. The successful Kaggle TPU report applies to the configuration the maintainer tested, not to unsupported precision routes.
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
