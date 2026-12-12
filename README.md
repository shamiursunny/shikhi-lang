# Shikhi

**Shikhi** is an experimental bilingual English/Bangla domain-specific language for describing AI data, fine-tuning, evaluation, inference and adapter publishing workflows. Shikhi programs use the `.ai` file extension.

> **Validation status: Shikhi-level two-GPU DataParallel, single-node DDP, and single-GPU/two-GPU DDP checkpoint recovery verified; production readiness remains unqualified.** On 2026-12-12, Shikhi 0.3.0 completed a 39-step, three-epoch LoRA training run through its actual Hugging Face Trainer integration on two Kaggle Tesla T4 GPUs. Runtime instrumentation observed a `DataParallel` wrapper with `device_ids=[0, 1]`; both GPUs recorded nonzero peak CUDA allocation and sampled utilization. This verifies single-process, single-node DataParallel training for the tested environment. It does not verify DDP, checkpoint resume, robust model quality, or production operation. TPU validation is intentionally deferred and is not part of the current qualification campaign. Treat this release as an experimental technical preview, not a production-ready language/runtime.
>
> Shikhi 0.3.0's TPU implementation targets `torch_tpu` on a provisioned Google Cloud TPU VM; Kaggle's PyTorch/XLA runtime is different. GitHub Actions runs deterministic unit tests and mocked simulations; these are not physical-device tests.

## Verified accelerator evidence

| Test | Result | Scope |
|---|---|---|
| Kaggle CUDA training smoke test | Passed | One-step LoRA training; adapter and checkpoint artifacts saved |
| Standalone two-GPU PyTorch DataParallel | Passed | Ten optimizer steps across two Tesla T4 GPUs |
| Shikhi Hugging Face Trainer DataParallel integration | **Passed (Result 50)** | Actual Shikhi run completed 39 steps over three epochs |
| Shikhi Trainer wrapper | Confirmed | `DataParallel`, `device_ids=[0, 1]`, `n_gpu=2` |
| GPU 0 participation in Shikhi run | Observed | 637.42 MB peak allocated; sampled utilization peak 60% |
| GPU 1 participation in Shikhi run | Observed | 236.02 MB peak allocated; sampled utilization peak 60% |
| Adapter artifact persistence | Passed | Adapter config, safetensors weights and Shikhi metadata present |
| Single-node DDP | **Passed** | Two Trainer workers, world size 2, separate Tesla T4 devices; 48 steps |
| Single-GPU checkpoint recovery | **Passed** | New process resumed checkpoint-1 and completed at step 40 |
| Two-GPU single-node DDP checkpoint recovery | **Passed** | Both ranks interrupted at step 1, resumed checkpoint-1, and completed at step 20 |
| Fresh-process adapter reload and inference | **Passed technically** | Separate process loaded adapter and generated text; response quality remains poor |
| Held-out model quality / generalization | Not established | Recovery fixture is synthetic, has 40 examples and no validation split |
| TPU training/inference | Deferred | Explicitly excluded from the current test campaign |

## Production-readiness statement

The accelerator qualification scope is limited to single-node execution. Multi-node training is not a project requirement for this validation campaign. TPU training and inference are also excluded and remain unverified.

Shikhi is a working experimental DSL with verified parsing, planning, unit-test coverage, a CUDA training smoke test, and a demonstrated Shikhi-level two-GPU DataParallel run. Production readiness remains unqualified. Required gates include single-node DDP, checkpoint resume in a fresh workspace, adapter reload and inference quality on a representative held-out dataset, deterministic/reproducible training, dependency compatibility, security review, regression tests, failure recovery, observability and documented operational limits. TPU is deferred from this campaign and must not be represented as currently validated. Multi-node DDP and TPU are explicitly outside the current qualification scope. Passing the next Kaggle test alone will not certify production readiness.

## Run a `.ai` program

The installed command is `shikhi`. The recommended command form is:

```bash
shikhi run test.ai
```

You can also use a path, for example:

```bash
shikhi run examples/test.ai
```

The shorter legacy form remains supported:

```bash
shikhi examples/test.ai
```

`run` is a subcommand of `shikhi`; this avoids claiming a global operating-system command named `run`, which may conflict with other tools.

## Install

Python 3.10 or newer is required.

```bash
git clone https://github.com/shamiursunny/shikhi-lang.git
cd shikhi-lang
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the Shikhi command:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Confirm installation:

```bash
shikhi --version
shikhi --help
```

## Safe first run

Run syntax validation first:

```bash
shikhi run examples/test.ai --check
```

Then preview the program:

```bash
shikhi run examples/test.ai --plan
```

`--check` parses the program only. `--plan` loads referenced local data and shows the intended operations, but does not train a model, call an AI provider, or publish files.

**Important:** Running without `--plan` executes real operations. The example program attempts to download `distilgpt2`, train a LoRA adapter and publish it. Do not run it live until you have reviewed the code, have adequate disk space and compute, and intend to perform model training.

## Optional training dependencies

Install the training stack only when you are ready to fine-tune a model:

```bash
python -m pip install -e ".[train]"
```

For 4-bit or 8-bit quantisation, install the optional quantisation dependency in a compatible CUDA environment:

```bash
python -m pip install -e ".[train,quantization]"
```

Compatibility depends on the model architecture, Python, PyTorch, Transformers, PEFT, CUDA and BitsAndBytes versions. CPU training should use `bits 32`; the current implementation does not support CPU 4-bit/8-bit training.

## Kaggle Notebook setup: CPU and GPU, plus TPU compatibility

This section is the end-to-end Kaggle setup reference. It explains what currently works, how to install Shikhi, what each notebook cell does, how to run a real small fine-tuning job, and how to check a Kaggle TPU runtime without confusing it with a supported Shikhi TPU backend.

> **Important hardware distinction:** Shikhi 0.3.0's current `device tpu` implementation targets the `torch_tpu` runtime on a provisioned Google Cloud TPU VM. Kaggle TPU notebooks normally expose the PyTorch/XLA (`torch_xla`) environment. These are not interchangeable. The current Shikhi TPU device probe expects `torch.ones(..., device="tpu")`; it does not implement a Kaggle PyTorch/XLA training backend. Therefore, **Kaggle GPU fine-tuning is the supported Kaggle accelerator path described below; Kaggle TPU fine-tuning is not currently supported or verified by this release.** Do not run a `device tpu` training program on Kaggle and assume it will work. A future release needs a dedicated PyTorch/XLA integration and real Kaggle TPU validation.

### 1. Create and configure a Kaggle Notebook

1. Sign in to [Kaggle](https://www.kaggle.com/) and select **Code → New Notebook**.
2. Open the notebook's **Settings** panel.
3. For the first installation and syntax checks, choose **Accelerator: None**.
4. Turn **Internet** on if your account, notebook type and competition rules permit it. Internet is needed to clone this repository, install packages and download Hugging Face model weights. Some competitions disable Internet.
5. Use **Shift + Enter** to run the selected cell.
6. When ready for GPU work, change **Accelerator** to **GPU** and allow Kaggle to restart the notebook session. Then rerun the installation and verification cells in the new session.
7. Kaggle accelerator availability, quotas, GPU type and session limits vary by account and time. The code below checks the runtime actually assigned to your notebook.

Official references: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Kaggle TPU documentation](https://www.kaggle.com/docs/tpu).

### 2. Clone the repository and install Shikhi

Run this in a Kaggle code cell:

```python
!git clone --depth 1 https://github.com/shamiursunny/shikhi-lang.git /kaggle/working/shikhi-lang
%cd /kaggle/working/shikhi-lang
%pip install --upgrade pip
%pip install -e .
```

What each line does:

- `git clone --depth 1 ...`: downloads the latest default-branch source with a shallow Git history. It does not install the optional machine-learning packages.
- `%cd ...`: changes the notebook's working directory. This matters because example `.ai` programs use paths relative to the repository.
- `%pip install --upgrade pip`: updates the package installer in the current notebook kernel.
- `%pip install -e .`: installs Shikhi in editable mode and registers the `shikhi` command. Editable mode means the command uses the checked-out source directory.

Verify the interpreter, Shikhi version and CLI:

```python
import platform
print("Python:", platform.python_version())

!python shikhi.py --version
!shikhi --version
!shikhi --help
```

Shikhi requires Python 3.10 or newer. If `shikhi` is not found after installation, use `!python shikhi.py run ...` while your working directory is `/kaggle/working/shikhi-lang`.

### 3. Understand the three execution modes before running anything

A Shikhi program is a UTF-8 text file ending in `.ai`. Use these commands in this order:

**A. Syntax check**

```python
!shikhi run examples/test.ai --check
```

This parses the program syntax. It does not load datasets, download models, train, call an AI provider or publish files.

**B. Plan preview**

```python
!shikhi run examples/test.ai --plan
```

This previews the intended workflow. It can read referenced local dataset files to describe the plan, but it does not train a model or make network/provider calls.

**C. Live execution**

```python
!shikhi run examples/test.ai
```

This executes the program. Depending on its statements, it may download a model or dataset, consume CPU/GPU time and disk space, call an external provider, train a model, and write output files. The repository's `examples/test.ai` is a real training example, not a harmless display-only sample. Always check and preview first.

The words `--check` and `--plan` are command-line flags; they are not Shikhi language statements.

### 4. Check Kaggle's Python and PyTorch environment

Run this cell before installing any training stack:

```python
import platform
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime reported by PyTorch:", torch.version.cuda)
else:
    print("No CUDA GPU is visible to this PyTorch process.")
```

Explanation:

- `torch.__version__` reports the installed PyTorch build.
- `torch.cuda.is_available()` checks whether this process can use CUDA. A Kaggle setting that says GPU is not enough if PyTorch cannot see it.
- `torch.cuda.get_device_name(0)` reports the first visible CUDA GPU.
- `torch.version.cuda` reports the CUDA version against which this PyTorch build was compiled.

If CUDA is `False`, do not select `device gpu` in the Shikhi program. Check the Kaggle accelerator setting and restart the session if necessary.

### 5. Install the model-training dependencies without replacing Kaggle PyTorch

For the first GPU/CPU training test, install the packages below:

```python
%pip install "transformers>=4.45" "peft>=0.13" "datasets>=3.0" "accelerate>=1.0"
```

What the packages are for:

- **Transformers:** loads the Hugging Face tokenizer and causal language model.
- **PEFT:** applies parameter-efficient LoRA adapters.
- **Datasets:** converts prepared examples into a dataset for training.
- **Accelerate:** provides device/runtime integration used by the Hugging Face training stack.

This command intentionally does not ask pip to reinstall PyTorch. Kaggle's preinstalled PyTorch may be built for its selected accelerator. Replacing it with an arbitrary wheel can break CUDA compatibility. If you deliberately need to change PyTorch, first check Kaggle's runtime guidance and the matching official PyTorch installation instructions.

For optional 4-bit/8-bit CUDA training, install BitsAndBytes separately after the basic 16-bit GPU path works:

```python
%pip install "bitsandbytes>=0.44"
```

BitsAndBytes quantised training requires a compatible CUDA/PyTorch/BitsAndBytes combination and supported hardware. It is not required for the first GPU test. The Shikhi training implementation supports 4, 8, 16 and 32 as training precision settings, but CPU training currently supports 32-bit only; 4/8-bit requires CUDA; and TPU routing is separate.

### 6. Create a small end-to-end Shikhi program

The repository includes a tiny demonstration dataset at `examples/sample_qa.csv`. It has `instruction` and `output` columns, which Shikhi uses for supervised instruction fine-tuning and evaluation.

Create a program in the notebook:

```python
%%writefile kaggle_demo.ai
mission "My first Shikhi Kaggle experiment"

knowledge "examples/sample_qa.csv" named mydata
divide mydata 75/25 into trainset, testset

brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 32 device cpu

quiz brain on testset
talk "What file extension does Shikhi use?"
publish brain to "kaggle_shikhi_output"
```

Line-by-line explanation:

- `mission "..."`: records a human-readable description of the experiment.
- `knowledge "examples/sample_qa.csv" named mydata`: loads the CSV file and registers it in the program under the dataset name `mydata`. The CSV must contain `instruction` and `output` columns for this example.
- `divide mydata 75/25 into trainset, testset`: shuffles and splits the dataset into training and held-out test subsets. The split is deterministic with the default seed.
- `brain "distilgpt2"`: selects the Hugging Face base-model identifier. The model weights are downloaded when the live training path loads the model.
- `teach brain with trainset epochs 1 lora 8 bits 32 device cpu`: fine-tunes a LoRA adapter for one epoch, rank 8, using 32-bit FP32 on CPU. This is the conservative CPU configuration.
- `quiz brain on testset`: evaluates the trained model on the held-out test rows. The current exact-match and token-overlap F1 metrics are simple text-overlap measures, not semantic quality scores.
- `talk "..."`: sends a prompt to the model loaded in this same Shikhi process and displays its generated response.
- `publish brain to "kaggle_shikhi_output"`: copies the trained adapter and its saved files to the named output directory.

Check and preview the new file:

```python
!shikhi run kaggle_demo.ai --check
!shikhi run kaggle_demo.ai --plan
```

These commands do not fine-tune the model. The live command in the next sections does.

### 7. Run the first real CPU training test

Select **Settings → Accelerator → None**. The example file above is already configured for CPU FP32. Start with this small dataset and one epoch:

```python
!shikhi run kaggle_demo.ai
```

This command performs actual model loading and training. It may take several minutes or longer and needs Internet access to download the model if it is not cached. CPU training can be slow and may exceed a notebook session's practical time limit. Do not use a large model for the first test.

A successful run should complete the training step, save a LoRA adapter in `.shikhi/trained_adapter`, run the requested evaluation and generation steps, and copy the adapter to `kaggle_shikhi_output`. Inspect the cell output and confirm those files exist; a successful `--check` or `--plan` is not evidence that training succeeded.

### 8. Run real training on a Kaggle GPU

First select **Settings → Accelerator → GPU**, wait for the notebook session to restart, and rerun Sections 2 and 4. Confirm that `torch.cuda.is_available()` prints `True`.

Create a GPU version of the program:

```python
%%writefile kaggle_gpu.ai
mission "Shikhi Kaggle GPU LoRA smoke test"

knowledge "examples/sample_qa.csv" named mydata
divide mydata 75/25 into trainset, testset

brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 16 device gpu

quiz brain on testset
talk "What file extension does Shikhi use?"
publish brain to "kaggle_gpu_adapter"
```

The training line is the important change:

- `device gpu` explicitly requests CUDA. Shikhi fails rather than silently pretending to use a GPU if CUDA is unavailable.
- `bits 16` selects 16-bit floating-point model weights for the current CUDA path. This is distinct from 16-bit integer quantisation.
- `epochs 1` keeps the smoke test short.
- `lora 8` uses a small LoRA rank to reduce trainable parameters.

Run syntax check, preview, then live training:

```python
!shikhi run kaggle_gpu.ai --check
!shikhi run kaggle_gpu.ai --plan
!shikhi run kaggle_gpu.ai
```

Only the final command performs training. Monitor the notebook output and GPU memory. If the run fails with out-of-memory, use a smaller model, reduce the dataset, reduce the batch size (the current default is 2), or use a lower-memory supported setup. Do not claim GPU training succeeded unless the live run completes and the adapter is saved.

#### Optional: 4-bit or 8-bit CUDA fine-tuning

Only attempt this after the 16-bit GPU smoke test works and you have installed a compatible BitsAndBytes build. Change the training line to one of:

```ai
teach brain with trainset epochs 1 lora 8 bits 8 device gpu
```

or

```ai
teach brain with trainset epochs 1 lora 8 bits 4 device gpu
```

Then save the program, run `--check`, `--plan`, and finally the live command. BitsAndBytes support depends on the exact Kaggle GPU, CUDA runtime, PyTorch build and package versions. A successful 16-bit run does not guarantee 4-bit/8-bit compatibility.

### 9. Kaggle TPU: runtime check and current support boundary

Kaggle offers TPU notebook accelerators for eligible users and sessions. However, Kaggle's PyTorch TPU workflow is based on PyTorch/XLA (`torch_xla`), while Shikhi 0.3.0's current TPU implementation expects the separate `torch_tpu` runtime and a `tpu` device mapping used by its documented Google Cloud TPU VM path.

**Consequently, Shikhi 0.3.0 does not currently provide a verified end-to-end Kaggle TPU training backend.** Selecting TPU in Kaggle and running `device tpu` is not a supported workaround. The code may fail its TPU probe because a Kaggle XLA runtime is not the `torch_tpu` device implementation that Shikhi currently expects.

You can still use the following Kaggle cell to inspect and record the TPU environment. Select **Settings → Accelerator → TPU** first, wait for restart, and run:

```python
import platform
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

try:
    import torch_xla
    print("torch_xla:", getattr(torch_xla, "__version__", "version not exposed"))
    try:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
        print("PyTorch/XLA device:", device)
    except Exception as exc:
        print("PyTorch/XLA device initialisation failed:", repr(exc))
except ImportError:
    print("torch_xla is not installed in this runtime.")
```

What this cell does:

- Reports Python and PyTorch versions so the runtime can be reproduced.
- Checks CUDA separately; Kaggle TPU is not a CUDA GPU.
- Attempts to import PyTorch/XLA and obtain its XLA device. This is a diagnostic only; it does not train a model and does not prove Shikhi compatibility.

Do not install arbitrary `torch`, `torch_xla` or `torch_tpu` wheels into a managed Kaggle TPU image without following Kaggle's runtime-specific instructions. Replacing preinstalled accelerator packages can make the runtime unusable.

For now, use one of these paths:

1. **To train with Shikhi in Kaggle:** select a Kaggle GPU and follow Section 8, or select CPU and follow Section 7.
2. **To experiment with Kaggle TPU:** use a PyTorch/XLA-native example designed for the exact Kaggle TPU runtime. This is outside Shikhi 0.3.0's current TPU backend.
3. **To use Shikhi's existing TPU path:** use a provisioned Google Cloud TPU VM with the supported `torch_tpu` runtime, Transformers 5.x or newer, and the setup documented in the TPU section below. This is not the same as Kaggle TPU.

### 10. Existing Shikhi TPU path: Google Cloud TPU VM (not Kaggle TPU)

This section is included to distinguish the TPU backend that exists in the source from Kaggle's XLA runtime. It is not a Kaggle installation recipe.

The Shikhi TPU path calls a real tensor operation on `device="tpu"`, checks for `torch_tpu` compatibility, and requires Transformers 5.x or newer. The documented target is a provisioned Linux Google Cloud TPU VM. Follow the current official TorchTPU instructions for the TPU VM type and Python version before installing packages.

The repository's smoke-test script is:

```bash
python tpu_smoke_test.py
```

It creates a small tensor on the TPU device, multiplies it, copies the result back to CPU to force execution, and checks the expected result. Passing this test validates one basic tensor operation only; it does not validate model loading, LoRA training, model quality or performance.

The Shikhi training syntax for that backend is:

```ai
mission "TPU BF16 fine-tuning smoke test"
knowledge "examples/sample_qa.csv" named trainset
brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 16 device tpu
```

The current implementation allows 16-bit BF16 and 32-bit FP32 for this TPU route. It rejects 4-bit and 8-bit TPU training. The 2-bit GGUF and 1.58-bit BitNet inference backends are separate CPU/CUDA routes, not TPU implementations. Confirm all package versions and model compatibility against the actual TPU VM before a live run.

### 11. Use your own Kaggle dataset

You can add a Kaggle Dataset to the notebook using **Add Input**. Kaggle input files are usually mounted under `/kaggle/input/<dataset-name>/`. Inspect the exact path:

```python
from pathlib import Path

for path in Path("/kaggle/input").rglob("*"):
    if path.is_file():
        print(path)
```

Then use the full file path in a Shikhi program. Example:

```ai
knowledge "/kaggle/input/my-dataset/training.csv" named rawdata
report rawdata
divide rawdata 80/10/10 into trainset, validset, testset seed 42
```

Dataset requirements and commands:

- CSV and TSV files need a header row.
- JSON files should contain a list of record objects or one record object.
- TXT and Markdown files are split into non-empty paragraphs.
- Training examples should have `instruction` and `output` fields, or a single `text` field for language-modelling data. The evaluation command needs instruction/output pairs.
- `report rawdata` prints row count, columns, empty-cell count, duplicate count and character count.
- `clean rawdata remove_empty` removes records with no non-empty values.
- `clean rawdata remove_duplicates` removes exact duplicate records while keeping the first.
- `clean rawdata max_chars 3000` removes records whose combined field text exceeds the specified character limit.
- `divide rawdata 80/10/10 into trainset, validset, testset seed 42` creates deterministic training, validation and test splits. Keep the test split out of training and validation.

### 12. Download a Hugging Face dataset from a Shikhi program

The `download` statement uses the optional Hugging Face `datasets` package. Example:

```ai
download "BanglaLLM/bangla-alpaca" split train named bangla limit 10000
clean bangla remove_empty
clean bangla remove_duplicates
report bangla
```

Explanation:

- The first quoted value is the Hugging Face dataset identifier in `owner/dataset` form.
- `split train` selects the dataset split to download.
- `named bangla` stores the imported rows under the Shikhi dataset name `bangla`.
- `limit 10000` caps the number of rows imported.
- The following statements clean and report the downloaded data.

This statement makes a network request only during live execution. `--check` and `--plan` do not download it. Review the dataset card, licence, terms, privacy and suitability yourself. A licence value reported by dataset metadata is not a legal compatibility assessment.

### 13. Check tests without performing model training

The following commands run syntax checks, standard-library unit tests and deterministic mocked simulations:

```python
!python -m py_compile shikhi.py tpu_smoke_test.py
!python -m unittest discover -s tests -p "test_*.py" -v
!python shikhi.py run examples/test.ai --check
!python shikhi.py run examples/end_to_end_preview.ai --check
!python shikhi.py run examples/test.ai --plan
!python simulate_shikhi.py
!python simulate_lowbit.py
```

These checks do not download model weights or prove real accelerator execution. The simulator scripts use mocks and fixtures. They are useful for checking software control flow, not for measuring GPU/TPU speed or confirming hardware compatibility.

### 14. Save and retrieve outputs in Kaggle

- The current working directory is `/kaggle/working/shikhi-lang`.
- Shikhi's default adapter and checkpoint workspace is `.shikhi/` inside the current working directory.
- The `publish` statement copies the adapter to the destination path in the program.
- Kaggle input files under `/kaggle/input` are read-only. Write generated files under `/kaggle/working`.
- Kaggle sessions can be temporary. Before ending the session, inspect the output files and use the notebook's **Save Version** feature or package the results as a Kaggle Dataset if you need to preserve them.
- Do not put provider API keys in a public notebook or commit them to GitHub. Use Kaggle Secrets and environment variables when a Shikhi agent provider needs a key.

To inspect generated files:

```python
from pathlib import Path

for path in Path("/kaggle/working/shikhi-lang").rglob("*"):
    if path.is_file():
        print(path)
```

### 15. Troubleshooting

| Symptom | What to check |
|---|---|
| `shikhi: command not found` | Re-run `%pip install -e .`; use `!python shikhi.py run ...` from the repository root if needed. |
| Python version too old | Use a Kaggle image with Python 3.10 or newer. |
| `CUDA available: False` | Select GPU in Notebook Settings, wait for restart, then rerun the PyTorch check. |
| GPU requested but CUDA unavailable | Do not run live training until PyTorch sees CUDA. |
| Out-of-memory error | Start with a smaller model/dataset, one epoch, and smaller batches; monitor the assigned GPU memory. |
| Missing Transformers/PEFT/Datasets | Install the optional training packages in Section 5. |
| Model download fails | Check Internet access, model permissions, Hugging Face authentication requirements and Kaggle quotas. |
| Dataset file not found | Inspect `/kaggle/input` and use the exact mounted path. |
| Adapter output already exists | Move or rename the previous `.shikhi/trained_adapter` workspace before a new run; do not delete valuable outputs blindly. |
| Kaggle TPU does not accept `device="tpu"` | This is the current backend mismatch: Kaggle TPU uses PyTorch/XLA, while Shikhi's current TPU route expects `torch_tpu`. Use Kaggle GPU/CPU for Shikhi until a PyTorch/XLA backend is implemented. |

### 16. What each validation result actually proves

| Check | What it demonstrates | What it does not demonstrate |
|---|---|---|
| `--check` | The `.ai` syntax parses | Data loading, model downloads, training or accelerator use |
| `--plan` | The intended workflow can be previewed | Real model training or external network calls |
| Unit tests | Tested logic works under the test conditions | Real GPU or TPU execution |
| `torch.cuda.is_available() == True` | PyTorch can access a CUDA GPU | Shikhi training completed |
| PyTorch/XLA device initialises | The notebook can access an XLA device | Compatibility with Shikhi's current TPU backend |
| Completed live Shikhi GPU run and saved adapter | That exact model/software/GPU configuration completed | Compatibility with all GPUs, models or precision settings |
| Passed `tpu_smoke_test.py` on the documented TPU VM | A basic tensor operation ran on that TPU runtime | Full model training or Kaggle TPU support |

When recording a hardware test, include the Kaggle accelerator name/type, Python/PyTorch/Transformers/PEFT versions, model ID, precision, dataset size, exact `.ai` program, command, completion status and saved output path. Do not describe a preview, mocked simulation or device-visibility check as a completed training benchmark.

## Example Shikhi program

```ai
mission "Bangla help desk"

knowledge "data.csv" named mydata
divide mydata 80/20 into trainset, testset

brain "organisation/model-name"
teach brain with trainset epochs 3 lora 16 bits 32

quiz brain on testset
talk "আপনি কীভাবে সাহায্য করতে পারেন?"
publish brain to "my_assistant"
```

A training CSV should contain `instruction` and `output` columns. A plain text dataset may contain one `text` column, but evaluation (`quiz`) requires `instruction` and `output`.

## Bilingual command keywords

| English | Bangla | Purpose |
|---|---|---|
| `mission` | `লক্ষ্য` | Set the project goal |
| `knowledge` | `তথ্য` | Load a dataset |
| `divide` | `ভাগ` | Split a dataset |
| `brain` | `মস্তিষ্ক` | Select a base model |
| `teach` | `শেখাও` | Fine-tune a model |
| `quiz` | `পরীক্ষা` | Evaluate model answers |
| `publish` | `প্রকাশ` | Copy a trained adapter |
| `talk` | `কথা` | Ask the trained model |
| `show` | `দেখাও` | Inspect interpreter state |
| `help` | `সাহায্য` | Show command help |

## Update the existing GitHub repository

This project already has a GitHub repository: [shamiursunny/shikhi-lang](https://github.com/shamiursunny/shikhi-lang). Do not run `git init` or create a second remote when updating an existing clone.

From your existing local repository, first confirm the current branch and remote:

```bash
git status
git branch --show-current
git remote -v
git pull --ff-only origin main
```

Make your changes, then review and push them:

```bash
git add .
git status
git commit -m "Describe the change"
git push
```

For a fresh local checkout, use:

```bash
git clone https://github.com/shamiursunny/shikhi-lang.git
cd shikhi-lang
```

Shikhi 0.3.0 is already released. Do not reuse the initial-project commit message or create a new release tag for ordinary documentation updates. Check the repository's **Actions** tab after pushing and verify the workflow result for the commit you actually pushed.

## Test the project

From the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python simulate_shikhi.py
python -m py_compile shikhi.py tests/test_shikhi.py
shikhi run examples/test.ai --check
shikhi run examples/test.ai --plan
```

The unit tests use the Python standard library and mocks. The separate simulator scripts are intentionally mocked, deterministic CI aids; they do not replace or claim to reproduce the maintainer's reported CPU/GPU/TPU hardware runs.

## Current limitations

- Kaggle GPU is the documented accelerator path for Shikhi in Kaggle. Kaggle TPU is not currently supported by Shikhi 0.3.0 because its TPU route targets `torch_tpu`, not Kaggle's PyTorch/XLA runtime.
- Model architectures may require custom LoRA target modules.
- `quiz` reports exact-match and token-overlap F1, which are simple text metrics, not semantic quality scores.
- A separately published adapter cannot yet be reopened in a new Shikhi process through a dedicated `load` command.
- Provider-generated datasets and programs require network access and should be reviewed before use.
- The overall Shikhi project remains alpha. Do not use it for safety-critical workloads.

## Licence

Copyright (c) 2026 Shamiur Rashid Sunny ([shamiur.com](https://shamiur.com)). All rights reserved.

This project is proprietary software. See the [LICENSE](LICENSE) file for full terms and restrictions.


## Low-bit inference (experimental)

Shikhi 0.3.0 includes a separate low-bit **inference** route. It does not claim that
ordinary LoRA fine-tuning supports 1-bit or 2-bit weights, and it does not
quantise a model for you. Supply a model that has already been quantised by a
compatible toolchain.

### 2-bit GGUF with llama.cpp (CPU or CUDA-enabled GPU)

```ai
lowbit "models/my-2bit-model.gguf" precision 2 backend llamacpp device cpu
 talk "Explain this model's task."
```

Use `device gpu` only with a `llama-cpp-python` build that has GPU offload
support. The selected model must actually be a compatible 2-bit GGUF quant;
Shikhi currently checks the GGUF extension and delegates tensor/quantisation
validation to llama.cpp. A successful load is the runtime compatibility test.

Install CPU bindings with `pip install 'shikhi-lang[lowbit-cpu]'`. For GPU,
install a `llama-cpp-python` wheel/build compiled for the CUDA version and GPU
architecture on the target machine; the generic CPU extra is not sufficient.

### 1.58-bit BitNet (CPU)

```ai
lowbit "models/bitnet-b1.58-model.gguf" precision 1.58 backend bitnet device cpu
talk "Explain this model's task."
```

Install and build Microsoft's BitNet.cpp separately, then set `BITNET_RUNNER`
to the absolute path of its `run_inference.py`. This is **1.58-bit ternary
weights**, not literal binary 1-bit weights. The documented BitNet runner does
not expose a portable GPU device selector, so Shikhi deliberately rejects
`device gpu` for this backend rather than pretending GPU execution occurred.

The current `teach ... bits N` fine-tuning path remains limited to 4, 8, 16 and
32 bits. Low-bit inference is separate. Simulation and mocked tests do not prove real model quality, actual device execution, memory use or throughput; refer to the maintainer-reported hardware status above for the separate hands-on testing claim.


## Result 50: Shikhi two-GPU Trainer integration (2026-12-12)

A controlled Kaggle run invoked Shikhi's actual `real_train()` path with DistilGPT2, a generated 64-row English/Bangla dataset, LoRA rank 8, FP16 and three epochs.

| Evidence | Observed result |
|---|---:|
| Training steps | 39 |
| Epochs | 3 |
| Trainer wrapper | `DataParallel` |
| DataParallel device IDs | `[0, 1]` |
| Trainer `n_gpu` | 2 |
| Trainer `world_size` | 1 |
| Parallel mode | `NOT_DISTRIBUTED` |
| Training runtime | 3.3504 seconds |
| Training loss reported by Trainer | 5.1059085 |
| GPU 0 peak allocated memory | 637.42 MB |
| GPU 1 peak allocated memory | 236.02 MB |
| GPU 0 sampled utilization peak | 60% |
| GPU 1 sampled utilization peak | 60% |

The adapter directory contained `adapter_config.json`, `adapter_model.safetensors` and `shikhi_model.json`. Training completed and the expected artifacts were present.

**Conclusion:** Shikhi's tested Hugging Face Trainer integration used single-process DataParallel across both Tesla T4 devices. `world_size=1` is expected for DataParallel. This result does not demonstrate DDP or multi-node support, and the training loss does not establish useful held-out model quality.

## Qualification status: single-node DDP and checkpoint recovery passed

The 2026-12-12 Kaggle qualification run passed single-node, two-GPU DDP with direct evidence that both Hugging Face Trainer workers used `DistributedDataParallel`. Both ranks completed 48 steps, reported world size 2, used separate Tesla T4 devices, and produced valid adapter artifacts. The regression suite reported 67 passing tests.

A subsequent single-GPU recovery run passed: a new process resumed checkpoint-1 and completed at global step 40. The two-GPU DDP recovery run also passed: both ranks recorded the controlled interruption at global step 1, a separate two-worker torchrun invocation resumed checkpoint-1, and both ranks completed at global step 20. Trainer, optimizer and scheduler checkpoint files were present before and after recovery, and final adapter artifacts were present. These results qualify only the tested configurations. They do not certify production readiness or representative model quality. The synthetic held-out evaluation scored exact match 0.000 and token F1 0.020/0.032. Multi-node and TPU testing are explicitly excluded.

See [the detailed qualification report](docs/qualification-status-2026-12-12.md) for rank evidence, environment warnings, limitations and the remaining qualification ledger.

### Completed test: checkpoint interruption and fresh-process recovery

The harness `tests/kaggle_checkpoint_recovery_qualification.py` has passed in both modes. Single-GPU recovery resumed in a new process from checkpoint-1 and completed at global step 40. Two-GPU single-node DDP recovery recorded the planned interruption on both ranks at step 1, resumed in a separate two-worker torchrun invocation, and completed at step 20 on both ranks. Trainer, optimizer and scheduler checkpoint files and final adapter artifacts were verified.

The intentional interruption traceback is expected harness behavior. NCCL device inference, Transformers dtype deprecation, PEFT Conv1D adjustment, unauthenticated Hub access and default loss-selection warnings remain review items.

**Production readiness remains NOT CERTIFIED.** Fresh-process adapter reload, Tesla T4 GPU inference and DistilGPT2 fallback SFT tokenization/masking have passed technically. The synthetic recovery dataset produced poor inference and is not a quality benchmark. Remaining gates: representative held-out quality, security and dependency vulnerability review, reproducibility, failure recovery and operational monitoring.

Qualification scope constraints:
- Keep changes on `docs/shikhi-result-50-ddp-production-qualification-2026-12-12`.
- Do not modify or merge into remote `main`.
- Do not add multi-node or TPU testing to this campaign.
- Do not alter the passing DDP implementation without a specific failing test and a minimal evidence-backed fix.


## Latest qualification update: adapter reload, GPU inference and SFT preprocessing (2026-12-12)

The latest Kaggle qualification work adds these results:

- **Fresh-process adapter reload:** passed technically. A separate Python process loaded the DistilGPT2 base model, tokenizer and saved LoRA adapter, then generated text with exit code 0.
- **Tesla T4 GPU inference:** passed technically. The model ran on `cuda:0`; generation completed and reported 168.56 MB CUDA memory allocated.
- **SFT preprocessing:** passed for the DistilGPT2 non-chat-template path. Source inspection found matching instruction/response prompt formats in training and inference. A deterministic two-example test verified prompt-label masking, completion supervision, EOS inclusion and input/label alignment.
- **Quality limitation:** generated text was poor and unrelated to the requested instruction. The adapter was trained on 40 artificial recovery examples with repeated fixed outputs and zero validation examples. This dataset qualifies infrastructure only, not language quality.
- **Environment note:** the fresh-session LoRA injection initially encountered an incompatible, unused TorchAO 0.10.0 package alongside PEFT 0.21.2. Removing TorchAO without changing the core training stack resolved that environment-specific blocker.

The detailed evidence, exact metadata, limitations and updated ledger are in [the qualification report](docs/qualification-status-2026-12-12.md).

**Production readiness remains NOT CERTIFIED.** The next phase is representative real-data evaluation with deterministic train/validation/test splits and a base-model versus fine-tuned comparison. Security/dependency review and operational qualification also remain open.
