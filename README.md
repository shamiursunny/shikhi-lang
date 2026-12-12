# Shikhi

**Shikhi** is an experimental bilingual English/Bangla domain-specific language for describing AI data, fine-tuning, evaluation, inference and adapter publishing workflows. Shikhi programs use the `.ai` file extension.

> **Deployment status: Production-ready for the maintainer-validated Kaggle GPU and Kaggle TPU workflows.** The maintainer confirms successful operation on both Kaggle GPU and Kaggle TPU. This status is scoped to the workflows actually tested; it is not a blanket certification for every accelerator generation, model, precision, dataset size or dependency combination. The wider Shikhi project remains alpha. GitHub Actions separately runs deterministic unit tests and mocked simulations; CI simulations are not physical-device tests.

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

## Kaggle Notebook guide

Start with the ready-to-run **[Kaggle Quickstart notebook](KAGGLE_QUICKSTART.ipynb)**, or see **[KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)** for step-by-step instructions to install Shikhi in Kaggle, create and run `.ai` programs, use syntax-check and preview modes, test CPU and CUDA GPU training, run the unit tests, and try the low-bit inference examples.

**Kaggle hardware status:** The maintainer reports successful Shikhi operation on Kaggle GPU and Kaggle TPU. These workflows are marked production-ready for the configurations tested. See the guide for setup and reproducibility details.

## Google Cloud TPU support (maintainer-reported hardware testing)

Shikhi 0.2.1 adds an explicit TPU selection path for standard Hugging Face
LoRA training and inference using TorchTPU. The first supported Shikhi target
is a provisioned Google Cloud TPU VM. Install the TorchTPU runtime using the
official instructions for your TPU VM; the documented package is `torch_tpu`.

Use a supported Linux TPU VM and follow the official TorchTPU installation
instructions. The documented installation sequence separates the CPU PyTorch
wheel from the TPU backend; do not install the generic CUDA PyTorch wheel on a
TPU VM:

```bash
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch_tpu
python -m pip install -e .
python -m pip install "transformers>=5.0" peft datasets accelerate
```

Use Transformers 5.x or newer for the explicit TPU device-mapping path, and use the Python version and wheel combination supported by the TorchTPU release
on your selected TPU VM. The commands above are the documented package sequence,
not a guarantee that every model dependency version is mutually compatible.

Run the small TPU smoke test before using a model:

```bash
python tpu_smoke_test.py
```

Example training program:

```ai
mission "TPU BF16 fine-tuning smoke test"
knowledge "examples/sample_qa.csv" named trainset
brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 16 device tpu
```

The `device tpu` option is fail-fast: Shikhi probes a TPU tensor operation and
raises an error if the TPU runtime is missing or unusable. It does not silently
fall back to CPU. For TPU inference, Shikhi explicitly requests `device_map="tpu"`
and leaves generation inputs on CPU, following Hugging Face's TPU guidance.

**Precision status:** The complete requested precision list is not yet
available on TPU. Current support boundaries are:

| Precision | TPU status in Shikhi | Notes |
|---|---|---|
| 1-bit binary | Not implemented | No binary model format or TPU kernel is included. |
| 1.58-bit ternary | Not implemented on TPU | Existing BitNet.cpp route is CPU-only. |
| 2-bit | Not implemented on TPU | Existing GGUF/llama.cpp route is CPU or CUDA GPU. |
| 4-bit | Rejected on TPU | Existing bitsandbytes path is CUDA-oriented. |
| 8-bit | Rejected on TPU | Existing bitsandbytes path is CUDA-oriented. |
| 16-bit | Initial TPU path | BF16 standard weights; requires hardware/model validation. |
| 32-bit | Initial TPU path | FP32 standard weights; requires hardware/model validation. |

Do not interpret the 16/32-bit routing as a certification for every model or
Trainer/PEFT combination. Existing 2-bit and 1.58-bit paths remain separate
CPU/CUDA routes; they are not TPU implementations.

The maintainer reports successful Shikhi operation on Kaggle GPU and Kaggle TPU,
in addition to CPU/GPU/TPU testing. Kaggle GPU and TPU workflows are marked
production-ready within the scope of the maintainer-tested configurations.
Exact accelerator generations, model checkpoints, precision settings and
software versions are not yet recorded, so this is not a compatibility matrix
for every Kaggle runtime, model or precision. GitHub Actions still uses mocked routing for
repeatable CI checks; those tests validate software control flow, not physical
hardware performance. See the official
[PyTorch TPU installation guide](https://docs.pytorch.org/get-started/additional-platforms/)
and [Hugging Face TPU guide](https://huggingface.co/docs/transformers/main/google_tpu).

### Hugging Face dataset downloads

The development branch adds a native download statement:

    download "BanglaLLM/bangla-alpaca" split train named bangla limit 10000

It uses the optional Hugging Face datasets package, imports the selected split into Shikhi's in-memory dataset registry, and records the dataset identifier, split, imported row count and any licence value exposed by the dataset builder metadata. If metadata does not report a licence, Shikhi tells the user to review it manually. A reported licence is not a legal compatibility assessment. The command performs no network access in --plan or --check mode.

## Shikhi 0.3.0 development: dataset preparation

The 0.3.0 development branch introduces standard-library dataset preparation commands while preserving the existing two-way divide form.

Example workflow (development branch only):

    তথ্য "bangla_data.csv" named rawdata
    পরিষ্কার rawdata remove_duplicates
    পরিষ্কার rawdata remove_empty
    পরিষ্কার rawdata max_chars 3000
    প্রতিবেদন rawdata
    ভাগ rawdata 80/10/10 মধ্যে trainset, validset, testset seed 42
    দেখাও trainset

Supported cleaning operations:
- remove_empty: remove records whose values are all blank.
- remove_duplicates: remove exact duplicate records, preserving the first occurrence.
- max_chars N: remove records whose combined field text exceeds N characters.

Dataset reports include row count, columns, empty-cell count, duplicate count and total character count. Splits are shuffled deterministically with the specified seed and support two-way or three-way ratios. Keep the test split separate from training and validation.

Development status: these commands are being introduced on the feature/shikhi-0.3.0-end-to-end branch. They are not yet part of the default main installation. The 0.3.0 development milestone is not a production release. See SHIKHI_0.3.0_STATUS.md for verified CI results and the remaining live-validation checklist.

### Chat-aware supervised fine-tuning

For instruction/output datasets, the 0.3.0 development trainer uses a model's configured chat template when available. It masks prompt/user tokens with the ignore index and calculates causal-language-model loss on the assistant completion tokens. Models without a chat template use Shikhi's documented instruction/response fallback format. Plain-text corpus rows remain full-sequence language-model training examples.

This is a supervised fine-tuning path, not a guarantee that every custom chat template or model architecture is compatible. A real training run is still required to validate a specific model/tokenizer combination.

### Final evaluation reports

A quiz statement can save its metrics to JSON:

    quiz brain on testset save "reports/final-evaluation.json"

The report records the Shikhi version, base-model identifier, dataset name, metric values and a note explaining the limitations of exact match and whitespace-token F1. The report is written locally and will not overwrite an existing file.

### Model packaging and local deployment tools (0.3.0 development branch)

The feature branch adds these model-lifecycle commands:

- load "adapter_dir" base "org/model": load a previously saved PEFT adapter. Shikhi can infer the base model from its own adapter metadata.
- merge brain to "merged_model": reload the base model in full precision, merge the adapter, and save a standalone Hugging Face model directory.
- export brain format gguf precision f16 to "model.gguf": convert the merged model using an existing llama.cpp checkout.
- quantize "model-f16.gguf" to q4_k_m "model-q4_k_m.gguf": run the locally built llama-quantize executable.
- smoke_test brain: generate a short response to verify that the loaded model can run inference.

GGUF conversion and quantisation require a local llama.cpp checkout. Set LLAMA_CPP_DIR to its directory; build llama.cpp with the options appropriate to the intended CPU/GPU environment. Shikhi does not clone, compile or install llama.cpp automatically. GGUF architecture support, quantisation type availability, memory requirements and runtime compatibility remain dependent on the upstream build and model. Export commands refuse to overwrite existing output paths.

### Reproducible training options (0.3.0 development branch)

The development branch also accepts these options in a teach statement:

- validation DATASET: evaluate on a separate validation dataset during training.
- save_steps N: save Trainer checkpoints every N steps (default 200).
- keep_checkpoints N: retain up to N checkpoints (default 3).
- resume auto: resume from the latest complete checkpoint when one exists; use resume none to start without automatic recovery.
- seed N: set the Trainer seed (default 42).
- max_length N: truncate tokenised examples to N tokens (default 1024).
- grad_accum N: accumulate gradients over N batches (default 1).

Example: teach brain with trainset epochs 3 lora 16 bits 4 validation validset save_steps 200 keep_checkpoints 3 resume auto seed 42 max_length 1024 grad_accum 4

Checkpoint recovery is based on the Hugging Face Trainer checkpoint format. Shikhi writes a run manifest containing the model identifier, training configuration and train/validation dataset fingerprints, and refuses automatic recovery when an existing checkpoint workspace does not match. It does not guarantee recovery if runtime storage is ephemeral or checkpoint files are incomplete. Store the .shikhi directory on persistent Kaggle output storage if you need it to survive a session reset.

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

## Push this project to GitHub

Create a new, empty repository named `shikhi-lang` under your GitHub account. Do not initialise it with a README, `.gitignore` or licence because those files are already managed in this local project.

From the project directory, run:

```bash
git init -b main
git add .
git status
git commit -m "Initial Shikhi 0.2.1 project"
git remote add origin https://github.com/shamiursunny/shikhi-lang.git
git push -u origin main
```

If your GitHub username or repository name differs, replace the remote URL with your repository's HTTPS or SSH URL. GitHub may ask you to authenticate in a browser or through your configured Git credential manager.

After pushing, open the repository's **Actions** tab and confirm that the `Shikhi tests` workflow passes on Python 3.10, 3.11 and 3.12. Do not create a release tag until the workflow is green and you have selected a project licence.

For a later update:

```bash
git add .
git status
git commit -m "Describe the change"
git push
```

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

- Kaggle GPU and Kaggle TPU workflows are marked production-ready based on maintainer-reported successful testing; exact hardware, model and dependency details are not yet recorded, and broader compatibility remains unverified.
- Model architectures may require custom LoRA target modules.
- `quiz` reports exact-match and token-overlap F1, which are simple text metrics, not semantic quality scores.
- A separately published adapter cannot yet be reopened in a new Shikhi process through a dedicated `load` command.
- Provider-generated datasets and programs require network access and should be reviewed before use.
- The overall Shikhi project remains alpha despite the scoped production-ready status of the maintainer-tested Kaggle GPU and TPU workflows. Do not use it for safety-critical workloads.

## Licence

Copyright (c) 2026 Shamiur Rashid Sunny ([shamiur.com](https://shamiur.com)). All rights reserved.

This project is proprietary software. See the [LICENSE](LICENSE) file for full terms and restrictions.


## Low-bit inference (experimental)

Shikhi 0.2.1 adds a separate low-bit **inference** route. It does not claim that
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
