# Shikhi

**Shikhi (শিখি)** is a bilingual English/Bangla domain-specific language for describing AI data preparation, model fine-tuning, evaluation, inference and model-artifact workflows. Shikhi programs are UTF-8 text files with the `.ai` extension.

- **Current release:** 0.3.0
- **Readiness:** Production-ready for the documented Shikhi language, interpreter and local CLI workflows, within the compatibility boundaries in this guide.
- **Interface:** local command-line interpreter
- **Author:** Shamiur Rashid Sunny · [shamiur.com](https://shamiur.com)
- **Repository:** [github.com/shamiursunny/shikhi-lang](https://github.com/shamiursunny/shikhi-lang)

> **Production-readiness statement (scope matters):** Shikhi 0.3.0 is **production-ready for the documented language, interpreter and local CLI workflows**: users can write and run supported `.ai` programs, prepare datasets, preview/check programs and use the documented model-artifact commands, provided they follow the installation and compatibility instructions below. The model-training pipeline has also completed a real maintainer-run Kaggle Tesla T4 smoke test, including adapter save, publish and reload; the maintainer separately reports a successful TPU test. These are configuration-specific workflow tests, not proof that every model, accelerator or dependency combination works.
>
> **Model quality is a separate question.** The recorded GPU experiment used only three training examples and one optimiser step, and did not demonstrate improved answer quality. The TPU run's original logs were not retained. Therefore, Shikhi's language/runtime readiness must not be interpreted as certification that a model trained with it is accurate, useful, safe or ready for consequential deployment. Evaluate each trained model on representative held-out data before using it. Shikhi is a local CLI tool, not a hosted, monitored, multi-tenant model-serving platform or a safety-certified system.

## What Shikhi does

Shikhi provides a small declarative workflow language around Python-based AI tooling. It is not a new neural-network framework and does not train a foundation model from scratch. Its training path uses Hugging Face Transformers, PEFT/LoRA, PyTorch and Datasets when those optional dependencies are installed.

A typical workflow can:

1. Load CSV, TSV, JSON or text/Markdown data.
2. Clean data and produce dataset-quality summaries.
3. Create reproducible train/validation/test splits.
4. Select a compatible Hugging Face causal language model.
5. Fine-tune a LoRA adapter.
6. Evaluate generated answers with exact-match and token-overlap metrics.
7. Save, load, publish or merge adapter/model artifacts.
8. Export and quantise GGUF files through a local llama.cpp installation.
9. Run supported low-bit inference backends.

The interpreter's core syntax and data-preparation features use the Python standard library. Training, inference and model conversion require their corresponding optional runtimes.

## Release and validation status

| Area | Current evidence and boundary |
|---|---|
| Release | Version 0.3.0 is published. The documented language/interpreter workflows are positioned as production-ready within the support boundaries in this README. The package metadata now uses the `Production/Stable` development-status classifier; this describes the documented release scope and does not imply universal hardware compatibility, model-quality guarantees or enterprise certification. |
| Automated tests | GitHub Actions is configured for Python 3.10, 3.11 and 3.12. It runs unit tests, syntax/plan checks and deterministic simulation scripts. Simulations use mocks; they are not hardware tests. |
| Kaggle GPU | The maintainer-supplied notebook records a real Tesla T4 training run, followed by adapter save, publish and reload. This confirms that pipeline path in that recorded environment. It was a small smoke test (one optimiser step, three training examples); it does not demonstrate useful model improvement or broad compatibility. |
| Kaggle TPU | The maintainer reports a successful TPU test. The original logs/configuration were not retained, so this is maintainer-reported rather than independently reproducible. The implementation expects native `torch_tpu` and compatible Transformers 5.x; a `torch_xla`-only runtime is not interchangeable. |
| CPU | The training code supports FP32 CPU training. Do not infer a completed CPU hardware test from unit tests or simulator output. |
| Multi-GPU | Shikhi 0.3.0 does not itself launch a DistributedDataParallel (DDP) training job. Model placement such as `device_map="auto"` is not proof of distributed data-parallel training. |
| Low-bit | 2-bit GGUF inference is delegated to llama.cpp on a compatible CPU or CUDA build. 1.58-bit BitNet inference is delegated to a configured BitNet.cpp CPU runner. These are inference paths, not low-bit fine-tuning. |

For a quick decision: **the Shikhi language and documented CLI workflows are ready for production use within the stated support boundaries; the AI model produced by a training run must be evaluated separately.** The detailed notebook-derived results, including training metrics, adapter reload, inference comparison and limitations, are recorded in [MODEL_DEVELOPMENT_STATUS.md](MODEL_DEVELOPMENT_STATUS.md). Record the exact hardware, model ID, precision, dependency versions, command, dataset fingerprint, logs and output paths for each new validation run.

## Compliance and responsible AI

Shikhi is developed with a compliance-aware approach. The repository documents selected international AI, data-protection, cybersecurity, intellectual-property and software-supply-chain requirements, including future commencement dates and jurisdiction-specific scope limitations.

**This is not a claim of worldwide legal compliance or regulatory certification.** Shikhi is a local AI workflow language and interpreter. Whether a law applies depends on the actual product, processing activity, market, legal role and downstream use. Users remain responsible for checking their datasets, model licences, personal-data permissions and deployment obligations.

The compliance documentation is maintained separately so that legal references can be reviewed without obscuring the language and command reference:

- [Global AI and software compliance register](COMPLIANCE.md)
- [Data governance and dataset rights](DATA_GOVERNANCE.md)
- [Responsible AI development and deployment](RESPONSIBLE_AI.md)
- [Software supply chain and third-party rights](SOFTWARE_SUPPLY_CHAIN.md)
- [Security policy and vulnerability reporting](SECURITY.md)

The register was reviewed on **18 December 2026** and is scheduled for quarterly review. Laws and commencement dates can change; consult the official sources linked in the documents and obtain qualified legal advice for a specific jurisdiction or deployment.

## Install

Python 3.10 or newer is required.

~~~bash
git clone https://github.com/shamiursunny/shikhi-lang.git
cd shikhi-lang

python -m venv .venv
~~~

Activate the environment:

**Windows PowerShell**

~~~powershell
.venv\Scripts\Activate.ps1
~~~

**macOS / Linux**

~~~bash
source .venv/bin/activate
~~~

Install Shikhi from the checked-out repository:

~~~bash
python -m pip install --upgrade pip
python -m pip install -e .
shikhi --version
shikhi --help
~~~

The repository install is editable. It installs the interpreter and command entry point; it does not install the optional machine-learning stack or publish Shikhi to PyPI.

### Optional dependencies

Install the training stack only when you need model fine-tuning:

~~~bash
python -m pip install -e ".[train]"
~~~

For CUDA BitsAndBytes training, install the quantisation extra in a compatible CUDA environment:

~~~bash
python -m pip install -e ".[train,quantization]"
~~~

For CPU llama.cpp Python bindings:

~~~bash
python -m pip install -e ".[lowbit-cpu]"
~~~

The GPU llama.cpp route requires a `llama-cpp-python` build compiled for the target CUDA toolchain and GPU architecture. The generic CPU extra does not provide CUDA offload.

Do not blindly upgrade or replace a hosted notebook's PyTorch installation. PyTorch, CUDA, Transformers, PEFT, Datasets, Accelerate, BitsAndBytes and TorchTPU compatibility is environment-specific. Pin and test a known-good dependency set before a repeatable deployment.

## Run a Shikhi program

The recommended command is:

~~~bash
shikhi run examples/test.ai --check
shikhi run examples/test.ai --plan
~~~

The shorter legacy form remains supported:

~~~bash
shikhi examples/test.ai --plan
~~~

There are three distinct modes:

| Command | Behaviour |
|---|---|
| `shikhi run file.ai --check` | Parses syntax only. No dataset reads, model downloads, training or provider calls. |
| `shikhi run file.ai --plan` | Previews operations. Referenced local datasets may be read. No model training or external provider/network calls are performed by the plan handlers. |
| `shikhi run file.ai` | Executes the program's live operations. It may access local data, download models, call a configured provider, train and write files. |

Always inspect a program before live execution. The repository's `examples/test.ai` is a real training example when run without `--check` or `--plan`; it selects `distilgpt2`, trains on the small sample CSV and publishes an adapter. It is for learning and smoke testing, not a production dataset or quality benchmark.

## First workflow

The sample dataset is `examples/sample_qa.csv`. It contains only four example rows. From the repository root:

~~~bash
shikhi run examples/test.ai --check
shikhi run examples/test.ai --plan
~~~

To train live, install the optional training dependencies and choose a compatible device/precision. The example requests FP32, which is the conservative CPU route. A live run writes its working artifacts beneath `.shikhi/` and publishes the adapter to the destination in the program. Existing output directories are not silently overwritten.

### Write your own `.ai` program

Example for a small CPU smoke test:

~~~ai
mission "My first Shikhi assistant"

knowledge "data/qa.csv" named rawdata
clean rawdata remove_empty
clean rawdata remove_duplicates
divide rawdata 80/20 into trainset, testset seed 42

brain "distilgpt2"
teach brain with trainset epochs 1 lora 8 bits 32 device cpu

quiz brain on testset
talk "What is the purpose of this assistant?"
publish brain to "my_assistant_adapter"
~~~

Your CSV/TSV instruction dataset should contain `instruction` and `output` columns. JSON data can be a list of record objects. Text/Markdown files can be used as text corpora; instruction-style evaluation requires instruction/output records. Use a sufficiently large, representative and lawfully obtained dataset for any serious evaluation. A four-row sample cannot support claims about generalisation.

For the full Kaggle GPU setup, notebook cell explanations, dataset mounting, output persistence and TPU runtime checks, see the [Kaggle guide](KAGGLE_GUIDE.md) and [Kaggle Quickstart notebook](KAGGLE_QUICKSTART.ipynb).

## Complete Shikhi language command reference

The Shikhi 0.3.0 interpreter registers **20 built-in language commands**. Each command has an English keyword and a Bangla keyword alias. These are executable statements implemented in the parser and handler registry in shikhi.py, not proposed or planned features.

A Shikhi program is a UTF-8 text file ending in .ai. The interpreter reads it from top to bottom; each non-empty line is one statement. Use double quotes for paths, model identifiers and text containing spaces. Lines ending in a colon are currently ignored; they do not introduce executable blocks, loops or conditional bodies.

### 1. Project goal and data preparation

| Command | Bangla keyword | Syntax | What it does |
|---|---|---|---|
| **mission** | লক্ষ্য | mission "Build a support assistant" | Sets the descriptive goal for the current program. |
| **knowledge** | তথ্য | knowledge "data/qa.csv" named training_data | Loads a local CSV, TSV, TXT, MD or JSON dataset. If named is omitted, the file name becomes the dataset name. |
| **download** | ডাউনলোড | download "org/dataset" split train named source limit 5000 | Downloads a Hugging Face dataset split. The split defaults to train; limit is optional. Review dataset licensing and terms yourself. |
| **clean** | পরিষ্কার | clean source remove_duplicates | Cleans a loaded dataset using remove_empty, remove_duplicates or max_chars N. |
| **divide** | ভাগ | divide source 80/10/10 into train, valid, test seed 42 | Shuffles and splits a dataset into two or three named datasets. Percentages must be positive integers adding to 100. |
| **report** | প্রতিবেদন | report train | Reports row count, columns, empty cells, duplicate rows and total characters. |
| **show** | দেখাও | show train or show mission | Displays a dataset summary and sample row, the project mission, or known dataset names. |

Accepted local data formats:

- **CSV/TSV:** a header row and either instruction plus output columns, or a single text column.
- **JSON:** a record object or a list of record objects with the same accepted structure.
- **TXT/MD:** paragraphs separated by blank lines are loaded as text records.
- Training and instruction-style evaluation require instruction and output values.

### 2. Model selection and fine-tuning

| Command | Bangla keyword | Syntax | What it does |
|---|---|---|---|
| **brain** | মস্তিষ্ক | brain "distilgpt2" | Selects a Hugging Face causal-language-model identifier. It selects the model; it does not itself download or train it. |
| **teach** | শেখাও | teach brain with train epochs 3 lora 16 bits 16 device gpu | Runs the implemented LoRA fine-tuning pipeline using the selected base model and a named dataset. |

The teach command supports these options. Defaults apply when an option is omitted.

| Option | Default | Meaning and accepted boundary |
|---|---:|---|
| epochs | 3 | Training epochs, integer 1–100. |
| lora | 16 | LoRA rank, integer 1–256. |
| bits | 4 | Training precision/quantisation setting: 4, 8, 16 or 32. Actual availability depends on device and installed backend. |
| device | auto | auto, cpu, gpu or tpu. |
| lr | 0.0002 | Learning rate, greater than 0 and at most 1. |
| batch | 2 | Per-device batch size, integer 1–1024. |
| save_steps | 200 | Checkpoint save interval, integer 1–1,000,000. |
| keep_checkpoints | 3 | Number of checkpoints to retain, integer 1–100. |
| resume | auto | auto, none or a checkpoint path. |
| validation | none | Name of a separately loaded validation dataset. It must differ from the training dataset. |
| seed | 42 | Integer random seed. |
| max_length | 1024 | Token sequence length, integer 8–131072. |
| grad_accum | 1 | Gradient accumulation steps, integer 1–1024. |

Example with validation and checkpoint controls:

~~~ai
brain "distilgpt2"
teach brain with trainset epochs 3 lora 8 bits 16 device gpu lr 0.0002 batch 2 validation validset seed 42 max_length 512 grad_accum 4 save_steps 100 keep_checkpoints 2 resume auto
~~~

**What teach means:** it fine-tunes a compatible existing causal language model with LoRA. It is not a command for pre-training a foundation model from scratch. Hardware, precision, model architecture and dependency compatibility still apply. The current TPU route rejects 4-bit and 8-bit training; use the documented supported precision path in a compatible TorchTPU environment.

### 3. Evaluation and model interaction

| Command | Bangla keyword | Syntax | What it does |
|---|---|---|---|
| **quiz** | পরীক্ষা | quiz brain on testset | Generates answers for instruction/output records and reports exact-match and whitespace-token F1. |
| **talk** | কথা | talk "What does this model do?" | Sends a prompt to the active trained/loaded model, or the configured low-bit inference backend. |
| **smoke_test** | স্মোক_টেস্ট | smoke_test brain "Reply with READY." | Runs a short inference check against the active model. Without a prompt it uses a READY prompt. |

Save a machine-readable evaluation report:

~~~ai
quiz brain on testset save "reports/evaluation.json"
~~~

The built-in quiz metrics are text-overlap metrics, not semantic or human evaluation. A high score on a small or unrepresentative dataset is not proof of model quality.

### 4. Adapter and model lifecycle

| Command | Bangla keyword | Syntax | What it does |
|---|---|---|---|
| **publish** | প্রকাশ | publish brain to "published_adapter" | Copies the current trained adapter to a new relative directory inside the working directory. It refuses to overwrite an existing destination. |
| **load** | লোড | load "published_adapter" base "org/base-model" | Loads an existing PEFT/LoRA adapter and its base model for inference or merging. The base model may be read from Shikhi metadata; otherwise provide it explicitly. |
| **merge** | মার্জ | merge brain to "merged_model" | Merges the active adapter into its base model and saves a standalone Hugging Face model directory. |
| **export** | রপ্তানি | export brain format gguf precision f16 to "model.gguf" | Converts a previously merged Hugging Face model to GGUF through a local llama.cpp checkout configured with LLAMA_CPP_DIR. Precision: f16, bf16 or f32. |
| **quantize** | কোয়ান্টাইজ | quantize "model.gguf" to q4_k_m "model-q4.gguf" | Quantises an existing GGUF file using the local llama.cpp llama-quantize executable. Supported types: Q2_K, Q3_K_M, Q4_0, Q4_K_M, Q5_K_M, Q6_K and Q8_0. |

The normal artifact sequence is:

~~~ai
teach brain with trainset epochs 3 lora 8 bits 16 device gpu
quiz brain on testset save "reports/evaluation.json"
publish brain to "adapter_release"
load "adapter_release" base "distilgpt2"
smoke_test brain "Reply with READY."
merge brain to "merged_model"
export brain format gguf precision f16 to "model-f16.gguf"
quantize "model-f16.gguf" to q4_k_m "model-q4_k_m.gguf"
~~~

Run only the stages you need. GGUF export and quantisation are not required when using a PEFT adapter directly with Transformers.

### 5. Low-bit inference

| Command | Bangla keyword | Syntax | What it does |
|---|---|---|---|
| **lowbit** | লোবিট | lowbit "models/model.gguf" precision 2 backend llamacpp device cpu | Selects a local low-bit inference model and backend. It does not download, train or quantise the model. |

Supported configurations in this release:

- **2-bit GGUF:** precision 2, backend llamacpp, device cpu or gpu. GPU use requires a CUDA-enabled llama.cpp Python binding built for the target environment.
- **1.58-bit BitNet:** precision 1.58, backend bitnet, device cpu. The documented BitNet.cpp runner is CPU-only; GPU selection is rejected.
- The low-bit model must already exist locally and use the .gguf extension. The runtime/toolchain must confirm that it is a compatible model.

Example:

~~~ai
lowbit "models/model-q2.gguf" precision 2 backend llamacpp device cpu
talk "Summarise the model's purpose."
~~~

### 6. AI helper/provider integration

The agent command connects to a configured chat-completion provider for dataset-example generation or draft-program creation. It is an optional network integration, not a local training engine.

| Command form | What it does |
|---|---|
| agent "pollinations" | Selects the default Pollinations-compatible endpoint; no API key is configured by default. |
| agent "groq" | Selects Groq; requires the GROQ_API_KEY environment variable. |
| agent "gemini" | Selects Gemini; requires the GEMINI_API_KEY environment variable. |
| agent "openai" | Selects OpenAI; requires the OPENAI_API_KEY environment variable. |
| agent make 100 examples about "topic" named generated_data | Requests up to 500 instruction/output examples, validates returned JSONL records and writes a CSV file. Review generated data before training. |
| agent suggest | Requests a Shikhi program draft and saves it as suggested.ai. Review and check it before running. |

Example:

~~~ai
agent "groq"
agent make 50 examples about "Bangla customer support" named support_data
report support_data
~~~

Provider calls need network access and may send the supplied topic or prompt to the selected external service. Do not send confidential or personal data unless the provider's terms and your permissions allow it.

### 7. Built-in help and CLI commands

| Command | Purpose |
|---|---|
| help / সাহায্য | Prints the interpreter's built-in command summary. |
| shikhi --version | Prints the installed interpreter version. |
| shikhi --help | Prints CLI usage. |
| shikhi run program.ai | Executes a .ai program. |
| shikhi run program.ai --check | Parses the program only; it does not run handlers, read datasets, download models or import ML runtimes. |
| shikhi run program.ai --plan | Previews the intended workflow. Some local data may be read; live training and provider network calls are skipped by preview handlers. |

The shorter legacy form shikhi program.ai is also accepted. --check and --plan are mutually exclusive.

### 8. All 20 language keywords at a glance

| # | English | বাংলা | Main workflow stage |
|---:|---|---|---|
| 1 | mission | লক্ষ্য | Project goal |
| 2 | knowledge | তথ্য | Local data import |
| 3 | download | ডাউনলোড | Dataset acquisition |
| 4 | clean | পরিষ্কার | Data cleaning |
| 5 | divide | ভাগ | Dataset splitting |
| 6 | report | প্রতিবেদন | Dataset analysis |
| 7 | show | দেখাও | Inspect current state |
| 8 | brain | মস্তিষ্ক | Base-model selection |
| 9 | teach | শেখাও | LoRA fine-tuning |
| 10 | quiz | পরীক্ষা | Model evaluation |
| 11 | talk | কথা | Inference |
| 12 | smoke_test | স্মোক_টেস্ট | Inference sanity check |
| 13 | publish | প্রকাশ | Save/copy adapter |
| 14 | load | লোড | Load adapter |
| 15 | merge | মার্জ | Merge adapter |
| 16 | export | রপ্তানি | Convert merged model to GGUF |
| 17 | quantize | কোয়ান্টাইজ | GGUF quantisation |
| 18 | lowbit | লোবিট | Low-bit inference setup |
| 19 | agent | সহকারী | AI helper/provider integration |
| 20 | help | সাহায্য | In-language help |

**Important scope note:** “End-to-end AI model development language” describes the workflow Shikhi orchestrates across these implemented commands: data acquisition/preparation, existing-model selection, LoRA fine-tuning, evaluation, inference, adapter/model lifecycle, conversion and low-bit inference. It does not mean every algorithm or model architecture is implemented natively in Shikhi. The interpreter delegates specialised ML, model-hub and conversion work to its Python libraries and external runtimes. The current .ai language does not implement general-purpose constructs such as variables, user-defined functions, loops, conditionals or arbitrary Python execution.

---

## Hardware and precision support

The requested device is selected with `device auto`, `device cpu`, `device gpu` or `device tpu` in a `teach` statement.

| Route | Implemented boundary |
|---|---|
| CPU training | FP32 (`bits 32`). CPU 4-bit, 8-bit and FP16 training are rejected by the current training path. |
| CUDA GPU training | FP16 training and optional 4-bit/8-bit BitsAndBytes quantised loading, subject to compatible CUDA, GPU, model and package versions. |
| Native TPU training | Uses `torch_tpu` and requires a compatible Transformers 5.x runtime. The current implementation accepts BF16 (`bits 16`) and FP32 (`bits 32`); TPU 4-bit/8-bit training is rejected. |
| Kaggle TPU | Only treat a Kaggle runtime as supported when it exposes the native TorchTPU interface required by Shikhi. A PyTorch/XLA-only runtime is not the same backend. The maintainer's successful test is reported but not independently reproducible from saved logs. |
| Multi-GPU distributed training | No Shikhi-managed DDP launch is provided in 0.3.0. Do not infer multi-GPU training support from multiple visible GPUs or automatic model placement. |

Precision is not a universal promise. For example, the code selects BF16 for its native TPU 16-bit route, while CUDA 16-bit training uses FP16. Confirm the actual runtime and selected dtype in the logs for each test.

### Low-bit inference is separate from training

- **2-bit GGUF:** uses llama.cpp through a compatible CPU or CUDA-enabled `llama-cpp-python` build. Supply a compatible, already-quantised GGUF model.
- **1.58-bit BitNet:** uses the configured BitNet.cpp runner on CPU. 1.58-bit means ternary weights; it is not literal binary 1-bit.
- **Not implemented:** literal binary 1-bit model support, low-bit LoRA training, BitNet GPU execution through the documented runner, and TPU low-bit inference.

See `examples/lowbit_2bit_cpu.ai`, `examples/lowbit_2bit_gpu.ai` and `examples/lowbit_158_cpu.ai` for the corresponding syntax examples.

## Model lifecycle and artifacts

The interpreter includes commands for adapter/model lifecycle operations:

- `teach`: fine-tune and save a PEFT/LoRA adapter.
- `quiz`: generate answers for an instruction/output evaluation dataset and report exact match and token F1.
- `publish`: copy the current adapter to a new relative output directory; existing destinations are not overwritten.
- `load`: load an existing PEFT adapter with its base model. Supply the base model explicitly if the adapter metadata does not identify it.
- `merge`: merge a loaded/trained adapter into a full-precision base model.
- `export`: convert a merged model to GGUF using a local llama.cpp checkout.
- `quantize`: quantise a GGUF file using the local llama.cpp quantiser.
- `smoke_test`: run a short generation check on a loaded model.

Training writes a run manifest and checkpoint directory under `.shikhi/`. The manifest records model/configuration/data fingerprints so Shikhi can reject unsafe automatic resume attempts when the run no longer matches. Keep checkpoints and model artifacts in persistent storage; hosted notebook sessions may be deleted.

**Known adapter compatibility issue:** PR [#4](https://github.com/shamiursunny/shikhi-lang/pull/4) proposes tokenizer fallback for externally supplied PEFT adapters that do not include tokenizer files. It remains separate from the current `main` release until merged. Adapters created by Shikhi's own training path save tokenizer assets with the adapter.

## Evaluation: interpret results correctly

The `quiz` command reports:

- **Exact match:** the proportion of generated answers that match the reference after the implementation's normalisation.
- **Token F1:** whitespace-token overlap between generated and reference answers.

These are lightweight text-overlap metrics. They are not semantic correctness, factuality, safety, robustness, bias, privacy or task-success measures. A high score on a tiny or contaminated test set is not proof of production quality. Keep training, validation and final test data separate; avoid duplicate or near-duplicate leakage; review generated outputs with task-appropriate human evaluation.

For a meaningful model evaluation, define the task, document data provenance/licences, use a representative held-out test set, compare against the base model under identical prompts and generation settings, and retain the full report and logs.

## Security, privacy and operational boundaries

Before using Shikhi with sensitive or business data:

- Review the source code and every `.ai` program before live execution.
- Do not put API keys in source files, notebooks or Git history. Supply provider credentials through environment variables or the host's secret manager.
- Check the provider, endpoint, data-retention terms and jurisdiction before sending prompts or datasets to an external AI service.
- Verify dataset licences, consent, provenance and permitted use.
- Treat AI-generated examples as unverified data; inspect them for factual errors, unsafe content and duplication.
- Use least-privilege filesystem permissions and isolate untrusted programs and model files.
- Back up datasets, checkpoints and published adapters before cleanup or retraining.
- Pin dependencies and review security advisories before deploying in a controlled environment.

Shikhi is a local CLI workflow tool. The repository does not provide a hosted inference API, authentication layer, multi-tenant isolation, request queue, autoscaling service, monitoring/SLO system, model rollback service or managed secret store. Those capabilities must be designed and validated separately if a production application requires them.

## Known limitations

1. Production/Stable is a package maturity classifier, not a claim of universal compatibility, model-quality guarantees or enterprise certification. Use only the documented and tested workflows and compatibility boundaries described above.
2. Hardware and model compatibility is configuration-specific; no universal accelerator matrix is certified.
3. The recorded GPU smoke run is too small to establish useful learning or model quality; the TPU test has no retained run log for independent reproduction.
4. Shikhi 0.3.0 does not provide a Shikhi-managed DDP multi-GPU training launcher.
5. The `quiz` metrics are lexical overlap metrics, not semantic evaluation.
6. External PEFT adapters without tokenizer assets need the pending tokenizer-fallback change (PR #4).
7. GGUF export/quantisation requires a separately installed and built llama.cpp toolchain.
8. The BitNet 1.58-bit route requires a separately installed BitNet.cpp runner.
9. The repository is not a hosted model-serving platform and does not provide production service guarantees.

## Production deployment gate

Do not promote a Shikhi workflow to production solely because the CLI installs or a notebook cell completes. Before any consequential use, the deployment owner should complete and retain evidence for all applicable items:

- [ ] Pin Python and all direct/transitive dependencies; record CUDA/TorchTPU and driver/runtime versions.
- [ ] Validate the exact base model, tokenizer, adapter, precision and target hardware.
- [ ] Use licensed, representative and versioned training/validation/test data with leakage checks.
- [ ] Run a repeatable training job with more than a trivial smoke-test step count; verify checkpoint resume and recovery.
- [ ] Compare base and fine-tuned models on a held-out task-specific evaluation suite.
- [ ] Review factuality, safety, privacy, bias and failure cases with appropriate human oversight.
- [ ] Validate model loading, merge/export/quantisation and inference on the actual deployment runtime, if those paths are used.
- [ ] Add application-level authentication, authorisation, secret management, logging, monitoring, rate limits, backup, rollback and incident procedures where required.
- [ ] Document acceptance thresholds, known failure modes, owners and a rollback plan.

Passing this checklist is the responsibility of the deployment owner and does not convert the Shikhi package into a certified or safety-critical system.

## Development and tests

From the repository root:

~~~bash
python -m py_compile shikhi.py tests/test_shikhi.py
python -m unittest discover -s tests -p "test_*.py" -v
python simulate_shikhi.py
python simulate_lowbit.py
shikhi run examples/test.ai --check
shikhi run examples/test.ai --plan
~~~

The unit tests and simulation scripts validate software behaviour under test conditions. Simulation uses mocked runtime/device behaviour; it does not prove real model training, accelerator execution, memory usage, throughput or answer quality.

GitHub Actions is defined in `.github/workflows/tests.yml` and targets Python 3.10–3.12. Check the Actions result for the exact commit you intend to deploy. Do not use a green workflow run from a different branch or commit as evidence for your own deployment.

## Project layout

~~~text
shikhi-lang/
├── shikhi.py
├── pyproject.toml
├── README.md
├── KAGGLE_GUIDE.md
├── KAGGLE_QUICKSTART.ipynb
├── examples/
│   ├── sample_qa.csv
│   ├── test.ai
│   ├── end_to_end_preview.ai
│   └── lowbit_*.ai
├── tests/
│   └── test_shikhi.py
├── simulate_shikhi.py
├── simulate_lowbit.py
└── .github/workflows/tests.yml
~~~

## Licence and ownership

Copyright (c) 2026 Shamiur Rashid Sunny ([shamiur.com](https://shamiur.com)). All rights reserved.

Shikhi is distributed under the proprietary terms in [LICENSE](LICENSE). Public visibility of the repository does not grant permission to copy, modify, redistribute, sublicense or commercially use the software. Read the full licence before use.

---

**Project owner and author:** Shamiur Rashid Sunny  
**Website:** [shamiur.com](https://shamiur.com)  
**Repository:** [shamiursunny/shikhi-lang](https://github.com/shamiursunny/shikhi-lang)
