# Shikhi

**Shikhi** (শিখি) is a bilingual English/Bangla language for describing AI data-preparation, fine-tuning, evaluation, inference and model-packaging workflows. Programs use the `.ai` extension. Every keyword exists in both English and Bangla.

```ai
mission "Bangla help desk"

knowledge "data.csv" named mydata
clean mydata remove_duplicates
divide mydata 80/10/10 into trainset, validset, testset seed 42

brain "organisation/model-name"
teach brain with trainset epochs 3 lora 16 bits 32 validation validset
quiz brain on testset save "reports/final.json"
publish brain to "my_assistant"
```

## Status

| Area | Status |
|---|---|
| Language, parser, data tools, CLI, safety layer | **Beta.** Fully unit-tested (stdlib `unittest`, 120+ tests), standard-library only. |
| Fine-tuning, inference, merge, GGUF export | **Not yet re-validated on hardware in 0.4.0.** The training core is carried over from 0.3.0; unit and mocked-simulation tests pass. See [docs/VALIDATION.md](docs/VALIDATION.md). |
| Kaggle GPU / TPU (0.2.1) | Maintainer-reported working for the configurations tested then. Exact hardware, model and package versions were not recorded. |

A stable 1.0 requires the live checks in [docs/VALIDATION.md](docs/VALIDATION.md) to pass and be recorded. CI uses mocks; it is not a physical-device test.

## Install

Python 3.10+.

```bash
git clone https://github.com/shamiursunny/shikhi-lang.git
cd shikhi-lang
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e .                             # core: standard library only
python -m pip install -e ".[train]"                    # + fine-tuning stack
python -m pip install -e ".[train,quantization]"       # + 4/8-bit (CUDA only)
shikhi --version && shikhi doctor
```

## Use

```bash
shikhi run examples/test.ai --check     # syntax only; reports every error, touches nothing
shikhi run examples/test.ai --plan      # preview: loads local data, no training/network/writes
shikhi run examples/test.ai             # LIVE: trains, downloads models, writes files
shikhi run examples/test.ai --plan --json   # machine-readable output for CI
shikhi doctor                           # environment diagnostics
```

`shikhi examples/test.ai` (without `run`) and `python -m shikhi ...` also work.

> **Running without `--plan` performs real operations.** The bundled example downloads `distilgpt2`, trains a LoRA adapter and publishes it. Review a program with `--check` and `--plan` first.

Exit codes: `0` success · `1` runtime/data/config error · `2` syntax or usage error · `3` missing optional dependency or tool · `130` interrupted. See [docs/OPERATIONS.md](docs/OPERATIONS.md).

Errors point at the exact spot:

```text
line 3: unknown teach option "epohcs"
   -> teach brain with trainset epohcs 3
                                ^
   hint: did you mean "epochs"?
```

## Documentation

| Document | Contents |
|---|---|
| [docs/LANGUAGE.md](docs/LANGUAGE.md) | Complete language reference with every keyword, option, limit and error |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Environment variables, exit codes, files written, JSON output, Docker, CI use |
| [docs/VALIDATION.md](docs/VALIDATION.md) | What is and is not validated; live test harness and checklist |
| [docs/KAGGLE_GUIDE.md](docs/KAGGLE_GUIDE.md) | Running Shikhi in Kaggle notebooks (CPU, GPU, TPU) |
| [docs/TPU_VALIDATION.md](docs/TPU_VALIDATION.md) | TPU precision support and validation notes |
| [SECURITY.md](SECURITY.md) | Threat model, safety rules, reporting vulnerabilities |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup, tests, release process |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

## Bilingual keywords

| English | Bangla | Purpose |
|---|---|---|
| `mission` | `লক্ষ্য` | Set the project goal |
| `knowledge` | `তথ্য` | Load a dataset |
| `download` | `ডাউনলোড` | Download a Hugging Face dataset split |
| `clean` | `পরিষ্কার` | Remove empty/duplicate/overlong records |
| `report` | `প্রতিবেদন` | Dataset quality summary |
| `divide` | `ভাগ` | Seeded 2- or 3-way split |
| `brain` | `মস্তিষ্ক` | Select a base model |
| `teach` | `শেখাও` | Fine-tune with LoRA |
| `quiz` | `পরীক্ষা` | Evaluate (exact match, token F1) |
| `load` | `লোড` | Load a saved adapter |
| `merge` | `মার্জ` | Merge adapter into a standalone model |
| `export` | `রপ্তানি` | Convert to GGUF (needs llama.cpp) |
| `quantize` | `কোয়ান্টাইজ` | Quantise GGUF (needs llama.cpp) |
| `smoke_test` | `স্মোক_টেস্ট` | Quick inference check |
| `publish` | `প্রকাশ` | Copy adapter + SHA-256 manifest |
| `talk` | `কথা` | Ask the model |
| `lowbit` | `লোবিট` | 1.58-bit BitNet / 2-bit GGUF inference |
| `show` | `দেখাও` | Inspect state |
| `agent` | `সহকারী` | Helper model: generate data or draft a program |
| `help` | `সাহায্য` | Command help |

## Hardware support (training)

| Precision | CPU | CUDA GPU | TPU |
|---|---|---|---|
| 32-bit | yes | yes | initial path |
| 16-bit | no | yes | initial path (BF16) |
| 8 / 4-bit | no | yes (bitsandbytes) | rejected |
| 2-bit GGUF / 1.58-bit BitNet | inference only (separate route) | llama.cpp build with GPU offload (2-bit) | not implemented |

"Initial path" means the code route exists but needs hardware/model validation. Low-bit *inference* is separate from fine-tuning, which supports 4, 8, 16 and 32 bits. 1.58-bit is BitNet ternary, not literal 1-bit.

## What changed in 0.4.0

Package layout, strict parser with located errors, safe path/size/overwrite rules, atomic writes, JSONL support, `--json`, `shikhi doctor`, publish manifests, CI/security scaffolding, and fixes for Bangla text corruption in escaped strings and a train/inference prompt mismatch for chat-template models. Details in [CHANGELOG.md](CHANGELOG.md).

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

## Licence

Copyright (c) 2026 Shamiur Rashid Sunny ([shamiur.com](https://shamiur.com)). All rights reserved. Proprietary software; see [LICENSE](LICENSE).
