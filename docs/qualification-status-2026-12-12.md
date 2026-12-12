# Shikhi qualification status: 2026-12-12

## Verified result: single-node, two-GPU DDP

Repository: `shamiursunny/shikhi-lang`  
Qualification branch: `docs/shikhi-result-50-ddp-production-qualification-2026-12-12`  
DDP source implementation: commit `134d1910dd5a032d8c110abcefc5af470f534c71`  
DDP harness instrumentation commit: `39251f64bffe72dc8ee3cb5d384b5eb00cf65ebf`

The maintainer ran the qualification harness in Kaggle with Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 and two Tesla T4 GPUs. The launch used one node and two worker processes:

```bash
python tests/kaggle_ddp_production_qualification.py --launch-local
```

Observed result:

- Launcher exit code: 0.
- Both ranks reported and completed training.
- Both ranks reported `trainer_wrapper=DistributedDataParallel` and `trainer_wrapper_is_ddp=true`.
- Both ranks reported `world_size=2`, with local ranks 0 and 1 using CUDA devices 0 and 1 respectively.
- The distributed process group was initialized at Trainer construction, before training, and after training.
- Each rank completed 48 global steps over three epochs.
- No rank errors were reported.
- Rank 0 wrote the expected adapter artifacts: `adapter_config.json`, `adapter_model.safetensors`, and `shikhi_model.json`.
- The process group was cleaned up after the Shikhi run.

This is direct evidence that the tested Shikhi path used Hugging Face Trainer DDP on one Kaggle host with two local GPUs. It is not evidence for multi-node training, TPU, other GPU models, other precision modes, or production readiness.

## Training quality limitation

The qualification dataset was synthetic and contained 80 examples (64 train, 8 validation and 8 test). The observed exact-match score was 0.000 on both rank reports; token F1 was 0.020 and 0.032. This is not a representative quality evaluation and does not establish useful real-world model quality.

## Non-blocking environment warnings observed

- NCCL barrier warned that the device ID was inferred.
- Transformers warned that `torch_dtype` is deprecated in favour of `dtype`.
- PEFT adjusted `fan_in_fan_out` for Conv1D.
- Hugging Face Hub requests were unauthenticated.
- Transformers selected its default causal-LM loss because `loss_type` was not recognised.
- Kaggle's environment-wide `pip check` reported pre-existing package conflicts. The harness treated this as informational.
- `pip-audit` was unavailable; no vulnerability scan was completed.

These warnings did not prevent the observed DDP run. They remain items for a later compatibility and security review.

## Next qualification: checkpoint interruption and fresh-process resume

A new harness has been added:

`tests/kaggle_checkpoint_recovery_qualification.py`

It creates a disposable synthetic-data workspace, runs training until the first checkpoint is saved, deliberately interrupts the run, verifies checkpoint state files, and launches a second independent `torchrun` process to resume. It records per-rank resume arguments and final global steps and checks the final adapter artifacts.

Run the single-GPU resume qualification first:

```bash
python tests/kaggle_checkpoint_recovery_qualification.py --mode single
```

Then run the two-GPU single-node DDP resume qualification:

```bash
python tests/kaggle_checkpoint_recovery_qualification.py --mode ddp
```

Each mode uses a new temporary workspace and does not touch the existing Result 50 or DDP qualification artifacts. Preserve the printed JSON summary and the workspace's `evidence/` directory. Do not interpret a test harness being committed as a test having passed; both commands still require execution in Kaggle.

## Qualification ledger

| Area | Status |
|---|---|
| Python compile and regression suite | Passed; 67 tests |
| Shikhi syntax and plan checks | Passed |
| Two-GPU DataParallel | Passed in separate Result 50 run |
| Single-node, two-GPU DDP | Passed with direct Trainer wrapper evidence |
| Single-GPU checkpoint interruption/resume | Pending Kaggle execution |
| Two-GPU DDP checkpoint interruption/resume | Pending Kaggle execution |
| Fresh-process adapter reload and inference | Pending |
| Representative held-out quality/generalisation | Pending |
| Dependency vulnerability scan and security review | Pending |
| Reproducibility, failure recovery and operational monitoring | Pending |
| Production readiness | **NOT CERTIFIED** |

## Scope constraints

- Keep all qualification changes on this feature branch.
- Do not modify or merge into remote `main`.
- Multi-node training is excluded.
- TPU testing is excluded.
- Do not change the already-qualified DDP implementation without a specific failing test and a minimal, evidence-backed fix.
