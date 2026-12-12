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

## Checkpoint interruption and fresh-process resume: passed

The harness `tests/kaggle_checkpoint_recovery_qualification.py` creates an isolated synthetic-data workspace, interrupts training after the first checkpoint save, verifies Trainer/optimizer/scheduler state, then starts a separate `torchrun` process to resume.

### Single-GPU recovery: passed

Kaggle execution of `python3 tests/kaggle_checkpoint_recovery_qualification.py --mode single` passed. A new one-worker process resumed from `checkpoint-1` and completed at global step 40. The checkpoint contained `trainer_state.json`, `optimizer.pt` and `scheduler.pt`; final adapter artifacts were present. The harness reported both interruption and resume checks as passed.

### Two-GPU single-node DDP recovery: passed

Kaggle execution of `python3 tests/kaggle_checkpoint_recovery_qualification.py --mode ddp` passed on two Tesla T4 GPUs with Python 3.13.16, PyTorch 2.11.0+cu130 and CUDA 13.0.

- Interruption and resume launcher exit codes: 0.
- Both interruption workers (rank 0 and rank 1) recorded `world_size=2`, `trainer_world_size=2`, and a controlled interruption at global step 1.
- The pre-resume `checkpoint-1` contained `trainer_state.json`, `optimizer.pt` and `scheduler.pt`; recorded Trainer global step was 1.
- A separate two-worker `torchrun` invocation resumed from `.shikhi/checkpoints/checkpoint-1`.
- Both resume workers reported successful training completion, `world_size=2`, and final global step 20.
- The post-resume `checkpoint-20` contained Trainer, optimizer and scheduler state; recorded global step was 20.
- Final `adapter_config.json`, `adapter_model.safetensors` and `shikhi_model.json` were present.
- Harness flags: `controlled_interruption_and_checkpoint_pass=true` and `resume_and_final_artifact_pass=true`.

The intentional `ControlledInterruption` exception and its wrapped `ShikhiError` are expected test behavior. The harness recognised the interruption on both ranks and returned exit code 0. Warnings about inferred NCCL barrier device IDs, deprecated `torch_dtype`, PEFT Conv1D fan-in/fan-out adjustment, unauthenticated Hugging Face Hub requests and default causal-LM loss did not prevent this run. They remain compatibility/operational review items.

These results qualify the tested single-GPU and single-node two-GPU checkpoint recovery paths only. They do not establish recovery on other hardware, quantisation modes, multi-node execution, TPU, model quality or production readiness. Preserve the Kaggle JSON summaries and temporary workspace evidence directories as run artifacts.

## Qualification ledger

| Area | Status |
|---|---|
| Python compile and regression suite | Passed; 67 tests |
| Shikhi syntax and plan checks | Passed |
| Two-GPU DataParallel | Passed in separate Result 50 run |
| Single-node, two-GPU DDP | Passed with direct Trainer wrapper evidence |
| Single-GPU checkpoint interruption/resume | **Passed**; new process resumed checkpoint-1 and completed at step 40 |
| Two-GPU DDP checkpoint interruption/resume | **Passed**; both ranks resumed checkpoint-1 and completed at step 20 |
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

## Fresh-process adapter reload, GPU inference and SFT preprocessing: passed

A subsequent Kaggle session re-cloned the qualification branch and tested the saved adapter produced by the DDP recovery run. The recovered workspace was `/tmp/shikhi_recovery_ddp_tbja588k`.

### Adapter metadata and artifacts

- Base model: `distilgpt2`.
- PEFT type: LoRA; task type: causal language modelling.
- LoRA rank 8, alpha 16, dropout 0.05; target module `c_attn`.
- The adapter directory contained `adapter_config.json`, `adapter_model.safetensors` and `shikhi_model.json`.
- Shikhi metadata recorded 40 training examples, zero validation examples, two epochs, 20 maximum steps, and training loss 7.104244432951274.
- The recovery dataset had 40 rows, `instruction` and `output` columns, no empty cells or exact duplicates, and 3,310 characters. The examples were artificial recovery fixtures with near-identical instructions and a repeated fixed output. They are not a representative language-quality dataset.

### Fresh-process adapter reload and CPU generation

A separate Python process loaded the DistilGPT2 base model, tokenizer and PEFT adapter, then generated text. The process exited with code 0 and reported successful adapter reload and generation. This established that the saved adapter can be reopened outside the training process.

The generated answer was unrelated code-like continuation rather than a useful answer to the instruction. This is a quality failure, not a load/runtime failure. The model ran on CPU in this first fresh-process test.

### Tesla T4 GPU inference

A separate inference test explicitly moved the base model and adapter to `cuda:0` on a Tesla T4. Generation completed without an exception. The model parameter device was `cuda:0`, CUDA memory allocated was 168.56 MB, and the test confirmed GPU execution. The generated text remained poor and did not demonstrate instruction-following quality.

Transformers emitted a non-fatal deprecation warning that `torch_dtype` should be replaced by `dtype`. This is a compatibility cleanup item, not a failure of the tested inference.

### Prompt format and supervised tokenization

Source inspection confirmed that the DistilGPT2 fallback training path and inference path both use the `### Instruction:` / `### Response:` format. The supervised tokenizer masks prompt tokens with label `-100`, retains completion tokens for loss, appends EOS, and aligns input and label lengths.

A deterministic two-example test passed:
- Example 1: 21 input tokens, 14 masked prompt tokens, 7 supervised completion tokens.
- Example 2: 24 input tokens, 16 masked prompt tokens, 8 supervised completion tokens.
- Both decoded supervised completions contained the expected answer followed by the EOS token.
- Both examples passed input/label alignment and non-empty completion assertions.

This verifies the tested non-chat-template DistilGPT2 preprocessing path. The optional tokenizer chat-template path was not independently qualified here.

## Updated qualification ledger

| Area | Status |
|---|---|
| Python compile and regression suite | Passed historically; 67 tests |
| Shikhi syntax and plan checks | Passed historically |
| Two-GPU DataParallel | Passed in separate Result 50 run |
| Single-node, two-GPU DDP | Passed with direct Trainer wrapper evidence |
| Single-GPU checkpoint interruption/resume | Passed; fresh process resumed checkpoint-1 and completed at step 40 |
| Two-GPU DDP checkpoint interruption/resume | Passed; both ranks resumed checkpoint-1 and completed at step 20 |
| Fresh-process adapter reload and text generation | **Passed technically**; generated response quality was poor |
| Tesla T4 GPU inference | **Passed technically** on `cuda:0`; generated response quality was poor |
| DistilGPT2 fallback SFT prompt formatting and completion masking | **Passed** in source inspection and two-example test |
| Representative held-out quality/generalisation | **Not established**; recovery fixture is synthetic and has no validation split |
| Dependency vulnerability scan and security review | Pending; prior `pip-audit` attempt was unavailable |
| Reproducibility, failure recovery and operational monitoring | Partially qualified; broader operational gates pending |
| Production readiness | **NOT CERTIFIED** |

## Environment compatibility note

During the fresh-session DDP rerun, PEFT 0.21.2 failed during LoRA injection because the Kaggle image had an incompatible, unused TorchAO 0.10.0 installation. Uninstalling TorchAO (without upgrading or replacing PyTorch, PEFT, Transformers or Accelerate) resolved the compatibility blocker. The rerun then produced the checkpoint and recovery evidence recorded above. This is an environment-specific workaround, not a Shikhi source-code change or a universal dependency prescription.

## Next qualification phase

Do not use `recovery.csv` to assess model quality. It is a synthetic infrastructure fixture. The next phase must use a representative, appropriately licensed real dataset; inspect and clean it; create deterministic train/validation/test splits with leakage controls; record dataset fingerprints; measure the base model before fine-tuning; and compare the fine-tuned adapter against the same held-out test set. Define evaluation metrics and acceptance criteria before training.

Keep production readiness **NOT CERTIFIED** until representative quality, security/dependency review, reproducibility, failure handling and operational monitoring are adequately evidenced.
