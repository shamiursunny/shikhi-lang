# Shikhi 0.3.1 — Kaggle GPU Training Pipeline Audit

**Report date:** 2026-12-12  
**Project:** Shikhi  
**Repository:** https://github.com/shamiursunny/shikhi-lang  
**Audited baseline:** Shikhi 0.3.0  
**Report status:** Diagnostic report; no source-code or checkpoint modifications  
**Target branch:** `docs/shikhi-0.3.1-training-pipeline-audit-2026-12-12`

---

## 1. Executive summary

A physical Kaggle GPU training run completed for Shikhi 0.3.0 using DistilGPT-2 and LoRA. The run completed one optimizer step, saved an adapter and a Trainer checkpoint, and produced nonzero AdamW moment estimates for six of twelve optimizer parameter entries.

The recovered adapter files and configuration copies were verified byte-for-byte identical across the published output, the Shikhi training output, and the Trainer checkpoint.

Two Tesla T4 GPUs were visible to PyTorch and Hugging Face Trainer reported `n_gpu=2`. However, the saved Trainer configuration was `ParallelMode.NOT_DISTRIBUTED`, with `world_size=1`, `local_rank=-1`, and no initialized distributed process group. The available evidence does **not** establish that GPU 1 participated in the historical training step. The later memory inspection showed GPU 0 allocated 174.94 MB and GPU 1 allocated 0 MB, but those were measurements of the notebook's current state, not a historical utilization trace.

The training run is a successful **GPU training smoke test**, not evidence of meaningful model improvement, generalization, scalable multi-GPU training, or TPU compatibility.

The source audit identified training-time automatic model placement (`device_map="auto"`) and the separate TPU placement path (`device_map="tpu"`) as areas requiring backend-specific validation. These are not yet proven to be the cause of the observed quality limitations. No source-code changes are included in this report.

## 2. Kaggle environment

Reported runtime details:

| Component | Observed value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |
| CUDA available | True |
| GPU count | 2 |
| GPU 0 | NVIDIA Tesla T4 |
| GPU 1 | NVIDIA Tesla T4 |
| Transformers | 5.20.2 |
| PEFT | 0.21.2 |
| Accelerate | 1.15.0 |
| Datasets | 4.8.5 |
| TorchAO | 0.18.0 |

The initial training attempt encountered an incompatible TorchAO version (0.10.0; the installed Transformers integration required a version newer than 0.16.0). TorchAO was upgraded using:

```bash
%pip install --no-deps --upgrade "torchao>=0.16.0"
```

The subsequent training attempt completed. The TPU runtime was not acquired because the Kaggle TPU queue was lengthy; the notebook was switched back to GPU. The absence of `torch-xla` in the GPU runtime is expected and is not evidence of TPU incompatibility.

## 3. Training workload and configuration

The notebook's Shikhi program used:

```text
mission "Shikhi 0.3.0 physical Kaggle GPU validation"

knowledge "examples/sample_qa.csv" named mydata
divide mydata 75/25 into trainset, testset

brain "distilgpt2"

teach brain with trainset epochs 1 lora 8 bits 16 device gpu

quiz brain on testset

publish brain to "kaggle_shikhi_gpu_output"
```

Dataset and split:

- Source: repository file `examples/sample_qa.csv`.
- Rows loaded: 4.
- Split seed: 42.
- Training rows: 3.
- Test rows: 1.
- Base model: `distilgpt2`.
- LoRA rank: 8.
- LoRA alpha: 16.
- LoRA dropout: 0.05.
- Target module observed in the earlier configuration: `c_attn`.
- `fan_in_fan_out`: true for the GPT-2 Conv1D target module.
- EOS/PAD token: `<|endoftext|>`, token ID 50256.

This dataset is far too small to support a meaningful quality or generalization claim.

## 4. Training execution result

The notebook recorded the following Trainer metrics:

| Metric | Result |
|---|---:|
| Train runtime | 2.327 seconds |
| Train samples per second | 1.289 |
| Train steps per second | 0.43 |
| Train loss | 5.744 |
| Epoch | 1.0 |
| Completed steps | 1 |
| Total configured steps | 1 |

Shikhi's quiz reported:

| Metric | Result |
|---|---:|
| Exact match | 0.000 |
| Token F1 | 0.035 |

These overlap metrics are not semantic-quality measures. The very small evaluation set (one row) makes them highly unstable.

The notebook also emitted warnings about deprecated `torch_dtype`, automatic PEFT `fan_in_fan_out` correction for Conv1D, and Transformers defaulting an unrecognized `loss_type=None` to `ForCausalLMLoss`. These warnings should be reviewed during dependency and compatibility testing, but the recorded run did proceed to completion.

## 5. Adapter and checkpoint recovery

The broad recovery scan located these artifacts under `/kaggle/working/shikhi-lang`:

- `kaggle_shikhi_gpu_output/adapter_model.safetensors`
- `kaggle_shikhi_gpu_output/adapter_config.json`
- `.shikhi/trained_adapter/adapter_model.safetensors`
- `.shikhi/trained_adapter/adapter_config.json`
- `.shikhi/checkpoints/checkpoint-1/adapter_model.safetensors`
- `.shikhi/checkpoints/checkpoint-1/adapter_config.json`
- `.shikhi/checkpoints/checkpoint-1/optimizer.pt`
- `.shikhi/checkpoints/checkpoint-1/scheduler.pt`
- `.shikhi/checkpoints/checkpoint-1/rng_state.pth`
- `.shikhi/checkpoints/checkpoint-1/scaler.pt`
- `.shikhi/checkpoints/checkpoint-1/training_args.bin`
- `.shikhi/checkpoints/checkpoint-1/trainer_state.json`

The checkpoint audit found all eight expected Trainer checkpoint files.

### SHA-256 integrity

All three adapter model copies (published output, trained adapter, checkpoint) had the same SHA-256:

```text
6e68c1d2855c98b8ef25dd4f2fb69c33965ce465dc3c656ef4061f05ffd78018
```

All three adapter configuration copies had the same SHA-256:

```text
dd737883e4f0fd1ada395ba02b789984457e2fdd4e1ec846aacc0ab7d276bc6d
```

This verifies that the recovered copies are byte-for-byte identical. It does not by itself establish model quality.

The cached base model was also found at:

`/root/.cache/huggingface/hub/models--distilgpt2/snapshots/2290a62682d06624634c1f46a6ad5be0f47f38aa/model.safetensors`

Its reported size was 352,824,413 bytes.

The original mounted Kaggle input dataset was not found in the recovery scan. The training source identified in the notebook was the repository's `examples/sample_qa.csv`.

## 6. Optimizer and scheduler evidence

The saved optimizer state contained:

- 12 optimizer state entries.
- Two parameter groups.
- Every reported optimizer parameter step counter was 1.
- Six entries had nonzero `exp_avg` and `exp_avg_sq` norms.
- Six entries had zero moment norms.

Nonzero `exp_avg` norms for the six entries ranged approximately from 0.01529 to 0.02542. Their corresponding `exp_avg_sq` norms were also nonzero.

This is evidence that the optimizer recorded nonzero gradient-derived state for six parameter entries during the completed step. The six-zero/six-nonzero pattern is consistent with common LoRA A/B initialization behaviour, where one factor is initialized to zero, but the optimizer IDs have not yet been mapped to named LoRA tensors. That explanation remains a hypothesis until the mapping is performed.

The saved scheduler state reported:

- Base learning rates: `[0.0002, 0.0002]`.
- `last_epoch=1`.
- `_step_count=2`.
- Last learning rates: `[0.0, 0.0]`.
- Scheduler: linear.
- Warmup steps: 0.

The saved learning rate of zero is consistent with a one-step linear schedule reaching its end after the only training step. It is not proof that the optimizer used a zero learning rate for the parameter update.

Training arguments included:

| Setting | Value |
|---|---:|
| Learning rate | 0.0002 |
| Per-device batch size | 2 |
| Gradient accumulation | 1 |
| FP16 | True |
| BF16 | False |
| Weight decay | 0.0 |
| Optimizer | AdamW Torch Fused |
| Epochs | 1 |
| Max steps | -1 |

The Trainer state recorded `global_step=1`, `max_steps=1`, `epoch=1.0`, and `train_batch_size=4`. Its `log_history` was empty. The effective batch size of four is consistent with two per-device samples and two GPUs, but it is not sufficient proof that both GPUs executed the step.

The AMP scaler state was:

```python
{
    "scale": 65536.0,
    "growth_factor": 2.0,
    "backoff_factor": 0.5,
    "growth_interval": 2000,
    "_growth_tracker": 1
}
```

This shows the scaler state saved after the run. It does not independently prove absence of all numerical instability.

## 7. GPU execution-mode audit

The saved `TrainingArguments` object reported:

| Field | Value |
|---|---|
| `n_gpu` | 2 |
| `world_size` | 1 |
| `local_rank` | -1 |
| `device` | `cuda:0` |
| `parallel_mode` | `ParallelMode.NOT_DISTRIBUTED` |
| `ddp_backend` | None |
| `per_device_train_batch_size` | 2 |
| `gradient_accumulation_steps` | 1 |

The runtime also reported:

- CUDA available: true.
- GPU count: 2.
- GPU 0: Tesla T4.
- GPU 1: Tesla T4.
- `torch.distributed.is_initialized()`: false.
- `CUDA_VISIBLE_DEVICES`: unset.
- `WORLD_SIZE`: unset.
- `LOCAL_RANK`: unset.

Interpretation:

1. Both GPUs were visible to PyTorch.
2. Trainer recognized two available GPUs.
3. No distributed process group or DDP worker was active.
4. The configuration is consistent with a single-process execution path; it does not establish whether Trainer actually wrapped the model in `torch.nn.DataParallel`.
5. The later memory inspection showed GPU 0 at 174.94 MB allocated / 238.0 MB reserved and GPU 1 at 0 MB allocated / 0 MB reserved. This was measured after the training run and cannot be treated as a historical utilization trace.

**Conclusion:** two-GPU detection is verified; two-GPU participation in the historical training step is unconfirmed. A future controlled test must inspect the live model wrapper and capture per-device utilization during training.

## 8. Inference-quality diagnostics

Earlier inference checks found:

- An initial generation diagnostic produced newline token ID 198 repeatedly for 40 tokens.
- A later base-versus-adapter greedy comparison produced identical continuations across five prompts.
- For the prompt `Question: What is artificial intelligence?\nAnswer:`:
  - Maximum absolute logit difference: 0.0268173.
  - Mean absolute logit difference: 0.00851763.
  - Relative logit difference: 0.00014896 (approximately 0.0149%).
  - Maximum next-token probability difference: 0.0009884.
  - Both models selected token ID 35941 (` Artificial`).

The nonzero logit differences indicate the adapter is not numerically identical to the base model. However, the identical greedy continuations and weak quiz scores do not demonstrate meaningful task improvement. Prompt formatting and the tiny dataset remain confounding factors. The earlier newline-only result and later repetitive output have not been conclusively explained.

## 9. Source-code audit

The current `main` branch source was checked against the inspected Kaggle source excerpts. The relevant training implementation is in `shikhi.py`, function `real_train()`.

Relevant code paths:

- `_load_runtime()` uses `device_map="tpu"` for TPU inference and `device_map="auto"` otherwise.
- `do_merge()` reloads the base model using `device_map="auto"`.
- `real_train()` creates `quant = None`, configures optional BitsAndBytes quantization, and currently builds model kwargs with:
  `device_map="tpu"` for TPU, `"cpu"` for CPU, and `"auto"` for other training modes.
- The model is then prepared for k-bit training when applicable, wrapped with PEFT LoRA, and passed to Hugging Face `Trainer`.
- `TrainingArguments` sets batch size, learning rate, precision, gradient accumulation, checkpoint strategy, seed and optional evaluation.
- `trainer.train(resume_from_checkpoint=...)` runs the training loop.
- The adapter, tokenizer and metadata are saved after training.

### Items requiring engineering validation

**A. Training-time `device_map="auto"`**

Automatic dispatch is not a substitute for selecting a training execution strategy. Validate conventional single-GPU training, single-process multi-GPU behaviour, and DDP separately. For ordinary Trainer-managed CUDA training, prefer a placement strategy compatible with Trainer/Accelerate rather than inference-oriented model dispatch. Preserve any special handling required by supported quantized backends.

**B. Multi-GPU strategy**

The implementation must distinguish visible GPU count from actual parallel execution. Validate the live model wrapper, process topology, device placement and per-GPU activity. Do not infer success from `n_gpu=2` or effective batch size alone.

**C. TPU path**

The current `device_map="tpu"` branch needs verification against the supported PyTorch/XLA and Transformers versions. Do not claim TPU support until a physical TPU training and inference test passes. Keep XLA imports lazy so CPU/GPU installations do not require TPU dependencies.

**D. Precision selection**

Review the interaction among requested device, bit mode, CUDA availability, BF16 capability and Trainer precision flags. Reject unsupported combinations with clear errors. Do not change the current precision policy without regression tests.

**E. Separate training and inference loading**

Training and inference have different placement requirements. Refactor only if tests demonstrate the need, and preserve adapter loading and generation behaviour.

### Notebook NameError clarification

A notebook cell attempted to execute a fragment containing:

```python
model_kwargs = {
    "quantization_config": quant,
    ...
}
```

It raised `NameError: name 'quant' is not defined`. In `shikhi.py`, `quant` is a local variable initialized inside `real_train(st)`; it is not defined in the notebook's global namespace. This was an isolated-fragment execution error, not evidence of a project runtime defect. Do not execute isolated source fragments as a substitute for invoking the Shikhi training function.

## 10. Recovery and safety recommendations

- Preserve the existing adapter and checkpoint as the Shikhi 0.3.0 baseline.
- Do not overwrite or resume from the recovered checkpoint until its manifest/configuration compatibility is verified and a separate recovery copy exists.
- Use a fresh workspace for controlled training experiments.
- Pin compatible dependency versions in reproducible test environments; avoid open-ended dependency upgrades in the validation notebook.
- Record the exact dataset hash, model revision, dependency versions, seed, training configuration and hardware topology for every experiment.
- Keep TPU dependencies and tests isolated from the GPU runtime.

## 11. Recommended Shikhi 0.3.1 work plan

1. Preserve the 0.3.0 adapter and checkpoint.
2. Map optimizer parameter IDs to named LoRA tensors to confirm the observed zero/nonzero moment pattern.
3. Audit the live training model wrapper and placement behaviour.
4. Implement a controlled multi-step single-GPU CUDA baseline.
5. Implement and physically verify multi-GPU execution using a supported strategy; distinguish DataParallel from DDP.
6. Compare base and adapter on a sufficiently sized held-out dataset using appropriate task metrics and qualitative review.
7. Test checkpoint resume and adapter reload in a fresh workspace.
8. Validate TPU independently in an actual TPU runtime with a documented XLA stack.
9. Add automated CPU/GPU/TPU capability and regression tests.
10. Publish a separate 0.3.1 implementation report after the code and hardware tests are complete.

## 12. Final status

| Capability or claim | Status |
|---|---|
| Physical Kaggle GPU training completed | Verified |
| One optimizer step completed | Verified |
| Optimizer state recorded for 12 entries | Verified |
| Nonzero moment state for six entries | Verified |
| Adapter and checkpoint copies match | Verified by SHA-256 |
| Two Tesla T4 GPUs detected | Verified |
| DDP active during the run | Not active |
| GPU 1 participated in the historical step | Unconfirmed |
| Multi-GPU training works correctly | Not yet established |
| Meaningful learning/generalization | Not established |
| TPU training compatibility | Not tested |
| Source code modified by this audit | No |

**Overall assessment:** Shikhi 0.3.0 passed a physical Kaggle CUDA training smoke test and produced recoverable, integrity-verified LoRA artifacts. The run does not yet validate meaningful model learning or multi-GPU execution. The next engineering milestone is a controlled, reproducible training-pipeline audit and backend-specific validation for Shikhi 0.3.1.


---

# Addendum — Results 34–44 (2026-12-12)

This addendum records the additional Kaggle runtime, source inspection, artifact recovery, integrity, optimizer, scheduler, AMP, and GPU execution evidence supplied after the initial report. It supplements rather than replaces the original audit. No application source code, adapter weights, or checkpoint files were modified.

## A1. Runtime dependency confirmation — Result 34

A subsequent runtime check reported:

| Component | Observed value |
|---|---|
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| PEFT | 0.21.2 |
| Datasets | 4.8.5 |
| Accelerate | 1.15.0 |
| CUDA available | True |
| GPU | Tesla T4 |
| CUDA runtime | 13.0 |

This reconfirms that the five principal ML packages were importable in the active CUDA runtime and that PyTorch detected a Tesla T4. The output from this particular check did not report GPU count; the separate execution-mode audit below reported two GPUs.

## A2. Additional source-code inspection — Results 35–36

The supplied excerpts establish the following implementation details.

### Runtime state and adapter loading

The application state keeps separate fields for `model_id`, `teach_cfg`, `adapter_dir`, `runtime_model`, `runtime_tokenizer`, `merged_dir`, and `exported_file`.

`_load_runtime(st)`:

- Returns the cached runtime model/tokenizer when both are already populated.
- Requires both a base model identifier and adapter directory.
- Loads the tokenizer from the adapter directory and assigns EOS as PAD if PAD is absent.
- Reads the requested device from `st.teach_cfg`.
- Uses `device_map="tpu"` after TPU capability/version checks for TPU inference.
- Uses `device_map="auto"` for non-TPU inference.
- Loads the PEFT adapter with `PeftModel.from_pretrained` and switches the model to evaluation mode.
- Caches the model and tokenizer in state.

The generation path formats prompts as an instruction/response template, uses deterministic generation (`do_sample=False`), and moves non-TPU inputs to the first model parameter's device. TPU inputs are left on CPU according to the code comment. Empty decoded answers raise a Shikhi error.

### Training output and checkpoint controls

The visible training implementation uses:

- Adapter output: `.shikhi/trained_adapter`
- Checkpoint output: `.shikhi/checkpoints`
- Manifest: `.shikhi/checkpoints/run_manifest.json`

Training refuses to start if the trained-adapter output directory already exists. It discovers complete checkpoints by looking for `checkpoint-*/trainer_state.json`. When a manifest already exists and complete checkpoints are present, a manifest mismatch raises an error rather than silently reusing a checkpoint workspace for a different model, dataset, or training configuration.

The visible code saves the PEFT model and tokenizer to the adapter directory and constructs metadata including the Shikhi version, base model, training configuration, example counts, dataset SHA-256, dataset source, and dataset report.

### Publication and merge

The publication implementation rejects absolute destinations, paths containing `..`, destinations resolving outside the current project, and existing destinations. It copies the adapter directory using `shutil.copytree`.

The visible merge implementation checks for a callable `merge_and_unload`, merges the PEFT model, saves the merged model and tokenizer, copies `shikhi_model.json` when present, and removes the target directory if the merge operation fails.

### Source-inspection limits

The excerpts supplied were partial and duplicated in places. They do not independently establish the complete checkpoint-resume selection logic, successful resume behaviour, the full Trainer invocation, actual DataParallel wrapping, or TPU runtime correctness. Those remain separate validation items.

## A3. Artifact inventory and recovery — Results 37–39

The recovered workspace contains three relevant artifact locations:

1. Published adapter: `kaggle_shikhi_gpu_output/`
2. Training adapter: `.shikhi/trained_adapter/`
3. Trainer checkpoint: `.shikhi/checkpoints/checkpoint-1/`

The trained-adapter directory contains the expected six files:

- `README.md`
- `tokenizer_config.json`
- `tokenizer.json`
- `adapter_model.safetensors`
- `adapter_config.json`
- `shikhi_model.json`

The checkpoint directory contains the expected eight Trainer files:

- `adapter_model.safetensors`
- `adapter_config.json`
- `optimizer.pt`
- `scheduler.pt`
- `rng_state.pth`
- `scaler.pt`
- `training_args.bin`
- `trainer_state.json`

The checkpoint root also contains `run_manifest.json`. The broader inventory additionally found a checkpoint README.

The recovery scan reported 12 matching project files under `/kaggle/working`, no matching files under `/kaggle/input`, and the cached DistilGPT2 model weights at:

`/root/.cache/huggingface/hub/models--distilgpt2/snapshots/2290a62682d06624634c1f46a6ad5be0f47f38aa/model.safetensors`

Reported base-model file size: 352,824,413 bytes.

`/kaggle/temp` and `/root/.cache/torch` were unavailable in the scan. No matching files were found under `/tmp`. The lack of a mounted input copy is consistent with the recorded training source being the repository's four-row `examples/sample_qa.csv`.

## A4. Cryptographic integrity — Result 40

The SHA-256 hashes of the three adapter-weight files were identical:

```text
6e68c1d2855c98b8ef25dd4f2fb69c33965ce465dc3c656ef4061f05ffd78018
```

The SHA-256 hashes of the three adapter-configuration files were also identical:

```text
dd737883e4f0fd1ada395ba02b789984457e2fdd4e1ec846aacc0ab7d276bc6d
```

Copies compared: published output, trained adapter, and checkpoint.

This establishes byte-for-byte identity among the three recovered copies for both files. It establishes copy integrity, not model quality or correctness of the training procedure.

## A5. Trainer state, optimizer, scheduler, and AMP — Results 40–43

### Trainer state

The recovered `trainer_state.json` reported:

| Field | Value |
|---|---:|
| Epoch | 1.0 |
| Global step | 1 |
| Maximum steps | 1 |
| Number of train epochs | 1 |
| Trainer batch size | 4 |
| Total FLOPs | 27,654,193,152 |
| Best metric | null |
| Best checkpoint | null |
| Log history | Empty |
| Should save | true |
| Should stop training | true |
| Should evaluate | false |
| Should log | false |

This independently reinforces that the saved run completed one training step. The empty log history means no Trainer log entries were retained in this state; it does not mean that training did not execute.

### Optimizer state

The checkpoint audit found eight expected files and successfully inspected `optimizer.pt`. It contained top-level keys `state` and `param_groups`, 12 optimizer state entries, and two parameter groups.

All 12 entries reported step 1. Six entries had zero moment norms (IDs 0, 2, 4, 6, 8, 10). Six entries had nonzero moments:

| Parameter ID | exp_avg norm | exp_avg_sq norm |
|---:|---:|---:|
| 1 | 0.0231973082 | 0.00000276705305 |
| 3 | 0.0239049438 | 0.00000182871474 |
| 5 | 0.0254191775 | 0.00000183037525 |
| 7 | 0.0218777787 | 0.00000156538511 |
| 9 | 0.0174291153 | 0.000000936764877 |
| 11 | 0.0152896438 | 0.000000592035860 |

The alternating zero/nonzero pattern is consistent with common LoRA initialization behaviour, but optimizer IDs have not been mapped to named parameters in this evidence set. Treat that explanation as a plausible interpretation, not a proven mapping. Nonzero AdamW moments are evidence of gradient-derived optimizer state, but they do not alone prove a useful parameter update or task learning.

The optimizer parameter groups both showed final learning rate 0.0 and weight decay 0.0.

### Scheduler and training arguments

The scheduler state reported:

| Field | Value |
|---|---|
| Base learning rates | [0.0002, 0.0002] |
| Scheduler | Linear |
| Last epoch | 1 |
| Step count | 2 |
| Last learning rates | [0.0, 0.0] |
| Warmup steps | 0 |
| LR lambdas | Two empty/default lambda entries |

The saved training arguments reported:

| Setting | Value |
|---|---|
| Learning rate | 0.0002 |
| Scheduler type | LINEAR |
| Warmup steps | 0 |
| Epochs | 1 |
| max_steps | -1 |
| Per-device batch size | 2 |
| Gradient accumulation | 1 |
| FP16 | true |
| BF16 | false |
| Optimizer | ADAMW_TORCH_FUSED |
| Weight decay | 0.0 |

The final zero learning rate is consistent with the linear scheduler reaching its end after the only training step. It should not be interpreted as proof that the optimizer's only update used a zero learning rate: Trainer normally performs the optimizer step and then advances the scheduler.

### AMP scaler

The saved scaler state was:

```python
{
    "scale": 65536.0,
    "growth_factor": 2.0,
    "backoff_factor": 0.5,
    "growth_interval": 2000,
    "_growth_tracker": 1
}
```

This is consistent with an FP16 GradScaler state being saved after the run. It does not independently rule out every numerical issue.

## A6. GPU execution mode — Result 44

The saved execution configuration reported:

| Field | Value |
|---|---|
| n_gpu | 2 |
| world_size | 1 |
| local_rank | -1 |
| device | cuda:0 |
| parallel_mode | ParallelMode.NOT_DISTRIBUTED |
| ddp_backend | None |
| Per-device batch size | 2 |
| Gradient accumulation | 1 |

The active runtime independently detected:

- CUDA available: true.
- GPU count: 2.
- GPU 0: Tesla T4.
- GPU 1: Tesla T4.
- Distributed process group initialized: false.

The Trainer-computed batch size was reported as four, consistent with two samples per device across two visible GPUs. However, this arithmetic and `n_gpu=2` do not prove that both devices performed computation.

The evidence establishes two-GPU visibility and Trainer recognition of two GPUs. It establishes that DDP/distributed execution was not active. It does not establish whether the model was wrapped in `torch.nn.DataParallel`, and it does not prove GPU 1 participated in the historical step. A post-run memory snapshot is not a substitute for utilization captured during the training step.

## A7. Consolidated evidence status after Results 34–44

| Claim | Status |
|---|---|
| Active runtime imports the reported ML packages | Verified by version/import checks |
| CUDA is available | Verified |
| Tesla T4 is detected | Verified |
| Two Tesla T4 devices are visible | Verified in the GPU execution audit |
| Trainer recognizes two GPUs | Verified (`n_gpu=2`) |
| DDP/distributed process group was active | No; reported false |
| Actual DataParallel wrapper was used | Unconfirmed |
| GPU 1 participated in the historical step | Unconfirmed |
| One training step completed | Verified by Trainer state and run output |
| Six optimizer entries contain nonzero moments | Verified |
| All three adapter weight copies are identical | Verified by SHA-256 |
| All three adapter configuration copies are identical | Verified by SHA-256 |
| Checkpoint files are present | Verified by inventory |
| Checkpoint resume succeeds | Not tested |
| Adapter reload succeeds | Previously verified |
| Meaningful task learning/generalization | Not established |
| TPU training/inference works | Not tested in a TPU runtime |

## A8. Updated overall assessment

The additional evidence strengthens the conclusion that Shikhi 0.3.0 completed a real CUDA-backed, one-step LoRA training smoke test and produced a complete, recoverable checkpoint plus three byte-identical adapter copies. The saved optimizer state contains nonzero moments for six parameter entries, and the AMP scaler state is present.

The two Tesla T4 GPUs were visible and recognized by Trainer, but distributed execution was not active and actual participation of GPU 1 remains unproven. The one-step workload and four-row dataset are insufficient to demonstrate meaningful model learning. The prior base-versus-adapter inference checks and held-out evaluation did not demonstrate a measurable task-quality improvement. TPU remains unvalidated.

The appropriate next validation targets remain: map optimizer IDs to LoRA parameter names; inspect the live Trainer model wrapper during a controlled run; capture per-GPU utilization while training; run a multi-step experiment with a sufficiently sized train/validation/test split; test checkpoint resume in a separate workspace; and conduct TPU validation in a real TPU/XLA runtime. Preserve the existing adapter and checkpoint as the 0.3.0 baseline.

**Scope:** This update is documentation-only. No `shikhi.py`, notebook, adapter, checkpoint, or default-branch file was changed.


---

# Addendum — Results 45–49: multi-GPU capability and Shikhi integration boundary (2026-12-12)

This addendum records the follow-up CUDA diagnostics, source-code excerpts, and standalone multi-GPU training test. It supplements Results 1–44 and does not modify or reinterpret the earlier Shikhi training artifacts.

## B1. CUDA memory and process topology — Result 45

The diagnostic reported:

| Metric | GPU 0 | GPU 1 |
|---|---:|---:|
| Device | Tesla T4 | Tesla T4 |
| Allocated CUDA memory | 174.94 MB | 0 MB |
| Reserved CUDA memory | 238.0 MB | 0 MB |

The process reported `WORLD_SIZE=None`, `LOCAL_RANK=None`, and `CUDA_VISIBLE_DEVICES=None`. The Trainer class was the standard Transformers `Trainer`, and `torch.nn.DataParallel` was available.

This was a memory snapshot, not a capture of the historical training step. It showed no GPU 1 allocation at the time of that diagnostic. Availability of the DataParallel class did not establish that Shikhi or Trainer had instantiated it.

## B2. Training and runtime source inspection — Results 46–48

The supplied `shikhi.py` excerpts show:

- `_load_runtime()` loads the base model with `device_map="tpu"` for the TPU route and `device_map="auto"` otherwise, then loads the PEFT adapter.
- `generate_answer()` moves non-TPU input tensors to the device of the first model parameter; TPU inputs remain on CPU according to the implementation comment.
- `do_merge()` reloads the base model using `device_map="auto"`, loads the adapter and invokes `merge_and_unload()`.
- `real_train()` creates model-loading kwargs with TPU, CPU or automatic placement, wraps the model with PEFT LoRA, constructs Hugging Face `TrainingArguments` and `Trainer`, and calls `trainer.train(resume_from_checkpoint=...)`.
- Checkpoint selection supports automatic discovery and a validated manual path. The selected path is passed to the Trainer resume call.
- After training, the implementation saves the adapter, tokenizer and metadata, including dataset hash, configuration, target modules, training metrics and validation metrics when available.

The excerpts do not show an explicit `torch.nn.DataParallel` wrapper. They also do not prove what wrapper Trainer/Accelerate creates at runtime. Automatic model placement is not, by itself, proof of a defect or proof of multi-GPU execution.

## B3. Standalone two-GPU PyTorch DataParallel training — Result 49

A separate Kaggle test used:

- Python 3.13.16
- PyTorch 2.11.0+cu130
- CUDA available
- Two visible Tesla T4 GPUs
- `torch.nn.DataParallel` with `device_ids=[0, 1]`
- A neural network with forward propagation, cross-entropy loss, backward propagation and AdamW optimizer updates
- Batch size 128 and ten training steps

Observed output:

| Metric | Result |
|---|---:|
| WORLD_SIZE | 1 |
| DataParallel device IDs | [0, 1] |
| Completed optimizer steps | 10 |
| Training duration | 0.95 seconds |
| Initial loss | 2.296769 |
| Final loss | 1.667206 |
| Output shape | (128, 10) |
| GPU 0 peak allocated memory | 203.25 MB |
| GPU 0 peak reserved memory | 242 MB |
| GPU 1 peak allocated memory | 63.93 MB |
| GPU 1 peak reserved memory | 100 MB |

Both GPUs recorded nonzero peak CUDA allocation during the DataParallel workload. The ten forward/backward/optimizer steps completed. A cuBLAS warning stated that no current CUDA context existed and PyTorch was attempting to set the primary context; it did not stop this run.

**Conclusion:** This is positive physical evidence that the Kaggle environment's PyTorch installation can execute a single-process DataParallel training workload across both Tesla T4 GPUs. `WORLD_SIZE=1` is expected for this DataParallel mode and does not invalidate the result.

**Scope limitation:** This test used a standalone synthetic neural network. It did not invoke Shikhi's `real_train()`, Hugging Face Trainer, PEFT, or the Shikhi model-placement code. Therefore it does not prove Shikhi's own training integration uses both GPUs.

## B4. Updated capability matrix

| Capability | Evidence status |
|---|---|
| Shikhi syntax/parser and deterministic unit tests | Previously verified |
| Shikhi one-step CUDA LoRA smoke test | Passed |
| Adapter and checkpoint artifacts saved | Verified |
| Adapter copies identical by SHA-256 | Verified |
| Standalone PyTorch DataParallel across two T4 GPUs | Passed |
| GPU 0 and GPU 1 participation in standalone test | Confirmed by nonzero peak allocation |
| Shikhi Trainer multi-GPU execution | Not yet verified |
| Shikhi DDP execution | Not tested |
| Checkpoint resume end to end | Not tested |
| Meaningful task learning/generalization | Not established |
| TPU training/inference | Not verified |

## B5. Updated project assessment

The evidence supports describing Shikhi as an experimental bilingual English/Bangla AI workflow DSL with a working parser and a demonstrated CUDA LoRA training smoke test. The separate two-GPU test proves the Kaggle PyTorch runtime can use both Tesla T4 devices through DataParallel.

The evidence does not yet justify an unqualified production-ready claim. Shikhi-level multi-GPU integration remains unverified, the earlier model-quality evaluation did not demonstrate task improvement, checkpoint restoration has not been validated end to end, and TPU execution remains unverified. Production readiness should be reconsidered only after these gaps are closed with reproducible tests and documented results.

**Scope:** Documentation-only update. No application source code, notebook, model adapter, checkpoint, or training artifact was changed.


---

# Addendum — Result 50 and DDP / production qualification plan (2026-12-12)

## C1. Result 50: actual Shikhi two-GPU Trainer integration

A controlled Kaggle run used Shikhi 0.3.0's actual training path with Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.20.2, two Tesla T4 GPUs, DistilGPT2, 64 synthetic English/Bangla rows, LoRA rank 8, FP16, batch size 2 and three epochs.

The run completed 39 Trainer steps in 3.3504 seconds. Instrumentation recorded:

| Field | Observed value |
|---|---|
| Model class | PeftModelForCausalLM |
| Wrapped model | DataParallel |
| DataParallel device IDs | [0, 1] |
| Trainer n_gpu | 2 |
| world_size | 1 |
| Parallel mode | NOT_DISTRIBUTED |
| Training loss | 5.105908516 |
| Epoch | 3.0 |

| Metric | GPU 0 | GPU 1 |
|---|---:|---:|
| Device | Tesla T4 | Tesla T4 |
| Peak allocated CUDA memory | 637.42 MB | 236.02 MB |
| Sampled utilization peak | 60% | 60% |
| Monitor samples | 15 | 15 |

The adapter directory contained `adapter_config.json`, `adapter_model.safetensors` and `shikhi_model.json`.

**Conclusion:** Shikhi's actual Trainer execution used single-process DataParallel across both Tesla T4 devices for this run. This verifies the tested DataParallel configuration. It does not establish DDP, multi-node execution, checkpoint-resume correctness, or useful generalization.

## C2. Next test harness

Added `tests/kaggle_ddp_production_qualification.py`. It creates isolated synthetic data, launches one `torchrun` worker per visible GPU on a single host, instruments the actual Transformers Trainer wrapper in each rank, records rank/process-group/training evidence, checks adapter artifacts, and writes JSON summaries. The script is intentionally limited to single-node multi-GPU DDP; it contains no multi-node launcher or setup workflow.

Run the single-node Kaggle test from the repository root:

```bash
python tests/kaggle_ddp_production_qualification.py --launch-local
```

The local launcher runs compileall, `pip check`, pytest and Shikhi syntax/plan checks. It also checks whether the optional `pip-audit` tool is available, but does not run a vulnerability scan. The harness uses `--worker` internally for the local `torchrun` launch only. Multi-node training is explicitly out of scope and is not a qualification requirement. It is a diagnostic harness and may expose existing limitations in model placement, Trainer/Accelerate integration, or rank-safe artifact writing. A failure must be diagnosed before changing implementation code.

## C3. Qualification scope boundary

The current campaign validates single-node, multi-GPU execution only. Multi-node training is explicitly not required and is excluded. TPU is also excluded because no TPU runtime is available for this campaign. Neither excluded capability should be represented as validated.

## C4. Production-readiness gates

| Gate | Status |
|---|---|
| Shikhi two-GPU DataParallel | Passed (Result 50) |
| Single-node DDP | Pending |
| Multi-node DDP | Excluded from qualification scope |
| Rank-safe checkpoint/adapter writes | Not established |
| Fresh-workspace checkpoint resume | Pending |
| Fresh-process adapter reload | Earlier smoke test passed; repeat against Result 50 artifact |
| Representative held-out quality/generalization | Not established |
| Reproducible clean runs | Pending |
| Dependency compatibility matrix | Partial |
| Security review and unsafe-path review | Pending |
| Regression and packaging suite | Partial |
| Failure recovery and operational observability | Pending |
| TPU | Deferred; excluded from this campaign |

Passing DDP is one engineering gate, not a production certificate. Production readiness must remain unqualified until independent gates have reproducible evidence.

## C5. Scope

This update records the supplied Result 50 output and adds a qualification harness plus documentation. It does not change `shikhi.py`, the DSL grammar, training implementation, adapter weights, checkpoints or TPU implementation. The new harness has not yet been executed in Kaggle.


---

# Addendum — Qualification scope narrowed to single-node DDP (2026-12-12)

At the user's direction, multi-node training and orchestration have been removed from the active qualification plan. The project does not need multi-node DDP for this campaign.

The remaining accelerator target is **single-node, two-GPU DDP** on the Kaggle host. The qualification script now launches local worker processes only and no longer contains multi-node workspace preparation, shared-storage instructions, host-rank setup or multi-node command templates.

TPU remains excluded because a TPU runtime is unavailable. No TPU capability is claimed.

Production-readiness gates remain independent of multi-node support: single-node DDP verification, checkpoint resume and recovery, adapter reload, representative held-out quality, reproducibility, dependency/security review, regression coverage, failure handling and operational observability.

This is a documentation and test-scope correction. It does not modify Shikhi's training implementation or assert that DDP has passed.
