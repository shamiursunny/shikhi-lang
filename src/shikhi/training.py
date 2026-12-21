"""Fine-tuning: tokenisation, LoRA target discovery, TPU guards and the Trainer pipeline.

All machine-learning imports are lazy so the core interpreter stays standard-library only.
The ``real_train`` body is carried over unchanged from the maintainer-validated 0.3.0 code
except for error classes and imports; see docs/VALIDATION.md for what has and has not been
re-validated on hardware.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._version import __version__ as VERSION
from .data import dataset_report
from .errors import (ShikhiConfigError, ShikhiDataError, ShikhiDependencyError, ShikhiError,
                     ShikhiRuntimeError)


def _training_text(row: dict[str, Any]) -> str:
    """Readable fallback format for instruction/response and plain-text records."""
    if "instruction" in row and "output" in row:
        extra = row.get("input", "")
        prompt = f"### Instruction:\n{row.get('instruction', '')}\n{extra}\n\n### Response:\n"
        return prompt + str(row.get("output", ""))
    if "text" in row:
        return str(row["text"])
    raise ShikhiDataError("records need instruction/output or text columns")


def _as_id_list(value: Any) -> list[int]:
    """Coerce tokenizer output (list, tensor, BatchEncoding/dict) into a flat id list."""
    if isinstance(value, Mapping) or hasattr(value, "keys") and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    value = list(value)
    if value and isinstance(value[0], (list, tuple)):
        value = list(value[0])
    return [int(item) for item in value]


def has_chat_template(tokenizer: Any) -> bool:
    return bool(getattr(tokenizer, "chat_template", None)) and callable(getattr(tokenizer, "apply_chat_template", None))


def render_chat_ids(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    """Token ids for a chat transcript.

    The template is rendered to *text* first and then tokenised, which behaves identically
    on every Transformers version (v5 changed the default return type of
    ``apply_chat_template(tokenize=True)`` to a mapping). Tokenizers that return ids directly
    are also accepted.
    """
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    if isinstance(rendered, str):
        return _as_id_list(tokenizer(rendered, add_special_tokens=False))
    return _as_id_list(rendered)


def build_user_text(row: dict[str, Any]) -> str:
    user_text = str(row["instruction"])
    if str(row.get("input", "")).strip():
        user_text += "\n\n" + str(row["input"])
    return user_text


def _tokenize_supervised_rows(tokenizer: Any, rows: list[dict[str, Any]], max_length: int = 1024) -> list[dict[str, list[int]]]:
    """Tokenise rows and mask user/prompt tokens so loss is applied to completions."""
    encoded = []
    for index, row in enumerate(rows, 1):
        if "instruction" in row and "output" in row:
            user_text = build_user_text(row)
            if has_chat_template(tokenizer):
                messages = []
                if str(row.get("system", "")).strip():
                    messages.append({"role": "system", "content": str(row["system"])})
                messages.extend([{"role": "user", "content": user_text},
                                 {"role": "assistant", "content": str(row["output"])}])
                full_ids = render_chat_ids(tokenizer, messages, add_generation_prompt=False)
                prompt_ids = render_chat_ids(tokenizer, messages[:-1], add_generation_prompt=True)
            else:
                prompt_text = f"### Instruction:\n{user_text}\n\n### Response:\n"
                full_text = prompt_text + str(row["output"])
                if getattr(tokenizer, "eos_token", None):
                    full_text += tokenizer.eos_token
                prompt_ids = _as_id_list(tokenizer(prompt_text, add_special_tokens=True))
                full_ids = _as_id_list(tokenizer(full_text, add_special_tokens=True))
            prefix = 0
            for left, right in zip(prompt_ids, full_ids):
                if left != right:
                    break
                prefix += 1
            input_ids = list(full_ids[:max_length])
            labels = ([-100] * min(prefix, len(input_ids))) + input_ids[min(prefix, len(input_ids)):]
        elif "text" in row:
            input_ids = _as_id_list(tokenizer(str(row["text"]), add_special_tokens=True))[:max_length]
            labels = list(input_ids)
        else:
            raise ShikhiDataError(f"row {index} needs instruction/output or text columns")
        if not input_ids or not any(label != -100 for label in labels):
            raise ShikhiDataError(f"row {index} has no target tokens after tokenisation/truncation; "
                                  "increase max_length or review the record")
        encoded.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels})
    return encoded


def _completion_data_collator(tokenizer, torch):
    """Pad model inputs and preserve -100 prompt-label masking."""
    def collate(features):
        model_features = [{"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]}
                          for item in features]
        batch = tokenizer.pad(model_features, padding=True, return_tensors="pt")
        labels = torch.full_like(batch["input_ids"], -100)
        for index, item in enumerate(features):
            values = torch.tensor(item["labels"], dtype=torch.long)
            length = len(item["labels"])
            if getattr(tokenizer, "padding_side", "right") == "left":
                labels[index, -length:] = values
            else:
                labels[index, :length] = values
        batch["labels"] = labels
        return batch
    return collate




def _find_lora_target_modules(model):
    """Select a supported common attention projection pattern from the loaded model."""
    module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name}
    split_qkv = [name for name in ("q_proj", "k_proj", "v_proj", "o_proj") if name in module_names]
    if all(name in module_names for name in ("q_proj", "k_proj", "v_proj")):
        return split_qkv
    for fused in ("c_attn", "query_key_value", "Wqkv"):
        if fused in module_names:
            return [fused]
    raise ShikhiConfigError("unsupported model attention layout: could not identify common LoRA target modules; this model needs an architecture-specific adapter configuration")


def _require_tpu_transformers_version(transformers_module):
    """The documented explicit TPU device mapping is provided by Transformers 5.x."""
    version = getattr(transformers_module, "__version__", None)
    try:
        major = int(str(version).split(".", 1)[0])
    except (TypeError, ValueError):
        major = 0
    if major < 5:
        raise ShikhiDependencyError(
            "The Shikhi TPU route requires Transformers 5.x or newer for explicit TPU device mapping; "
            f"detected version {version!r}. Upgrade Transformers in the TPU environment."
        )


def _require_tpu(torch):
    """Fail closed unless TorchTPU is registered and a TPU tensor op works."""
    try:
        probe = torch.ones((2, 2), device="tpu")
        result = probe @ probe
        # Force execution/materialisation so runtime errors are not deferred.
        result_cpu = result.cpu()
        if tuple(result_cpu.shape) != (2, 2):
            raise RuntimeError("unexpected TPU probe result shape")
    except Exception as exc:
        raise ShikhiDependencyError(
            "TPU was requested but TorchTPU is unavailable or failed its device probe. "
            "Install torch_tpu on a provisioned Google Cloud TPU VM and verify the TPU runtime. "
            f"Details: {exc}"
        ) from exc


def _experiment_manifest(model_id, cfg, train_rows, validation_rows=None):
    """Fingerprint the model, datasets and material training settings for safe resume."""
    stable_cfg = {key: value for key, value in cfg.items() if key != "resume"}
    def fingerprint(rows):
        payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "model_id": model_id,
        "config": stable_cfg,
        "train_dataset_sha256": fingerprint(train_rows),
        "validation_dataset_sha256": fingerprint(validation_rows) if validation_rows else None,
    }


def real_train(st):
    """Run optional Hugging Face LoRA fine-tuning; all ML imports are lazy."""
    try:
        import torch
        from datasets import Dataset
        import transformers as transformers_module
        from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                                  Trainer, TrainingArguments)
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise ShikhiDependencyError(f"training dependencies are missing: {exc}; install torch, transformers, peft and datasets") from exc
    from .config import teach_config
    cfg = teach_config(st.teach_cfg)
    rows = st.datasets[cfg["data"]]
    if not rows:
        raise ShikhiError("training data is empty")
    adapter_dir = Path(".shikhi") / "trained_adapter"
    checkpoint_dir = Path(".shikhi") / "checkpoints"
    if adapter_dir.exists():
        raise ShikhiConfigError(f"training output {adapter_dir} already exists; move it or choose a fresh workspace")
    quant = None
    requested_device = cfg.get("device", "auto")
    if requested_device == "tpu":
        _require_tpu(torch)
        _require_tpu_transformers_version(transformers_module)
        if cfg["bits"] not in (16, 32):
            raise ShikhiError("TPU training currently supports only 16-bit BF16 and 32-bit FP32 in Shikhi")
    if requested_device == "gpu" and not torch.cuda.is_available():
        raise ShikhiError("GPU was requested but CUDA is not available")
    if requested_device == "cpu" and cfg["bits"] in (4, 8, 16):
        raise ShikhiError("CPU training currently supports 32-bit FP32 only")
    if cfg["bits"] in (4, 8):
        if not torch.cuda.is_available():
            raise ShikhiError(f"{cfg['bits']}-bit bitsandbytes training requires a supported CUDA environment")
    if cfg["bits"] == 16 and requested_device not in ("tpu",) and not torch.cuda.is_available():
        raise ShikhiError("16-bit training requires a supported CUDA or TPU environment; use bits 32 for CPU training")
    if cfg["bits"] == 4:
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype)
    elif cfg["bits"] == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(st.model_id)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is None:
                raise ShikhiError("model tokenizer has neither a pad token nor an EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs = {"quantization_config": quant, "device_map": "tpu" if requested_device == "tpu" else ("cpu" if requested_device == "cpu" else "auto")}
        if cfg["bits"] == 16:
            model_kwargs["torch_dtype"] = torch.bfloat16 if requested_device == "tpu" else torch.float16
        elif cfg["bits"] == 32:
            model_kwargs["torch_dtype"] = torch.float32
        model = AutoModelForCausalLM.from_pretrained(st.model_id, **model_kwargs)
        if cfg["bits"] in (4, 8):
            model = prepare_model_for_kbit_training(model)
        target_modules = _find_lora_target_modules(model)
        lora = LoraConfig(r=cfg["lora"], lora_alpha=cfg["lora"] * 2,
                          lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                          target_modules=target_modules)
        model = get_peft_model(model, lora)
        train_features = _tokenize_supervised_rows(tokenizer, rows, cfg["max_length"])
        train_dataset = Dataset.from_dict({key: [item[key] for item in train_features]
                                           for key in ("input_ids", "attention_mask", "labels")})
        if len(train_dataset) == 0:
            raise ShikhiError("tokenisation produced no training examples")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = checkpoint_dir / "run_manifest.json"
        manifest = _experiment_manifest(st.model_id, cfg, rows,
                                         st.datasets.get(cfg.get("validation")) if cfg.get("validation") else None)
        complete_checkpoints = [item for item in checkpoint_dir.glob("checkpoint-*")
                                if item.is_dir() and (item / "trainer_state.json").is_file()]
        if manifest_path.is_file():
            try:
                previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ShikhiError(f"checkpoint manifest is unreadable: {exc}") from exc
            if previous_manifest != manifest and complete_checkpoints:
                raise ShikhiError("checkpoint workspace belongs to a different model, dataset or training configuration; move .shikhi/checkpoints to a new workspace before starting")
        elif complete_checkpoints:
            raise ShikhiError("cannot safely auto-resume checkpoints without a Shikhi run manifest; move the old checkpoint directory or use a fresh workspace")
        if complete_checkpoints and cfg["resume"] == "none":
            raise ShikhiError("checkpoint files already exist; move .shikhi/checkpoints to a fresh workspace before using resume none")
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        valid_dataset = None
        validation_name = cfg.get("validation")
        if validation_name:
            valid_rows = st.datasets.get(validation_name)
            if not valid_rows:
                raise ShikhiError(f'validation dataset "{validation_name}" is missing or empty')
            valid_features = _tokenize_supervised_rows(tokenizer, valid_rows, cfg["max_length"])
            valid_dataset = Dataset.from_dict({key: [item[key] for item in valid_features]
                                               for key in ("input_ids", "attention_mask", "labels")})
        use_bf16 = bool(requested_device == "tpu" and cfg["bits"] == 16) or bool(torch.cuda.is_available() and cfg["bits"] in (4, 8)
                        and torch.cuda.is_bf16_supported())
        use_fp16 = bool(torch.cuda.is_available() and not use_bf16
                        and cfg["bits"] in (4, 8, 16) and requested_device != "tpu")
        steps_per_epoch = max(1, math.ceil(len(train_dataset) /
                                              (cfg["batch"] * cfg["grad_accum"])))
        effective_save_steps = min(cfg["save_steps"], steps_per_epoch) if valid_dataset is not None else cfg["save_steps"]
        training_kwargs = dict(
            output_dir=str(checkpoint_dir), num_train_epochs=cfg["epochs"],
            per_device_train_batch_size=cfg["batch"], learning_rate=cfg["lr"],
            fp16=use_fp16, bf16=use_bf16, logging_steps=10,
            gradient_accumulation_steps=cfg["grad_accum"],
            save_strategy="steps", save_steps=effective_save_steps,
            save_total_limit=cfg["keep_checkpoints"], report_to=[],
            remove_unused_columns=False, seed=cfg["seed"])
        if valid_dataset is not None:
            training_kwargs["eval_strategy"] = "steps"
            training_kwargs["eval_steps"] = effective_save_steps
            training_kwargs["load_best_model_at_end"] = True
            training_kwargs["metric_for_best_model"] = "eval_loss"
            training_kwargs["greater_is_better"] = False
        try:
            training_args = TrainingArguments(**training_kwargs)
        except TypeError:
            if "eval_strategy" not in training_kwargs:
                raise
            training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
            training_args = TrainingArguments(**training_kwargs)
        collator = _completion_data_collator(tokenizer, torch)
        trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset,
                          eval_dataset=valid_dataset, data_collator=collator)
        resume_checkpoint = None
        if cfg["resume"] == "auto":
            candidates = []
            for candidate in checkpoint_dir.glob("checkpoint-*"):
                match = re.fullmatch(r"checkpoint-(\d+)", candidate.name)
                if match and candidate.is_dir() and (candidate / "trainer_state.json").is_file():
                    candidates.append((int(match.group(1)), candidate))
            if candidates:
                resume_checkpoint = str(max(candidates, key=lambda item: item[0])[1])
        elif cfg["resume"] != "none":
            candidate = Path(cfg["resume"]).expanduser().resolve()
            try:
                candidate.relative_to(checkpoint_dir.resolve())
            except ValueError as exc:
                raise ShikhiError("manual resume checkpoints must be inside .shikhi/checkpoints so Shikhi can verify their run manifest") from exc
            if not candidate.is_dir() or not (candidate / "trainer_state.json").is_file():
                raise ShikhiError(f"invalid checkpoint path: {candidate}")
            resume_checkpoint = str(candidate)
        train_output = trainer.train(resume_from_checkpoint=resume_checkpoint)
        training_metrics = getattr(train_output, "metrics", None)
        if training_metrics is None and isinstance(train_output, dict):
            training_metrics = train_output
        training_metrics = training_metrics or {}
        validation_metrics = trainer.evaluate() if valid_dataset is not None else {}
        if "eval_loss" in validation_metrics:
            try:
                validation_metrics["perplexity"] = math.exp(float(validation_metrics["eval_loss"]))
            except (OverflowError, ValueError, TypeError):
                validation_metrics["perplexity"] = None
        adapter_dir.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        metadata = {"shikhi_version": VERSION, "base_model": st.model_id, "config": cfg, "examples": len(rows),
                    "validation_examples": len(st.datasets.get(cfg.get("validation"), [])) if cfg.get("validation") else 0,
                    "dataset_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
                    "dataset_source": st.sources.get(cfg["data"]),
                    "dataset_report": dataset_report(rows),
                    "validation_source": st.sources.get(cfg.get("validation")) if cfg.get("validation") else None,
                    "python": sys.version, "torch": getattr(torch, "__version__", "unknown"),
                    "transformers": getattr(transformers_module, "__version__", "unknown"),
                    "target_modules": target_modules, "effective_save_steps": effective_save_steps, "training_metrics": training_metrics,
                    "validation_metrics": validation_metrics,
                    "evaluation_note": "Exact match and token F1 are simple text-overlap metrics, not semantic quality scores."}
        (adapter_dir / "shikhi_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        st.adapter_dir = str(adapter_dir)
        st.runtime_model, st.runtime_tokenizer = model, tokenizer
        st.steps.append(("TRAINED", f"LoRA adapter saved to {adapter_dir}"))
    except ShikhiError:
        raise
    except Exception as exc:
        raise ShikhiRuntimeError(f"training failed: {exc}") from exc

