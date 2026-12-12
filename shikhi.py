"""Shikhi: an experimental bilingual English/Bangla interpreter for .ai programs.

The core interpreter uses the Python standard library. Model training and inference
are optional integrations loaded only when the program requests live execution.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import shutil
import math
import random
import hashlib
from pathlib import Path
from typing import Any

VERSION = "0.3.0"
AUTHOR = "Shamiur Rashid Sunny"


class ShikhiError(Exception):
    """A user-facing program or data error."""


ALIASES = {
    "mission": {"mission", "লক্ষ্য"}, "knowledge": {"knowledge", "তথ্য"},
    "divide": {"divide", "ভাগ"}, "brain": {"brain", "মস্তিষ্ক"},
    "teach": {"teach", "শেখাও"}, "quiz": {"quiz", "পরীক্ষা"},
    "publish": {"publish", "প্রকাশ"}, "talk": {"talk", "কথা"},
    "show": {"show", "দেখাও"}, "help": {"help", "সাহায্য"},
    "agent": {"agent", "সহকারী"}, "lowbit": {"lowbit", "লোবিট"},
    "clean": {"clean", "পরিষ্কার"}, "report": {"report", "প্রতিবেদন"},
    "download": {"download", "ডাউনলোড"}, "load": {"load", "লোড"}, "merge": {"merge", "মার্জ"},
    "export": {"export", "রপ্তানি"}, "quantize": {"quantize", "কোয়ান্টাইজ"},
    "smoke_test": {"smoke_test", "স্মোক_টেস্ট"},
}
WORD_ALIASES = {
    "named": {"named", "নাম"}, "with": {"with", "সাথে"},
    "on": {"on", "উপর"}, "to": {"to"}, "into": {"into", "মধ্যে"},
    "epochs": {"epochs", "বার"}, "lora": {"lora"},
    "bits": {"bits", "বিট"}, "for": {"for"},
    "lr": {"lr"}, "batch": {"batch"},
}


def keyword(word: str):
    w = word.lower().strip(",:")
    return next((k for k, v in ALIASES.items() if w in v), None)


def walias(word: str):
    w = word.lower().strip(",:")
    return next((k for k, v in WORD_ALIASES.items() if w in v), None)


class State:
    def __init__(self):
        self.mission = None
        self.datasets = {}
        self.sources = {}
        self.model_id = None
        self.teach_cfg = None
        self.adapter_dir = None
        self.runtime_model = None
        self.runtime_tokenizer = None
        self.lowbit_config = None
        self.merged_dir = None
        self.exported_file = None
        self.eval_results = None
        self.experiment = {"seed": 42, "cleaning": [], "dataset_reports": {}, "splits": {}}
        self.steps = []
        self.vars = {}
        self.dry_run = False
        self.check_only = False
        self.agent = {
            "base_url": "https://text.pollinations.ai/openai",
            "model": "openai", "api_key_env": None, "ready": False,
        }


PROVIDERS = {
    "pollinations": {"base_url": "https://text.pollinations.ai/openai", "model": "openai",
                     "api_key_env": None, "note": "no API key configured"},
    "groq": {"base_url": "https://api.groq.com/openai/v1/chat/completions",
             "model": "llama-3.3-70b-versatile", "api_key_env": "GROQ_API_KEY",
             "note": "requires GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "model": "gemini-2.0-flash", "api_key_env": "GEMINI_API_KEY",
               "note": "requires GEMINI_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1/chat/completions",
               "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY",
               "note": "requires OPENAI_API_KEY"},
}


def agent_chat(st, system, user):
    import urllib.request
    import urllib.error
    key = os.environ.get(st.agent["api_key_env"]) if st.agent["api_key_env"] else None
    body = json.dumps({"model": st.agent["model"], "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.7}).encode("utf-8")
    req = urllib.request.Request(st.agent["base_url"], data=body,
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty or invalid response content")
        return content
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:300]
        raise ShikhiError(f"agent provider returned HTTP {exc.code}: {detail}") from exc
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ShikhiError(f"agent provider failed: {exc}") from exc


def _validate_dataset_rows(rows, path):
    if not isinstance(rows, list) or not rows:
        raise ShikhiError(f'"{path}" has no data rows')
    if any(not isinstance(row, dict) for row in rows):
        raise ShikhiError(f'"{path}" must contain a list of objects/records')
    cleaned = []
    for number, row in enumerate(rows, 1):
        record = {}
        for key, value in row.items():
            if not isinstance(key, str) or not key.strip():
                raise ShikhiError(f'"{path}" row {number} has an invalid column name')
            if value is None:
                value = ""
            elif not isinstance(value, (str, int, float, bool)):
                raise ShikhiError(f'"{path}" row {number}, column "{key}" has an unsupported value')
            record[key.strip()] = str(value).strip()
        if not record:
            raise ShikhiError(f'"{path}" row {number} is empty')
        cleaned.append(record)
    cols, ok = columns_of(cleaned)
    if not ok:
        raise ShikhiError(f'"{path}" needs instruction and output columns, or exactly one text column')
    return cleaned


def load_knowledge(path):
    p = Path(path)
    if not p.is_file():
        raise ShikhiError(f'file not found: "{path}"')
    ext = p.suffix.lower()
    try:
        if ext in (".csv", ".tsv"):
            with p.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle, delimiter="\t" if ext == ".tsv" else ",")
                if not reader.fieldnames:
                    raise ShikhiError(f'"{path}" is missing a header row')
                rows = list(reader)
        elif ext in (".txt", ".md"):
            with p.open(encoding="utf-8") as handle:
                content = handle.read()
            rows = [{"text": chunk.strip()} for chunk in re.split(r"\n\s*\n", content) if chunk.strip()]
        elif ext == ".json":
            with p.open(encoding="utf-8") as handle:
                data = json.load(handle)
            rows = data if isinstance(data, list) else [data]
        else:
            raise ShikhiError(f'unsupported file type "{ext}" (use .csv .tsv .txt .md .json)')
    except UnicodeError as exc:
        raise ShikhiError(f'"{path}" is not valid UTF-8 text') from exc
    except (csv.Error, json.JSONDecodeError, OSError) as exc:
        raise ShikhiError(f'cannot read "{path}": {exc}') from exc
    return _validate_dataset_rows(rows, path)


def columns_of(rows):
    if not rows or any(not isinstance(row, dict) for row in rows):
        return [], False
    cols = sorted({key for row in rows for key in row})
    return cols, ({"instruction", "output"}.issubset(cols) or cols == ["text"])


def _safe_name(value, what="name"):
    value = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ShikhiError(f'invalid {what} "{value}": use letters, numbers, "_" or "-"')
    return value


def do_mission(st, args):
    if not args["text"].strip():
        raise ShikhiError("mission text cannot be empty")
    st.mission = args["text"]
    st.steps.append(("GOAL", f'mission: {args["text"]}'))


def do_knowledge(st, args):
    name = _safe_name(args["name"], "dataset name")
    rows = load_knowledge(args["path"])
    if name in st.datasets:
        raise ShikhiError(f'dataset "{name}" already exists; choose another name')
    st.datasets[name] = rows
    cols, _ = columns_of(rows)
    st.steps.append(("DATA", f'loaded {len(rows)} rows from "{args["path"]}" as "{name}" (columns: {", ".join(cols)})'))


def do_divide(st, args):
    """Create deterministic shuffled two-way or three-way dataset splits."""
    name = _safe_name(args["name"], "dataset name")
    destinations = [_safe_name(item, "dataset name") for item in (args["destinations"] if "destinations" in args else [args["left"], args["right"]])]
    ratios = args["ratios"] if "ratios" in args else [args["pct"], 100 - args["pct"]]
    seed = args.get("seed", 42)
    if name not in st.datasets:
        raise ShikhiError(f'unknown knowledge "{name}"')
    if len(destinations) not in (2, 3) or len(set(destinations)) != len(destinations):
        raise ShikhiError("divide requires two or three unique destination names")
    if name in destinations or any(item in st.datasets for item in destinations):
        raise ShikhiError("source and destination names must be different and destinations unused")
    if len(ratios) != len(destinations) or any(not isinstance(x, int) or x <= 0 for x in ratios) or sum(ratios) != 100:
        raise ShikhiError("split percentages must be positive integers adding to 100")
    rows = list(st.datasets[name])
    if len(rows) < len(destinations):
        raise ShikhiError(f"at least {len(destinations)} rows are required for this split")
    random.Random(seed).shuffle(rows)
    raw_counts = [len(rows) * ratio / 100 for ratio in ratios]
    counts = [int(value) for value in raw_counts]
    remainder = len(rows) - sum(counts)
    for index in sorted(range(len(counts)), key=lambda i: raw_counts[i] - counts[i], reverse=True)[:remainder]:
        counts[index] += 1
    for index, count in enumerate(counts):
        if count == 0:
            donor = max(range(len(counts)), key=lambda i: counts[i])
            if counts[donor] <= 1:
                raise ShikhiError("not enough rows to populate every split")
            counts[donor] -= 1
            counts[index] += 1
    offset = 0
    source_metadata = dict(st.sources.get(name, {"provider": "local"}))
    for destination, count, ratio in zip(destinations, counts, ratios):
        st.datasets[destination] = rows[offset:offset + count]
        st.sources[destination] = {**source_metadata, "derived_from": name,
                                   "split_name": destination, "split_ratio": ratio,
                                   "seed": seed, "rows": count}
        offset += count
    st.experiment["seed"] = seed
    st.experiment["splits"][name] = dict(zip(destinations, counts))
    if len(destinations) == 2:
        message = f"\"{name}\" shuffled with seed {seed}: {counts[0]} for training / {counts[1]} for testing"
    else:
        message = f"\"{name}\" shuffled with seed {seed}: " + " / ".join(f"{key}={value}" for key, value in zip(destinations, counts))
    st.steps.append(("SPLIT", message))


def do_download(st, args):
    dataset_id = args["dataset"].strip()
    name = _safe_name(args["name"], "dataset name")
    split = args.get("split", "train")
    limit = args.get("limit")
    if not dataset_id or "/" not in dataset_id:
        raise ShikhiError('download needs a Hugging Face dataset id such as "org/dataset"')
    if name in st.datasets:
        raise ShikhiError(f'dataset "{name}" already exists; choose a new name')
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ShikhiError("download limit must be a positive integer")
    if st.dry_run or st.check_only:
        st.steps.append(("DOWNLOAD", f'preview download of "{dataset_id}" split "{split}" as "{name}"' +
                         (f" (limit {limit})" if limit else "")))
        return
    try:
        from datasets import load_dataset, load_dataset_builder
    except ImportError as exc:
        raise ShikhiError("Hugging Face dataset downloads require the optional datasets package") from exc
    try:
        builder = load_dataset_builder(dataset_id)
        dataset = load_dataset(dataset_id, split=split)
        if limit is not None and len(dataset) > limit:
            dataset = dataset.select(range(limit))
        rows = [dict(row) for row in dataset]
        if not rows:
            raise ShikhiError(f'Hugging Face dataset "{dataset_id}" split "{split}" is empty')
        if not all(isinstance(row, dict) for row in rows):
            raise ShikhiError("downloaded dataset contains records that are not dictionaries")
        license_name = getattr(getattr(builder, "info", None), "license", None)
        st.datasets[name] = rows
        st.sources[name] = {"provider": "huggingface", "dataset": dataset_id,
                            "split": split, "rows": len(rows), "license": license_name}
        st.steps.append(("DOWNLOAD", f'downloaded {len(rows)} rows from "{dataset_id}" split "{split}" as "{name}"' +
                         (f"; reported licence: {license_name}" if license_name else "; licence not reported by dataset metadata; review it manually")))
    except ShikhiError:
        raise
    except Exception as exc:
        raise ShikhiError(f'could not download dataset "{dataset_id}" split "{split}": {exc}') from exc


def do_clean(st, args):
    name = _safe_name(args["name"], "dataset name")
    if name not in st.datasets:
        raise ShikhiError(f'unknown knowledge "{name}"')
    rows = st.datasets[name]
    operation = args["operation"]
    before = len(rows)
    if operation == "remove_empty":
        rows = [row for row in rows if any(value is not None and str(value).strip() for value in row.values())]
    elif operation == "remove_duplicates":
        seen, unique = set(), []
        for row in rows:
            marker = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
            if marker not in seen:
                seen.add(marker)
                unique.append(row)
        rows = unique
    elif operation == "max_chars":
        limit = args["limit"]
        if not isinstance(limit, int) or limit < 1:
            raise ShikhiError("max_chars requires a positive integer")
        rows = [row for row in rows if sum(len(str(value)) for value in row.values()) <= limit]
    else:
        raise ShikhiError(f"unsupported cleaning operation: {operation}")
    st.datasets[name] = rows
    if name in st.sources:
        st.sources[name]["rows"] = len(rows)
    removed = before - len(rows)
    st.experiment["cleaning"].append({"dataset": name, "operation": operation, "removed": removed})
    st.steps.append(("CLEAN", f'"{name}": {operation}; removed {removed}, remaining {len(rows)}'))


def dataset_report(rows):
    columns = sorted({key for row in rows for key in row}) if rows else []
    fingerprints = [json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) for row in rows]
    return {
        "rows": len(rows), "columns": columns,
        "empty_cells": sum(1 for row in rows for value in row.values() if value is None or not str(value).strip()),
        "duplicates": len(fingerprints) - len(set(fingerprints)),
        "characters": sum(len(str(value)) for row in rows for value in row.values()),
    }


def do_report(st, args):
    name = _safe_name(args["name"], "dataset name")
    if name not in st.datasets:
        raise ShikhiError(f'unknown knowledge "{name}"')
    report = dataset_report(st.datasets[name])
    st.experiment["dataset_reports"][name] = report
    st.steps.append(("REPORT", f'"{name}": {json.dumps(report, ensure_ascii=False)}'))


def do_brain(st, args):
    model = args["model"].strip()
    if not model or any(ch.isspace() for ch in model):
        raise ShikhiError("model identifier must be a non-empty single identifier")
    st.model_id = model
    st.steps.append(("BRAIN", f"base model selected: {model}"))


def _teach_config(args):
    cfg = {"data": args["data"], "epochs": args.get("epochs", 3),
           "lora": args.get("lora", 16), "bits": args.get("bits", 4), "device": args.get("device", "auto"),
           "lr": args.get("lr", 2e-4), "batch": args.get("batch", 2),
           "save_steps": args.get("save_steps", 200), "keep_checkpoints": args.get("keep_checkpoints", 3),
           "resume": args.get("resume", "auto"), "validation": args.get("validation"),
           "seed": args.get("seed", 42), "max_length": args.get("max_length", 1024),
           "grad_accum": args.get("grad_accum", 1)}
    if not isinstance(cfg["epochs"], int) or not 1 <= cfg["epochs"] <= 100:
        raise ShikhiError("epochs must be an integer from 1 to 100")
    if not isinstance(cfg["lora"], int) or not 1 <= cfg["lora"] <= 256:
        raise ShikhiError("lora rank must be an integer from 1 to 256")
    if cfg["bits"] not in (4, 8, 16, 32):
        raise ShikhiError("bits must be 4, 8, 16 or 32")
    if cfg["device"] not in ("auto", "cpu", "gpu", "tpu"):
        raise ShikhiError("device must be auto, cpu, gpu or tpu")
    if cfg["device"] == "tpu" and cfg["bits"] in (4, 8):
        raise ShikhiError("4-bit and 8-bit TPU training are not enabled; use bits 16 or 32 until a TPU-compatible quantisation backend is implemented")
    if not isinstance(cfg["lr"], (int, float)) or not 0 < cfg["lr"] <= 1:
        raise ShikhiError("learning rate must be greater than 0 and at most 1")
    if not isinstance(cfg["batch"], int) or not 1 <= cfg["batch"] <= 1024:
        raise ShikhiError("batch size must be an integer from 1 to 1024")
    if not isinstance(cfg["save_steps"], int) or not 1 <= cfg["save_steps"] <= 1000000:
        raise ShikhiError("save_steps must be an integer from 1 to 1000000")
    if not isinstance(cfg["keep_checkpoints"], int) or not 1 <= cfg["keep_checkpoints"] <= 100:
        raise ShikhiError("keep_checkpoints must be an integer from 1 to 100")
    if not isinstance(cfg["seed"], int):
        raise ShikhiError("seed must be an integer")
    if not isinstance(cfg["max_length"], int) or not 8 <= cfg["max_length"] <= 131072:
        raise ShikhiError("max_length must be an integer from 8 to 131072")
    if not isinstance(cfg["grad_accum"], int) or not 1 <= cfg["grad_accum"] <= 1024:
        raise ShikhiError("grad_accum must be an integer from 1 to 1024")
    if cfg["resume"] not in ("auto", "none") and not isinstance(cfg["resume"], str):
        raise ShikhiError("resume must be auto, none or a checkpoint path")
    return cfg


def do_teach(st, args):
    data = args["data"]
    if not st.model_id:
        raise ShikhiError("select a base model first with: brain \"org/model\"")
    if data not in st.datasets:
        raise ShikhiError(f'unknown knowledge "{data}"')
    if not st.datasets[data]:
        raise ShikhiError(f'dataset "{data}" is empty')
    cfg = _teach_config(args)
    cfg["data"] = data
    # Validate training/validation records before importing ML packages or downloading a model.
    for dataset_name in (data, cfg.get("validation")):
        if dataset_name:
            if dataset_name not in st.datasets or not st.datasets[dataset_name]:
                raise ShikhiError(f'dataset "{dataset_name}" is missing or empty')
            for row in st.datasets[dataset_name]:
                _training_text(row)
    if cfg.get("validation") == data:
        raise ShikhiError("validation dataset must be different from the training dataset")
    st.teach_cfg = cfg
    st.steps.append(("TEACH", f'train {st.model_id} with "{data}" for {cfg["epochs"]} epochs ({len(st.datasets[data])} examples)'))
    if not st.dry_run and not st.check_only:
        real_train(st)


def _training_text(row):
    """Readable fallback format for instruction/response and plain-text records."""
    if "instruction" in row and "output" in row:
        extra = row.get("input", "")
        prompt = f"### Instruction:\n{row.get('instruction', '')}\n{extra}\n\n### Response:\n"
        return prompt + str(row.get("output", ""))
    if "text" in row:
        return str(row["text"])
    raise ShikhiError("records need instruction/output or text columns")


def _tokenize_supervised_rows(tokenizer, rows, max_length=1024):
    """Tokenise rows and mask user/prompt tokens so loss is applied to completions."""
    encoded = []
    for index, row in enumerate(rows, 1):
        if "instruction" in row and "output" in row:
            user_text = str(row["instruction"])
            if str(row.get("input", "")).strip():
                user_text += "\n\n" + str(row["input"])
            messages = []
            if str(row.get("system", "")).strip():
                messages.append({"role": "system", "content": str(row["system"])})
            messages.extend([
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": str(row["output"])},
            ])
            if getattr(tokenizer, "chat_template", None) and callable(getattr(tokenizer, "apply_chat_template", None)):
                full_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
                prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
                if isinstance(full_ids, dict):
                    full_ids = full_ids["input_ids"]
                if isinstance(prompt_ids, dict):
                    prompt_ids = prompt_ids["input_ids"]
                if hasattr(full_ids, "tolist"):
                    full_ids = full_ids.tolist()
                if hasattr(prompt_ids, "tolist"):
                    prompt_ids = prompt_ids.tolist()
            else:
                prompt_text = f"### Instruction:\n{user_text}\n\n### Response:\n"
                full_text = prompt_text + str(row["output"])
                if getattr(tokenizer, "eos_token", None):
                    full_text += tokenizer.eos_token
                prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
                full_ids = tokenizer(full_text, add_special_tokens=True)["input_ids"]
            prefix = 0
            for left, right in zip(prompt_ids, full_ids):
                if left != right:
                    break
                prefix += 1
            input_ids = list(full_ids[:max_length])
            labels = ([-100] * min(prefix, len(input_ids))) + input_ids[min(prefix, len(input_ids)):]
        elif "text" in row:
            tokenized = tokenizer(str(row["text"]), add_special_tokens=True)
            input_ids = list(tokenized["input_ids"][:max_length])
            labels = list(input_ids)
        else:
            raise ShikhiError(f"row {index} needs instruction/output or text columns")
        if not input_ids or not any(label != -100 for label in labels):
            raise ShikhiError(f"row {index} has no target tokens after tokenisation/truncation; increase max_length or review the record")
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


def _load_runtime(st):
    if st.runtime_model is not None and st.runtime_tokenizer is not None:
        return st.runtime_model, st.runtime_tokenizer
    if not st.model_id or not st.adapter_dir:
        raise ShikhiError("no trained adapter is loaded; run teach successfully first")
    try:
        import torch
        import transformers as transformers_module
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as exc:
        raise ShikhiError(f"inference dependencies are missing: {exc}; install torch, transformers and peft") from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(st.adapter_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        requested_device = (st.teach_cfg or {}).get("device", "auto")
        if requested_device == "tpu":
            _require_tpu(torch)
            _require_tpu_transformers_version(transformers_module)
            base = AutoModelForCausalLM.from_pretrained(st.model_id, device_map="tpu", torch_dtype="auto")
        else:
            base = AutoModelForCausalLM.from_pretrained(st.model_id, device_map="auto", torch_dtype="auto")
        model = PeftModel.from_pretrained(base, st.adapter_dir)
        model.eval()
    except Exception as exc:
        raise ShikhiError(f"could not load trained model: {exc}") from exc
    st.runtime_model, st.runtime_tokenizer = model, tokenizer
    return model, tokenizer


def generate_answer(st, question, max_new_tokens=256):
    model, tokenizer = _load_runtime(st)
    try:
        import torch
        prompt = f"### Instruction:\n{question}\n\n### Response:\n"
        inputs = tokenizer(prompt, return_tensors="pt")
        requested_device = (st.teach_cfg or {}).get("device", "auto")
        # Hugging Face TPU generation expects input tensors on CPU; the model
        # moves consumed tensors to the TPU during forward().
        if requested_device != "tpu":
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                    do_sample=False, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if not answer:
            raise ShikhiError("model returned an empty answer")
        return answer
    except ShikhiError:
        raise
    except Exception as exc:
        raise ShikhiError(f"inference failed: {exc}") from exc


def _normalise_answer(value):
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def _token_f1(reference, prediction):
    ref, pred = _normalise_answer(reference).split(), _normalise_answer(prediction).split()
    if not ref or not pred:
        return 1.0 if ref == pred else 0.0
    remaining = {}
    for token in ref:
        remaining[token] = remaining.get(token, 0) + 1
    overlap = 0
    for token in pred:
        if remaining.get(token, 0):
            overlap += 1
            remaining[token] -= 1
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_dataset(st, data_name):
    rows = st.datasets[data_name]
    if not rows or any("instruction" not in row or "output" not in row for row in rows):
        raise ShikhiError("quiz data must contain non-empty instruction and output columns")
    exact, f1_scores = [], []
    for row in rows:
        predicted = generate_answer(st, row["instruction"])
        reference = row["output"]
        exact.append(_normalise_answer(predicted) == _normalise_answer(reference))
        f1_scores.append(_token_f1(reference, predicted))
    return {"examples": len(rows), "exact_match": sum(exact) / len(exact),
            "token_f1": sum(f1_scores) / len(f1_scores)}


def do_quiz(st, args):
    data = args["data"]
    if data not in st.datasets:
        raise ShikhiError(f'unknown knowledge "{data}"')
    if st.dry_run or st.check_only:
        st.steps.append(("QUIZ", f'preview evaluation of "{data}" ({len(st.datasets[data])} rows); no model calls'))
        return
    st.eval_results = evaluate_dataset(st, data)
    if args.get("report"):
        target = _safe_output_path(args["report"], "evaluation report")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "shikhi_version": VERSION, "base_model": st.model_id, "dataset": data,
            "results": st.eval_results,
            "metric_note": "Exact match and whitespace-token F1 are task-dependent text-overlap metrics, not semantic quality scores.",
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        st.steps.append(("REPORT", f"evaluation report saved to {target}"))
    st.steps.append(("QUIZ", f'evaluated {st.eval_results["examples"]} examples; exact match {st.eval_results["exact_match"]:.3f}; token F1 {st.eval_results["token_f1"]:.3f}'))


def do_publish(st, args):
    if st.dry_run or st.check_only:
        st.steps.append(("PUBLISH", f'preview publish to "{args["dir"]}"; no files copied'))
        return
    if not st.adapter_dir or not Path(st.adapter_dir).is_dir():
        raise ShikhiError("there is no trained adapter to publish; run teach successfully first")
    target = Path(args["dir"])
    if target.is_absolute() or ".." in target.parts or not target.parts:
        raise ShikhiError("publish destination must be a relative path without '..'")
    try:
        target.resolve().relative_to(Path.cwd().resolve())
    except ValueError as exc:
        raise ShikhiError("publish destination must remain inside the current project directory") from exc
    if target.exists():
        raise ShikhiError(f'publish destination "{target}" already exists; refusing to overwrite')
    try:
        shutil.copytree(st.adapter_dir, target)
    except OSError as exc:
        raise ShikhiError(f"could not publish adapter: {exc}") from exc
    st.steps.append(("PUBLISH", f'published adapter to "{target}"'))


def _safe_output_path(value, what="output"):
    target = Path(value).expanduser()
    if target.is_absolute() or ".." in target.parts or not target.parts:
        raise ShikhiError(f"{what} must be a relative path without '..'")
    resolved = target.resolve()
    try:
        resolved.relative_to(Path.cwd().resolve())
    except ValueError as exc:
        raise ShikhiError(f"{what} must remain inside the current project directory") from exc
    if resolved.exists():
        raise ShikhiError(f'{what} "{target}" already exists; refusing to overwrite')
    return resolved


def do_load(st, args):
    adapter = Path(args["adapter"]).expanduser()
    if st.dry_run or st.check_only:
        st.steps.append(("LOAD", f'preview loading adapter "{adapter}"'))
        return
    if not adapter.is_dir() or not (adapter / "adapter_config.json").is_file():
        raise ShikhiError(f'invalid PEFT adapter directory: "{adapter}"')
    base_model = args.get("base_model")
    metadata_path = adapter / "shikhi_model.json"
    if not base_model and metadata_path.is_file():
        try:
            base_model = json.loads(metadata_path.read_text(encoding="utf-8")).get("base_model")
        except (OSError, json.JSONDecodeError):
            base_model = None
    if not base_model:
        raise ShikhiError('load needs a base model: load "adapter_dir" base "org/model"')
    st.model_id = base_model
    st.adapter_dir = str(adapter.resolve())
    st.runtime_model = None
    st.runtime_tokenizer = None
    _load_runtime(st)
    st.steps.append(("LOAD", f'loaded adapter "{adapter}" with base model {base_model}'))


def do_merge(st, args):
    if st.dry_run or st.check_only:
        st.steps.append(("MERGE", f'preview merging adapter to "{args["dir"]}"'))
        return
    if not st.adapter_dir or not st.model_id:
        raise ShikhiError("merge requires a trained or loaded adapter; run teach or load first")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as exc:
        raise ShikhiError("model merging requires torch, transformers and peft") from exc
    target = _safe_output_path(args["dir"], "merge destination")
    try:
        # Reload the base model in full precision. Training-time 4/8-bit weights
        # are not a reliable merge target across PEFT backends.
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(st.model_id, torch_dtype=dtype, device_map="auto")
        peft_model = PeftModel.from_pretrained(base, st.adapter_dir)
        merge_method = getattr(peft_model, "merge_and_unload", None)
        if not callable(merge_method):
            raise ShikhiError("the loaded PEFT model does not support merge_and_unload for this adapter method")
        merged = merge_method()
        tokenizer = AutoTokenizer.from_pretrained(st.adapter_dir)
        target.mkdir(parents=True, exist_ok=False)
        merged.save_pretrained(target)
        tokenizer.save_pretrained(target)
        source_metadata = Path(st.adapter_dir) / "shikhi_model.json"
        if source_metadata.is_file():
            shutil.copy2(source_metadata, target / "shikhi_model.json")
    except Exception as exc:
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        if isinstance(exc, ShikhiError):
            raise
        raise ShikhiError(f"model merge failed: {exc}") from exc
    st.merged_dir = str(target)
    st.runtime_model = merged
    st.runtime_tokenizer = tokenizer
    st.steps.append(("MERGE", f"merged model saved to {target}"))


def do_export(st, args):
    if st.dry_run or st.check_only:
        st.steps.append(("EXPORT", f'preview GGUF export to "{args["file"]}"'))
        return
    if not st.merged_dir or not Path(st.merged_dir).is_dir():
        raise ShikhiError("GGUF export requires a merged Hugging Face model; run merge first")
    precision = args["precision"].lower()
    if precision not in ("f16", "bf16", "f32"):
        raise ShikhiError("GGUF conversion precision must be f16, bf16 or f32; use quantize for Q formats")
    llama_dir = os.environ.get("LLAMA_CPP_DIR")
    if not llama_dir or not Path(llama_dir).is_dir():
        raise ShikhiError("set LLAMA_CPP_DIR to an existing llama.cpp checkout before GGUF export")
    converter = Path(llama_dir) / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ShikhiError(f"llama.cpp converter not found: {converter}")
    target = _safe_output_path(args["file"], "GGUF output")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() != ".gguf":
        raise ShikhiError("GGUF output filename must end in .gguf")
    command = [sys.executable, str(converter), st.merged_dir, "--outfile", str(target), "--outtype", precision]
    try:
        __import__("subprocess").run(command, check=True, capture_output=True, text=True, timeout=7200)
        if not target.is_file() or target.stat().st_size == 0:
            raise ShikhiError("llama.cpp conversion finished without producing a non-empty GGUF file")
    except ShikhiError:
        raise
    except Exception as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise ShikhiError(f"GGUF conversion failed: {detail[-1000:]}") from exc
    st.exported_file = str(target)
    st.steps.append(("EXPORT", f"GGUF model exported to {target}"))


def do_quantize(st, args):
    if st.dry_run or st.check_only:
        st.steps.append(("QUANTIZE", f'preview {args["type"]} quantisation to "{args["output"]}"'))
        return
    source = Path(args["input"]).expanduser()
    if not source.is_file() or source.suffix.lower() != ".gguf":
        raise ShikhiError("quantize input must be an existing GGUF file")
    quant_type = args["type"].upper()
    allowed = {"Q2_K", "Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"}
    if quant_type not in allowed:
        raise ShikhiError(f"unsupported quantisation type; choose one of {', '.join(sorted(allowed))}")
    llama_dir = os.environ.get("LLAMA_CPP_DIR")
    if not llama_dir or not Path(llama_dir).is_dir():
        raise ShikhiError("set LLAMA_CPP_DIR to an existing llama.cpp checkout before quantisation")
    candidates = [Path(llama_dir) / "build" / "bin" / "llama-quantize",
                  Path(llama_dir) / "build" / "bin" / "llama-quantize.exe"]
    quantizer = next((item for item in candidates if item.is_file()), None)
    if quantizer is None:
        raise ShikhiError("llama-quantize executable not found; build llama.cpp first")
    target = _safe_output_path(args["output"], "quantised output")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() != ".gguf":
        raise ShikhiError("quantised output filename must end in .gguf")
    command = [str(quantizer), str(source.resolve()), str(target), quant_type]
    try:
        __import__("subprocess").run(command, check=True, capture_output=True, text=True, timeout=7200)
        if not target.is_file() or target.stat().st_size == 0:
            raise ShikhiError("llama-quantize finished without producing a non-empty GGUF file")
    except ShikhiError:
        raise
    except Exception as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise ShikhiError(f"GGUF quantisation failed: {detail[-1000:]}") from exc
    st.exported_file = str(target)
    st.steps.append(("QUANTIZE", f"{quant_type} GGUF saved to {target}"))


def do_smoke_test(st, args):
    if st.dry_run or st.check_only:
        st.steps.append(("SMOKE", "preview model smoke test; no model inference"))
        return
    if st.runtime_model is None and not st.adapter_dir:
        raise ShikhiError("smoke_test requires a trained, loaded or merged model")
    answer = generate_answer(st, args.get("prompt", "Reply with the word READY."))
    if not answer.strip():
        raise ShikhiError("model smoke test returned an empty answer")
    st.steps.append(("SMOKE", f"model responded successfully: {answer[:160]}"))


def configure_lowbit(st, args):
    """Select a local low-bit inference backend; does not download or quantise models."""
    model = Path(args["model"]).expanduser()
    precision = str(args["precision"])
    backend = args["backend"].lower()
    device = args["device"].lower()
    if precision not in ("1.58", "2"):
        raise ShikhiError("lowbit precision must be 1.58 (BitNet ternary) or 2 (2-bit GGUF)")
    if device not in ("cpu", "gpu"):
        raise ShikhiError("lowbit device must be cpu or gpu")
    if backend == "bitnet" and device == "gpu":
        raise ShikhiError("BitNet.cpp GPU selection is not exposed by its documented run_inference.py interface; use CPU or a separately validated GPU-enabled runtime")
    expected_backend = "bitnet" if precision == "1.58" else "llamacpp"
    if backend != expected_backend:
        raise ShikhiError(f"{precision}-bit mode requires backend {expected_backend}")
    if not model.is_file():
        raise ShikhiError(f'low-bit model file not found: "{model}"')
    if model.suffix.lower() != ".gguf":
        raise ShikhiError("low-bit inference currently requires a local .gguf model file")
    st.lowbit_config = {"model": str(model.resolve()), "precision": precision,
                        "backend": backend, "device": device}
    st.runtime_model = None
    st.runtime_tokenizer = None
    st.steps.append(("LOWBIT", f"selected {precision}-bit {backend} inference on {device}; model format not independently verified"))


def lowbit_generate(st, question, max_new_tokens=256):
    """Run low-bit inference through BitNet.cpp or llama-cpp-python.

    1.58-bit means BitNet ternary weights, not literal binary 1-bit weights.
    2-bit requires a model already quantised to a supported 2-bit GGUF format.
    """
    cfg = st.lowbit_config
    if not cfg:
        raise ShikhiError("no low-bit model configured")
    if cfg["backend"] == "llamacpp":
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ShikhiError("2-bit inference requires llama-cpp-python; install a CPU or CUDA-enabled build") from exc
        try:
            if cfg["device"] == "gpu":
                support = getattr(__import__("llama_cpp"), "llama_supports_gpu_offload", None)
                if support is None or not support():
                    raise ShikhiError("the installed llama-cpp-python build does not report GPU offload support")
            engine = Llama(model_path=cfg["model"], n_gpu_layers=(-1 if cfg["device"] == "gpu" else 0), verbose=False)
            result = engine.create_chat_completion(
                messages=[{"role": "user", "content": question}],
                max_tokens=max_new_tokens, temperature=0.0)
            answer = result["choices"][0]["message"]["content"].strip()
            if not answer:
                raise ShikhiError("low-bit model returned an empty answer")
            return answer
        except ShikhiError:
            raise
        except Exception as exc:
            raise ShikhiError(f"llama.cpp low-bit inference failed: {exc}") from exc

    # BitNet.cpp's official run_inference.py interface; path supplied by user.
    runner = os.environ.get("BITNET_RUNNER")
    if not runner or not Path(runner).is_file():
        raise ShikhiError("1.58-bit inference requires BitNet.cpp run_inference.py; set BITNET_RUNNER to its path")
    command = [sys.executable, runner, "-m", cfg["model"], "-p", question,
               "-n", str(max_new_tokens), "-temp", "0.0", "-cnv"]
    try:
        completed = __import__("subprocess").run(command, check=True, capture_output=True,
                                                  text=True, timeout=900)
        answer = completed.stdout.strip()
        if not answer:
            raise ShikhiError("BitNet.cpp returned no answer on stdout")
        return answer
    except ShikhiError:
        raise
    except Exception as exc:
        raise ShikhiError(f"BitNet.cpp inference failed: {exc}") from exc


def do_talk(st, args):
    question = args["text"].strip()
    if not question:
        raise ShikhiError("talk question cannot be empty")
    if st.dry_run or st.check_only:
        st.steps.append(("TALK", f'preview inference question: {question}; no model calls'))
        return
    # Prefer the explicitly configured low-bit inference backend when present.
    # Otherwise retain the standard trained-adapter inference path.
    answer = lowbit_generate(st, question) if st.lowbit_config else generate_answer(st, question)
    st.steps.append(("TALK", f"question: {question}\nanswer: {answer}"))

def do_show(st, args):
    what = args["text"].strip()
    rows = st.datasets.get(what)
    if rows is None:
        key = next((k for k in st.datasets if k.lower() == what.lower()), None)
        rows = st.datasets.get(key) if key else None
        what = key or what
    if rows is not None:
        first = dict(list(rows[0].items())[:4]) if rows else "(empty)"
        st.steps.append(("SHOW", f'"{what}": {len(rows)} rows, first row: {first}'))
    elif what.lower() in ("mission", "লক্ষ্য"):
        st.steps.append(("SHOW", f'mission: {st.mission or "(not set)"}'))
    else:
        st.steps.append(("SHOW", f'known knowledge: {", ".join(st.datasets) or "(none)"}'))


def do_help(st, args):
    st.steps.append(("HELP", """SHIKHI — bilingual commands:
  mission / লক্ষ্য       set project goal
  knowledge / তথ্য      load CSV, TSV, TXT, MD or JSON data
  download / ডাউনলোড    download a Hugging Face dataset split with optional row limit
  divide / ভাগ          shuffled split: divide d 80/10/10 into train, valid, test seed 42
  clean / পরিষ্কার      remove empty rows, duplicates or overlong records
  load / লোড            load a saved LoRA adapter
  merge / মার্জ         merge an adapter into a standalone Hugging Face model
  export / রপ্তানি      convert a merged model to GGUF using local llama.cpp
  quantize / কোয়ান্টাইজ quantise GGUF using local llama.cpp
  smoke_test / স্মোক_টেস্ট run a quick inference check
  report / প্রতিবেদন    inspect dataset quality and statistics
  brain / মস্তিষ্ক      choose base model
  lowbit / লোবিট       configure 1.58-bit BitNet or 2-bit GGUF inference
  teach / শেখাও         configure fine-tuning
  quiz / পরীক্ষা        evaluate a trained model
  publish / প্রকাশ      copy a trained adapter
  talk / কথা            ask the trained model
  show / দেখাও          inspect state
  agent / সহকারী        choose provider, make data or suggest a program
  help / সাহায্য        show this help
CLI: --plan previews; --check validates syntax only."""))


def do_agent(st, args):
    act = args["act"]
    if act == "provider":
        name = args["provider"]
        if name not in PROVIDERS:
            raise ShikhiError(f'unknown provider "{name}"; built-in: {", ".join(PROVIDERS)}')
        st.agent.update(PROVIDERS[name])
        st.agent["ready"] = True
        st.steps.append(("AGENT", f'helper provider selected: {name}'))
        return
    if act == "make":
        name = _safe_name(args["name"], "dataset name")
        count = args["count"]
        if not isinstance(count, int) or not 1 <= count <= 500:
            raise ShikhiError("agent example count must be from 1 to 500")
        if name in st.datasets:
            raise ShikhiError(f'dataset "{name}" already exists')
        if not st.agent["ready"]:
            raise ShikhiError('choose a helper first: agent "pollinations"')
        st.steps.append(("AGENT", f'generate {count} examples about "{args["topic"]}"'))
        if st.dry_run or st.check_only:
            st.steps.append(("AGENT", "(preview only: no network call)"))
            return
        system = ('Reply only with JSON Lines. Each line must be an object with string '
                  '"instruction" and "output" properties. No markdown.')
        reply = agent_chat(st, system, f"Create {count} accurate question/answer pairs about: {args['topic']}.")
        pairs = []
        for line in reply.splitlines():
            try:
                obj = json.loads(line.strip().strip("`"))
                if isinstance(obj, dict) and isinstance(obj.get("instruction"), str) and isinstance(obj.get("output"), str) and obj["instruction"].strip() and obj["output"].strip():
                    pairs.append({"instruction": obj["instruction"].strip(), "output": obj["output"].strip()})
            except json.JSONDecodeError:
                continue
        if not pairs:
            raise ShikhiError("provider returned no valid instruction/output records")
        path = Path(f"{name}.csv")
        if path.exists():
            raise ShikhiError(f'output file "{path}" already exists; refusing to overwrite')
        with path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["instruction", "output"])
            writer.writeheader()
            writer.writerows(pairs)
        st.datasets[name] = pairs
        st.steps.append(("AGENT", f'created {len(pairs)} examples in "{path}"'))
        return
    if act == "suggest":
        if not st.agent["ready"]:
            raise ShikhiError('choose a helper first: agent "pollinations"')
        if st.dry_run or st.check_only:
            st.steps.append(("AGENT", "(preview only: no network call)"))
            return
        reply = agent_chat(st, "Write a Shikhi program only.", f"Create a program for: {st.mission or 'an AI assistant'}")
        path = Path("suggested.ai")
        if path.exists():
            raise ShikhiError('suggested.ai already exists; refusing to overwrite')
        with path.open("x", encoding="utf-8") as handle:
            handle.write(reply.strip() + "\n")
        st.steps.append(("AGENT", 'draft saved to "suggested.ai"; review before running'))
        return
    raise ShikhiError("invalid agent command")


HANDLERS = {"mission": do_mission, "knowledge": do_knowledge, "divide": do_divide, "download": do_download,
            "brain": do_brain, "teach": do_teach, "quiz": do_quiz,
            "clean": do_clean, "report": do_report,
            "publish": do_publish, "talk": do_talk, "show": do_show,
            "help": do_help, "agent": do_agent, "lowbit": configure_lowbit,
            "load": do_load, "merge": do_merge, "export": do_export,
            "quantize": do_quantize, "smoke_test": do_smoke_test}


def strip_comment(line):
    out, quoted, escaped = [], False, False
    for ch in line:
        if ch == '"' and not escaped:
            quoted = not quoted
        if ch == "#" and not quoted:
            break
        out.append(ch)
        escaped = (ch == "\\" and not escaped)
        if ch != "\\":
            escaped = False
    return "".join(out).strip()


def tokenize(line):
    tokens, i = [], 0
    while i < len(line):
        if line[i].isspace():
            i += 1
            continue
        if line[i] == '"':
            start, i, escaped = i, i + 1, False
            while i < len(line):
                if line[i] == '"' and not escaped:
                    i += 1
                    break
                escaped = line[i] == "\\" and not escaped
                if line[i] != "\\":
                    escaped = False
                i += 1
            else:
                raise ShikhiError("unclosed quoted string")
            tokens.append(line[start:i])
        else:
            start = i
            while i < len(line) and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def sval(token):
    if len(token) >= 2 and token[0] == token[-1] == '"':
        return bytes(token[1:-1], "utf-8").decode("unicode_escape") if "\\\\" in token else token[1:-1].replace('\\"', '"')
    return token.strip('"')


def join_quoted(words, start):
    return " ".join(sval(w) for w in words[start:]).strip()


def parse_statement(line):
    words = tokenize(line)
    if not words:
        raise ShikhiError("empty statement")
    kw = keyword(words[0])
    if kw is None:
        raise ShikhiError(f'unknown command "{words[0]}"')
    args = {}
    low = [w.lower().strip(",") for w in words]
    if kw == "mission":
        args["text"] = join_quoted(words, 1)
    elif kw == "knowledge":
        if len(words) < 2:
            raise ShikhiError('knowledge needs: knowledge "file.csv" [named dataset]')
        args["path"] = sval(words[1])
        stem = Path(args["path"]).stem
        args["name"] = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "dataset"
        for i, word in enumerate(words[:-1]):
            if walias(word) == "named":
                args["name"] = sval(words[i + 1])
                break
    elif kw == "divide":
        if len(words) < 5:
            raise ShikhiError("divide needs: divide source 80/10/10 into train, valid, test seed 42")
        ratio_token = words[2]
        if walias(words[3]) != "into":
            raise ShikhiError('divide needs the word "into" or "মধ্যে"')
        ratio_parts = ratio_token.split("/")
        if len(ratio_parts) not in (2, 3):
            raise ShikhiError("divide supports two-way or three-way percentage splits")
        try:
            ratios = [int(part) for part in ratio_parts]
        except ValueError as exc:
            raise ShikhiError("split ratios must be integers") from exc
        if any(part <= 0 for part in ratios) or sum(ratios) != 100:
            raise ShikhiError("split percentages must be positive and add to 100")
        tail = words[4:]
        seed = 42
        if "seed" in [item.lower() for item in tail]:
            seed_index = [item.lower() for item in tail].index("seed")
            try:
                seed = int(tail[seed_index + 1])
            except (IndexError, ValueError) as exc:
                raise ShikhiError("seed must be followed by an integer") from exc
            tail = tail[:seed_index]
        names = " ".join(tail).split(",")
        if len(names) != len(ratios):
            raise ShikhiError(f"this split requires exactly {len(ratios)} destination names")
        destinations = [sval(item.strip()) for item in names]
        args.update(name=sval(words[1]), pct=ratios[0], left=destinations[0],
                    right=destinations[1], ratios=ratios, destinations=destinations, seed=seed)
    elif kw == "brain":
        args["model"] = join_quoted(words, 1)
    elif kw == "teach":
        if len(words) < 4 or keyword(words[1]) != "brain" or walias(words[2]) != "with":
            raise ShikhiError("teach needs: teach brain with dataset")
        args["data"] = sval(words[3])
        defaults = {"epochs": 3, "lora": 16, "bits": 4, "lr": 2e-4, "batch": 2, "device": "auto",
                    "save_steps": 200, "keep_checkpoints": 3, "resume": "auto",
                    "validation": None, "seed": 42, "max_length": 1024, "grad_accum": 1}
        numeric = {"epochs": int, "lora": int, "bits": int, "lr": float, "batch": int,
                   "save_steps": int, "keep_checkpoints": int, "seed": int,
                   "max_length": int, "grad_accum": int}
        for i, word in enumerate(words[4:], 4):
            opt = walias(word) or word.lower().strip(",")
            if opt == "for":
                continue
            if opt in ("validation", "resume") and i + 1 < len(words):
                value = sval(words[i + 1])
                defaults[opt] = value.lower() if opt == "resume" and value.lower() in ("auto", "none") else value
                continue
            if opt == "device" and i + 1 < len(words):
                defaults["device"] = sval(words[i + 1]).lower()
                continue
            if opt in numeric:
                candidates = words[i+1:i+2] + words[max(4, i-1):i]
                value = None
                for candidate in candidates:
                    try:
                        value = numeric[opt](candidate.strip(","))
                        break
                    except ValueError:
                        pass
                if value is not None:
                    defaults[opt] = value
        # "for 5 epochs" form
        for i, word in enumerate(words[4:], 4):
            if walias(word) == "epochs" and i > 4:
                try:
                    defaults["epochs"] = int(words[i-1])
                except ValueError:
                    pass
        args.update(defaults)
    elif kw == "load":
        if len(words) < 2:
            raise ShikhiError('load needs: load "adapter_dir" [base "org/model"]')
        args["adapter"] = sval(words[1])
        for i, word in enumerate(words[:-1]):
            if word.lower() == "base":
                args["base_model"] = sval(words[i + 1])
                break
    elif kw == "merge":
        args["dir"] = "merged_model"
        for i, word in enumerate(words[:-1]):
            if walias(word) == "to":
                args["dir"] = sval(words[i + 1])
                break
    elif kw == "export":
        options = {}
        for i, word in enumerate(words[:-1]):
            key = word.lower().strip(",:")
            if key in ("format", "precision") and i + 1 < len(words):
                options[key] = sval(words[i + 1]).lower()
            if walias(word) == "to":
                options["file"] = sval(words[i + 1])
        if options.get("format") != "gguf" or "file" not in options:
            raise ShikhiError('export needs: export brain format gguf precision f16 to "model.gguf"')
        options.setdefault("precision", "f16")
        args.update(options)
    elif kw == "quantize":
        if len(words) < 5 or walias(words[2]) != "to":
            raise ShikhiError('quantize needs: quantize "input.gguf" to q4_k_m "output.gguf"')
        args.update(input=sval(words[1]), type=sval(words[3]), output=sval(words[4]))
    elif kw == "smoke_test":
        prompt_start = 2 if len(words) > 1 and keyword(words[1]) == "brain" else 1
        args["prompt"] = join_quoted(words, prompt_start) or "Reply with the word READY."
    elif kw == "lowbit":
        if len(words) < 7:
            raise ShikhiError('lowbit needs: lowbit "model.gguf" precision 2 backend llamacpp device cpu')
        args["model"] = sval(words[1])
        options = {}
        for i in range(2, len(words) - 1):
            key = words[i].lower().strip(",:")
            if key in ("precision", "backend", "device"):
                options[key] = sval(words[i + 1]).lower()
        missing = {"precision", "backend", "device"} - options.keys()
        if missing:
            raise ShikhiError(f'lowbit is missing options: {", ".join(sorted(missing))}')
        args.update(options)
    elif kw == "download":
        if len(words) < 2:
            raise ShikhiError('download needs: download "org/dataset" split train named dataset [limit 10000]')
        args["dataset"] = sval(words[1])
        args["split"] = "train"
        for i, word in enumerate(words[:-1]):
            key = word.lower().strip(",:")
            if key == "split":
                args["split"] = sval(words[i + 1])
            elif key == "named":
                args["name"] = sval(words[i + 1])
            elif key == "limit":
                try:
                    args["limit"] = int(words[i + 1])
                except (IndexError, ValueError) as exc:
                    raise ShikhiError("download limit must be a positive integer") from exc
        if "name" not in args:
            raise ShikhiError("download needs a destination name: named dataset")
    elif kw == "clean":
        if len(words) < 3:
            raise ShikhiError("clean needs: clean dataset remove_empty | remove_duplicates | max_chars N")
        operation = words[2].lower()
        if operation not in ("remove_empty", "remove_duplicates", "max_chars"):
            raise ShikhiError("clean operation must be remove_empty, remove_duplicates or max_chars")
        args.update(name=sval(words[1]), operation=operation)
        if operation == "max_chars":
            try:
                args["limit"] = int(words[3])
            except (IndexError, ValueError) as exc:
                raise ShikhiError("max_chars needs a positive integer") from exc
    elif kw == "report":
        if len(words) != 2:
            raise ShikhiError("report needs exactly one dataset name")
        args["name"] = sval(words[1])
    elif kw == "quiz":
        if len(words) >= 4 and keyword(words[1]) == "brain" and walias(words[2]) == "on":
            args["data"] = sval(words[3])
        elif len(words) >= 3 and walias(words[1]) == "on":
            args["data"] = sval(words[2])
        else:
            raise ShikhiError("quiz needs: quiz brain on dataset")
        for i, word in enumerate(words[:-1]):
            if word.lower() == "save":
                args["report"] = sval(words[i + 1])
                break
    elif kw == "publish":
        if len(words) < 2:
            raise ShikhiError("publish needs a brain argument")
        args["dir"] = "shikhi_output"
        for i, word in enumerate(words[:-1]):
            if walias(word) == "to":
                args["dir"] = sval(words[i+1])
                break
    elif kw in ("talk", "show"):
        args["text"] = join_quoted(words, 1)
    elif kw == "agent":
        if len(words) >= 2 and words[1].startswith('"'):
            args.update(act="provider", provider=sval(words[1]).lower())
        elif len(words) >= 2 and words[1].lower() == "suggest":
            args["act"] = "suggest"
        elif len(words) >= 2 and words[1].lower() == "make":
            try:
                count = int(words[2])
                if count < 1 or count > 500:
                    raise ValueError
                if words[3].lower() != "examples":
                    raise ValueError
                ai = next(i for i, w in enumerate(low) if w == "about")
                ni = next(i for i, w in enumerate(low) if walias(w) == "named")
                if ai + 1 >= len(words) or ni + 1 >= len(words):
                    raise ValueError
                topic, name = sval(words[ai+1]), sval(words[ni+1])
                if not topic or not name or ni <= ai:
                    raise ValueError
                args.update(act="make", count=count, topic=topic, name=name)
            except (ValueError, StopIteration, IndexError):
                raise ShikhiError('agent needs: agent make N examples about "topic" named dataset')
        else:
            raise ShikhiError('agent needs a quoted provider, "make", or "suggest"')
    return kw, args


def validate_program(text):
    """Parse-only validation. No handlers, file reads, network or ML imports."""
    for number, raw in enumerate(text.splitlines(), 1):
        line = strip_comment(raw)
        if not line or line.endswith(":"):
            continue
        try:
            parse_statement(line)
        except ShikhiError as exc:
            raise ShikhiError(f"line {number}: {exc}\n   -> {raw.strip()}") from exc
    return True


def run(text, dry_run=False, check_only=False):
    if check_only:
        validate_program(text)
        st = State()
        st.check_only = True
        print("SHIKHI: syntax OK")
        return st
    st = State()
    st.dry_run = dry_run
    for number, raw in enumerate(text.splitlines(), 1):
        line = strip_comment(raw)
        if not line or line.endswith(":"):
            continue
        try:
            kw, args = parse_statement(line)
            HANDLERS[kw](st, args)
        except ShikhiError as exc:
            raise ShikhiError(f"line {number}: {exc}\n   -> {raw.strip()}") from exc
        except Exception as exc:
            raise ShikhiError(f"line {number}: command failed ({exc})\n   -> {raw.strip()}") from exc
    print("=" * 62)
    print(f"SHIKHI v{VERSION}")
    if st.mission:
        print(f"mission: {st.mission}")
    for kind, message in st.steps:
        print(f"[{kind:8s}] {message}")
    if dry_run:
        print("\n(plan only: no training or network calls)")
        return st
    return st


def _find_lora_target_modules(model):
    """Select a supported common attention projection pattern from the loaded model."""
    module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules() if name}
    split_qkv = [name for name in ("q_proj", "k_proj", "v_proj", "o_proj") if name in module_names]
    if all(name in module_names for name in ("q_proj", "k_proj", "v_proj")):
        return split_qkv
    for fused in ("c_attn", "query_key_value", "Wqkv"):
        if fused in module_names:
            return [fused]
    raise ShikhiError("unsupported model attention layout: could not identify common LoRA target modules; this model needs an architecture-specific adapter configuration")


def _require_tpu_transformers_version(transformers_module):
    """The documented explicit TPU device mapping is provided by Transformers 5.x."""
    version = getattr(transformers_module, "__version__", None)
    try:
        major = int(str(version).split(".", 1)[0])
    except (TypeError, ValueError):
        major = 0
    if major < 5:
        raise ShikhiError(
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
        raise ShikhiError(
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
        raise ShikhiError(f"training dependencies are missing: {exc}; install torch, transformers, peft and datasets") from exc
    cfg = _teach_config(st.teach_cfg)
    rows = st.datasets[cfg["data"]]
    if not rows:
        raise ShikhiError("training data is empty")
    adapter_dir = Path(".shikhi") / "trained_adapter"
    checkpoint_dir = Path(".shikhi") / "checkpoints"
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    owns_process_group = False
    if distributed:
        if not torch.cuda.is_available():
            raise ShikhiError("single-node DDP requires CUDA")
        if local_rank >= torch.cuda.device_count():
            raise ShikhiError(f"LOCAL_RANK={local_rank} exceeds visible CUDA devices")
        torch.cuda.set_device(local_rank)
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl", init_method="env://")
            owns_process_group = True

    def _ddp_barrier():
        if distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    is_global_main = rank == 0
    if adapter_dir.exists():
        raise ShikhiError(f"training output {adapter_dir} already exists; move it or choose a fresh workspace")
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
        # In torchrun mode each process owns one complete model replica on its
        # LOCAL_RANK device. Do not let device_map="auto" shard across the node.
        model_device_map = (
            None if distributed else
            ("tpu" if requested_device == "tpu" else
             ("cpu" if requested_device == "cpu" else "auto"))
        )
        model_kwargs = {"quantization_config": quant, "device_map": model_device_map}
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
        manifest_path = checkpoint_dir / "run_manifest.json"
        manifest = _experiment_manifest(
            st.model_id, cfg, rows,
            st.datasets.get(cfg.get("validation")) if cfg.get("validation") else None,
        )
        # Rank 0 alone creates shared checkpoint metadata. It publishes setup
        # status so all workers either proceed together or fail together.
        setup_status = checkpoint_dir / "ddp_setup_status.json"
        setup_error = None
        if is_global_main:
            try:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                complete_checkpoints = [
                    item for item in checkpoint_dir.glob("checkpoint-*")
                    if item.is_dir() and (item / "trainer_state.json").is_file()
                ]
                if manifest_path.is_file():
                    try:
                        previous_manifest = json.loads(
                            manifest_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ShikhiError(
                            f"checkpoint manifest is unreadable: {exc}"
                        ) from exc
                    if previous_manifest != manifest and complete_checkpoints:
                        raise ShikhiError(
                            "checkpoint workspace belongs to a different model, dataset or training configuration; move .shikhi/checkpoints to a new workspace before starting"
                        )
                elif complete_checkpoints:
                    raise ShikhiError(
                        "cannot safely auto-resume checkpoints without a Shikhi run manifest; move the old checkpoint directory or use a fresh workspace"
                    )
                if complete_checkpoints and cfg["resume"] == "none":
                    raise ShikhiError(
                        "checkpoint files already exist; move .shikhi/checkpoints to a fresh workspace before using resume none"
                    )
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception as exc:
                setup_error = repr(exc)
            setup_status.write_text(
                json.dumps({"error": setup_error}), encoding="utf-8"
            )
        _ddp_barrier()
        if setup_status.is_file():
            setup_result = json.loads(setup_status.read_text(encoding="utf-8"))
            if setup_result.get("error"):
                raise ShikhiError(
                    f"distributed checkpoint setup failed: {setup_result['error']}"
                )
        elif distributed:
            raise ShikhiError("rank 0 did not publish distributed checkpoint setup status")
        complete_checkpoints = [
            item for item in checkpoint_dir.glob("checkpoint-*")
            if item.is_dir() and (item / "trainer_state.json").is_file()
        ]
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
            remove_unused_columns=False, seed=cfg["seed"],
            **({"ddp_find_unused_parameters": False} if distributed else {}))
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
        if is_global_main:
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
            (adapter_dir / "shikhi_model.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
        _ddp_barrier()
        st.adapter_dir = str(adapter_dir)
        st.runtime_model, st.runtime_tokenizer = model, tokenizer
        st.steps.append(("TRAINED", f"LoRA adapter saved to {adapter_dir}"))
        if owns_process_group and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    except ShikhiError:
        if owns_process_group and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        raise
    except Exception as exc:
        if owns_process_group and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        raise ShikhiError(f"training failed: {exc}") from exc

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Explicit, discoverable command form: `shikhi run program.ai`.
    # The shorter legacy form `shikhi program.ai` remains supported.
    if argv and argv[0].lower() == "run":
        argv.pop(0)

    parser = argparse.ArgumentParser(
        prog="shikhi",
        description=f"Shikhi v{VERSION} — bilingual English/Bangla AI program runner",
        epilog="Examples: shikhi run test.ai | shikhi run test.ai --plan | shikhi run test.ai --check",
    )
    parser.add_argument("--version", action="version", version=f"Shikhi {VERSION}")
    parser.add_argument("program", help="path to a .ai program")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="preview without training or network calls")
    group.add_argument("--check", action="store_true", help="syntax check only; no file or model access")
    args = parser.parse_args(argv)

    program_path = Path(args.program)
    if program_path.suffix.lower() != ".ai":
        parser.error(f'expected a Shikhi .ai program, got "{program_path.name}"')
    try:
        with program_path.open(encoding="utf-8") as handle:
            program_text = handle.read()
        run(program_text, dry_run=args.plan, check_only=args.check)
    except (OSError, ShikhiError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
