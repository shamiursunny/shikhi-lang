"""Command handlers: one ``do_*`` function per Shikhi keyword."""
from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path
from typing import Any

from . import agent, data, exporting, inference, lowbit, training
from ._version import __version__ as VERSION
from .config import teach_config
from .data import columns_of, dataset_report, load_knowledge
from .errors import (ShikhiConfigError, ShikhiDataError, ShikhiDependencyError, ShikhiError,
                     ShikhiRuntimeError)
from .security import atomic_write_text, safe_name, safe_output_path
from .state import State
from .training import _training_text

HELP_TEXT = """SHIKHI — bilingual commands:
  mission / লক্ষ্য       set project goal
  knowledge / তথ্য      load CSV, TSV, TXT, MD, JSON or JSONL data
  download / ডাউনলোড    download a Hugging Face dataset split with optional row limit
  divide / ভাগ          shuffled split: divide d 80/10/10 into train, valid, test seed 42
  clean / পরিষ্কার      remove empty rows, duplicates or overlong records
  load / লোড            load a saved LoRA adapter
  merge / মার্জ         merge an adapter into a standalone Hugging Face model
  export / রপ্তানি      convert a merged model to GGUF using local llama.cpp
  quantize / কোয়ান্টাইজ quantise GGUF using local llama.cpp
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
CLI: --plan previews; --check validates syntax only."""


def _require_dataset(st: State, name: str) -> list[dict[str, str]]:
    if name not in st.datasets:
        raise ShikhiConfigError(f'unknown knowledge "{name}"')
    return st.datasets[name]


def do_mission(st: State, args: dict[str, Any]) -> None:
    if not args["text"].strip():
        raise ShikhiConfigError("mission text cannot be empty")
    st.mission = args["text"]
    st.steps.append(("GOAL", f'mission: {args["text"]}'))


def do_knowledge(st: State, args: dict[str, Any]) -> None:
    name = safe_name(args["name"], "dataset name")
    rows = load_knowledge(args["path"])
    if name in st.datasets:
        raise ShikhiConfigError(f'dataset "{name}" already exists; choose another name')
    st.datasets[name] = rows
    cols, _ = columns_of(rows)
    st.steps.append(("DATA", f'loaded {len(rows)} rows from "{args["path"]}" as "{name}" (columns: {", ".join(cols)})'))


def do_divide(st: State, args: dict[str, Any]) -> None:
    """Create deterministic shuffled two-way or three-way dataset splits."""
    name = safe_name(args["name"], "dataset name")
    raw_destinations = args["destinations"] if "destinations" in args else [args["left"], args["right"]]
    destinations = [safe_name(item, "dataset name") for item in raw_destinations]
    ratios = args["ratios"] if "ratios" in args else [args["pct"], 100 - args["pct"]]
    seed = args.get("seed", 42)
    rows = _require_dataset(st, name)
    if len(destinations) not in (2, 3) or len(set(destinations)) != len(destinations):
        raise ShikhiConfigError("divide requires two or three unique destination names")
    if name in destinations or any(item in st.datasets for item in destinations):
        raise ShikhiConfigError("source and destination names must be different and destinations unused")
    if len(ratios) != len(destinations) or any(not isinstance(x, int) or x <= 0 for x in ratios) or sum(ratios) != 100:
        raise ShikhiConfigError("split percentages must be positive integers adding to 100")
    if len(rows) < len(destinations):
        raise ShikhiDataError(f"at least {len(destinations)} rows are required for this split")
    parts = data.split_rows(rows, ratios, seed)
    counts = [len(part) for part in parts]
    source_metadata = dict(st.sources.get(name, {"provider": "local"}))
    for destination, part, ratio in zip(destinations, parts, ratios):
        st.datasets[destination] = part
        st.sources[destination] = {**source_metadata, "derived_from": name, "split_name": destination,
                                   "split_ratio": ratio, "seed": seed, "rows": len(part)}
    st.experiment["seed"] = seed
    st.experiment["splits"][name] = dict(zip(destinations, counts))
    if len(destinations) == 2:
        message = f'"{name}" shuffled with seed {seed}: {counts[0]} for training / {counts[1]} for testing'
    else:
        message = f'"{name}" shuffled with seed {seed}: ' + " / ".join(f"{k}={v}" for k, v in zip(destinations, counts))
    st.steps.append(("SPLIT", message))


def do_download(st: State, args: dict[str, Any]) -> None:
    dataset_id = args["dataset"].strip()
    name = safe_name(args["name"], "dataset name")
    split = args.get("split", "train")
    limit = args.get("limit")
    revision = args.get("revision")
    if not dataset_id or "/" not in dataset_id:
        raise ShikhiConfigError('download needs a Hugging Face dataset id such as "org/dataset"')
    if name in st.datasets:
        raise ShikhiConfigError(f'dataset "{name}" already exists; choose a new name')
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ShikhiConfigError("download limit must be a positive integer")
    if st.preview:
        st.steps.append(("DOWNLOAD", f'preview download of "{dataset_id}" split "{split}" as "{name}"'
                         + (f" (limit {limit})" if limit else "")))
        return
    try:
        from datasets import load_dataset, load_dataset_builder
    except ImportError as exc:
        raise ShikhiDependencyError("Hugging Face dataset downloads require the optional datasets package") from exc
    extra = {"revision": revision} if revision else {}
    try:
        builder = load_dataset_builder(dataset_id, **extra)
        dataset = load_dataset(dataset_id, split=split, **extra)
        if limit is not None and len(dataset) > limit:
            dataset = dataset.select(range(limit))
        rows = data.validate_rows([dict(row) for row in dataset], f"{dataset_id}:{split}")
        license_name = getattr(getattr(builder, "info", None), "license", None)
        st.datasets[name] = rows
        st.sources[name] = {"provider": "huggingface", "dataset": dataset_id, "split": split,
                            "revision": revision, "rows": len(rows), "license": license_name}
        st.steps.append(("DOWNLOAD", f'downloaded {len(rows)} rows from "{dataset_id}" split "{split}" as "{name}"'
                         + (f"; reported licence: {license_name}" if license_name
                            else "; licence not reported by dataset metadata; review it manually")))
    except ShikhiError:
        raise
    except Exception as exc:
        raise ShikhiRuntimeError(f'could not download dataset "{dataset_id}" split "{split}": {exc}') from exc


def do_clean(st: State, args: dict[str, Any]) -> None:
    name = safe_name(args["name"], "dataset name")
    rows = _require_dataset(st, name)
    operation = args["operation"]
    before = len(rows)
    rows = data.clean_rows(rows, operation, args.get("limit"))
    st.datasets[name] = rows
    if name in st.sources:
        st.sources[name]["rows"] = len(rows)
    removed = before - len(rows)
    st.experiment["cleaning"].append({"dataset": name, "operation": operation, "removed": removed})
    st.steps.append(("CLEAN", f'"{name}": {operation}; removed {removed}, remaining {len(rows)}'))


def do_report(st: State, args: dict[str, Any]) -> None:
    name = safe_name(args["name"], "dataset name")
    report = dataset_report(_require_dataset(st, name))
    st.experiment["dataset_reports"][name] = report
    st.steps.append(("REPORT", f'"{name}": {json.dumps(report, ensure_ascii=False)}'))


def do_brain(st: State, args: dict[str, Any]) -> None:
    model = args["model"].strip()
    if not model or any(ch.isspace() for ch in model):
        raise ShikhiConfigError("model identifier must be a non-empty single identifier")
    st.model_id = model
    st.steps.append(("BRAIN", f"base model selected: {model}"))


def do_teach(st: State, args: dict[str, Any]) -> None:
    data_name = args["data"]
    if not st.model_id:
        raise ShikhiConfigError('select a base model first with: brain "org/model"')
    if data_name not in st.datasets:
        raise ShikhiConfigError(f'unknown knowledge "{data_name}"')
    if not st.datasets[data_name]:
        raise ShikhiDataError(f'dataset "{data_name}" is empty')
    cfg = teach_config(args)
    # Validate training/validation records before importing ML packages or downloading a model.
    for dataset_name in (data_name, cfg.get("validation")):
        if dataset_name:
            if dataset_name not in st.datasets or not st.datasets[dataset_name]:
                raise ShikhiDataError(f'dataset "{dataset_name}" is missing or empty')
            for row in st.datasets[dataset_name]:
                _training_text(row)
    if cfg.get("validation") == data_name:
        raise ShikhiConfigError("validation dataset must be different from the training dataset")
    st.teach_cfg = cfg
    st.steps.append(("TEACH", f'train {st.model_id} with "{data_name}" for {cfg["epochs"]} epochs '
                              f'({len(st.datasets[data_name])} examples)'))
    if not st.preview:
        training.real_train(st)


def do_quiz(st: State, args: dict[str, Any]) -> None:
    data_name = args["data"]
    if data_name not in st.datasets:
        raise ShikhiConfigError(f'unknown knowledge "{data_name}"')
    if st.preview:
        st.steps.append(("QUIZ", f'preview evaluation of "{data_name}" ({len(st.datasets[data_name])} rows); no model calls'))
        return
    st.eval_results = inference.evaluate_dataset(st, data_name)
    if args.get("report"):
        target = safe_output_path(args["report"], "evaluation report")
        payload = {
            "shikhi_version": VERSION, "base_model": st.model_id, "dataset": data_name,
            "results": st.eval_results,
            "metric_note": "Exact match and whitespace-token F1 are task-dependent text-overlap metrics, "
                           "not semantic quality scores.",
        }
        atomic_write_text(target, json.dumps(payload, ensure_ascii=False, indent=2))
        st.steps.append(("REPORT", f"evaluation report saved to {target}"))
    r = st.eval_results
    st.steps.append(("QUIZ", f'evaluated {r["examples"]} examples; exact match {r["exact_match"]:.3f}; '
                             f'token F1 {r["token_f1"]:.3f}'))


def do_publish(st: State, args: dict[str, Any]) -> None:
    if st.preview:
        st.steps.append(("PUBLISH", f'preview publish to "{args["dir"]}"; no files copied'))
        return
    if not st.adapter_dir or not Path(st.adapter_dir).is_dir():
        raise ShikhiConfigError("there is no trained adapter to publish; run teach successfully first")
    target = safe_output_path(args["dir"], "publish destination")
    try:
        shutil.copytree(st.adapter_dir, target)
        exporting.write_publish_manifest(target, st.model_id)
    except OSError as exc:
        raise ShikhiRuntimeError(f"could not publish adapter: {exc}") from exc
    st.steps.append(("PUBLISH", f'published adapter to "{args["dir"]}" with SHA-256 manifest'))


def do_load(st: State, args: dict[str, Any]) -> None:
    adapter = Path(args["adapter"]).expanduser()
    if st.preview:
        st.steps.append(("LOAD", f'preview loading adapter "{adapter}"'))
        return
    if not adapter.is_dir() or not (adapter / "adapter_config.json").is_file():
        raise ShikhiConfigError(f'invalid PEFT adapter directory: "{adapter}"')
    base_model = args.get("base_model")
    metadata_path = adapter / "shikhi_model.json"
    if not base_model and metadata_path.is_file():
        try:
            base_model = json.loads(metadata_path.read_text(encoding="utf-8")).get("base_model")
        except (OSError, json.JSONDecodeError):
            base_model = None
    if not base_model:
        raise ShikhiConfigError('load needs a base model: load "adapter_dir" base "org/model"')
    st.model_id = base_model
    st.adapter_dir = str(adapter.resolve())
    st.runtime_model = None
    st.runtime_tokenizer = None
    inference._load_runtime(st)
    st.steps.append(("LOAD", f'loaded adapter "{adapter}" with base model {base_model}'))


def do_merge(st: State, args: dict[str, Any]) -> None:
    if st.preview:
        st.steps.append(("MERGE", f'preview merging adapter to "{args["dir"]}"'))
        return
    if not st.adapter_dir or not st.model_id:
        raise ShikhiConfigError("merge requires a trained or loaded adapter; run teach or load first")
    target = safe_output_path(args["dir"], "merge destination")
    merged, tokenizer = exporting.merge_adapter(st, target)
    st.merged_dir = str(target)
    st.runtime_model = merged
    st.runtime_tokenizer = tokenizer
    st.steps.append(("MERGE", f"merged model saved to {target}"))


def do_export(st: State, args: dict[str, Any]) -> None:
    if st.preview:
        st.steps.append(("EXPORT", f'preview GGUF export to "{args["file"]}"'))
        return
    if not st.merged_dir or not Path(st.merged_dir).is_dir():
        raise ShikhiConfigError("GGUF export requires a merged Hugging Face model; run merge first")
    target = exporting.export_gguf(st.merged_dir, args["precision"], args["file"])
    st.exported_file = str(target)
    st.steps.append(("EXPORT", f"GGUF model exported to {target}"))


def do_quantize(st: State, args: dict[str, Any]) -> None:
    if st.preview:
        st.steps.append(("QUANTIZE", f'preview {args["type"]} quantisation to "{args["output"]}"'))
        return
    target, quant_type = exporting.quantize_gguf(args["input"], args["type"], args["output"])
    st.exported_file = str(target)
    st.steps.append(("QUANTIZE", f"{quant_type} GGUF saved to {target}"))


def do_smoke_test(st: State, args: dict[str, Any]) -> None:
    if st.preview:
        st.steps.append(("SMOKE", "preview model smoke test; no model inference"))
        return
    if st.runtime_model is None and not st.adapter_dir:
        raise ShikhiConfigError("smoke_test requires a trained, loaded or merged model")
    answer = inference.generate_answer(st, args.get("prompt", "Reply with the word READY."))
    if not answer.strip():
        raise ShikhiRuntimeError("model smoke test returned an empty answer")
    st.steps.append(("SMOKE", f"model responded successfully: {answer[:160]}"))


def do_lowbit(st: State, args: dict[str, Any]) -> None:
    lowbit.configure_lowbit(st, args)


def do_talk(st: State, args: dict[str, Any]) -> None:
    question = args["text"].strip()
    if not question:
        raise ShikhiConfigError("talk question cannot be empty")
    if st.preview:
        st.steps.append(("TALK", f"preview inference question: {question}; no model calls"))
        return
    # An explicitly configured low-bit backend wins; otherwise use the trained adapter.
    answer = lowbit.lowbit_generate(st, question) if st.lowbit_config else inference.generate_answer(st, question)
    st.steps.append(("TALK", f"question: {question}\nanswer: {answer}"))


def do_show(st: State, args: dict[str, Any]) -> None:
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


def do_help(st: State, args: dict[str, Any]) -> None:
    st.steps.append(("HELP", HELP_TEXT))


def _csv_text(pairs: list[dict[str, str]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["instruction", "output"], lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(pairs)
    return buffer.getvalue()


def do_agent(st: State, args: dict[str, Any]) -> None:
    act = args["act"]
    if act == "provider":
        name = args["provider"]
        if name not in agent.PROVIDERS:
            raise ShikhiConfigError(f'unknown provider "{name}"; built-in: {", ".join(agent.PROVIDERS)}')
        st.agent.update(agent.PROVIDERS[name])
        st.agent["ready"] = True
        st.steps.append(("AGENT", f"helper provider selected: {name}"))
        return
    if act == "make":
        name = safe_name(args["name"], "dataset name")
        count = args["count"]
        if not isinstance(count, int) or not 1 <= count <= 500:
            raise ShikhiConfigError("agent example count must be from 1 to 500")
        if name in st.datasets:
            raise ShikhiConfigError(f'dataset "{name}" already exists')
        if not st.agent["ready"]:
            raise ShikhiConfigError('choose a helper first: agent "pollinations"')
        st.steps.append(("AGENT", f'generate {count} examples about "{args["topic"]}"'))
        if st.preview:
            st.steps.append(("AGENT", "(preview only: no network call)"))
            return
        system = ('Reply only with JSON Lines. Each line must be an object with string '
                  '"instruction" and "output" properties. No markdown.')
        reply = agent.agent_chat(st, system, f"Create {count} accurate question/answer pairs about: {args['topic']}.")
        pairs: list[dict[str, str]] = []
        for line in reply.splitlines():
            try:
                obj = json.loads(line.strip().strip("`"))
            except json.JSONDecodeError:
                continue
            if (isinstance(obj, dict) and isinstance(obj.get("instruction"), str)
                    and isinstance(obj.get("output"), str)
                    and obj["instruction"].strip() and obj["output"].strip()):
                pairs.append({"instruction": obj["instruction"].strip(), "output": obj["output"].strip()})
        if not pairs:
            raise ShikhiRuntimeError("provider returned no valid instruction/output records")
        path = Path(f"{name}.csv")
        if path.exists():
            raise ShikhiConfigError(f'output file "{path}" already exists; refusing to overwrite')
        atomic_write_text(path, _csv_text(pairs), newline="")
        st.datasets[name] = pairs
        st.steps.append(("AGENT", f'created {len(pairs)} examples in "{path}"'))
        return
    if act == "suggest":
        if not st.agent["ready"]:
            raise ShikhiConfigError('choose a helper first: agent "pollinations"')
        if st.preview:
            st.steps.append(("AGENT", "(preview only: no network call)"))
            return
        reply = agent.agent_chat(st, "Write a Shikhi program only.",
                                 f"Create a program for: {st.mission or 'an AI assistant'}")
        path = Path("suggested.ai")
        if path.exists():
            raise ShikhiConfigError("suggested.ai already exists; refusing to overwrite")
        atomic_write_text(path, reply.strip() + "\n")
        st.steps.append(("AGENT", 'draft saved to "suggested.ai"; review before running'))
        return
    raise ShikhiConfigError("invalid agent command")
