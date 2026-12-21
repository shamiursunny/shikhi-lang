"""Trained-adapter inference and exact-match / token-F1 evaluation."""
from __future__ import annotations

import re
from typing import Any

from .errors import ShikhiConfigError, ShikhiDataError, ShikhiDependencyError, ShikhiRuntimeError
from .training import _require_tpu, _require_tpu_transformers_version, has_chat_template


def build_prompt(tokenizer: Any, question: str) -> tuple[str, bool]:
    """Return ``(prompt_text, add_special_tokens)`` matching how the model was trained.

    Models with a chat template were trained on that template, so inference must use the
    same rendering (with the generation prompt). Others use the documented fallback format.
    """
    if has_chat_template(tokenizer):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                               tokenize=False, add_generation_prompt=True)
        if isinstance(prompt, str):
            return prompt, False
    return f"### Instruction:\n{question}\n\n### Response:\n", True


def _load_runtime(st: Any) -> tuple[Any, Any]:
    if st.runtime_model is not None and st.runtime_tokenizer is not None:
        return st.runtime_model, st.runtime_tokenizer
    if not st.model_id or not st.adapter_dir:
        raise ShikhiConfigError("no trained adapter is loaded; run teach successfully first")
    try:
        import torch
        import transformers as transformers_module
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ShikhiDependencyError(
            f"inference dependencies are missing: {exc}; install torch, transformers and peft") from exc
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
        raise ShikhiRuntimeError(f"could not load trained model: {exc}") from exc
    st.runtime_model, st.runtime_tokenizer = model, tokenizer
    return model, tokenizer


def generate_answer(st: Any, question: str, max_new_tokens: int = 256) -> str:
    model, tokenizer = _load_runtime(st)
    try:
        import torch
        prompt, add_special = build_prompt(tokenizer, question)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special)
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
            raise ShikhiRuntimeError("model returned an empty answer")
        return answer
    except ShikhiRuntimeError:
        raise
    except Exception as exc:
        raise ShikhiRuntimeError(f"inference failed: {exc}") from exc


def _normalise_answer(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def _token_f1(reference: Any, prediction: Any) -> float:
    ref, pred = _normalise_answer(reference).split(), _normalise_answer(prediction).split()
    if not ref or not pred:
        return 1.0 if ref == pred else 0.0
    remaining: dict[str, int] = {}
    for token in ref:
        remaining[token] = remaining.get(token, 0) + 1
    overlap = 0
    for token in pred:
        if remaining.get(token, 0):
            overlap += 1
            remaining[token] -= 1
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_dataset(st: Any, data_name: str) -> dict[str, Any]:
    rows = st.datasets[data_name]
    if not rows or any("instruction" not in row or "output" not in row for row in rows):
        raise ShikhiDataError("quiz data must contain non-empty instruction and output columns")
    exact, f1_scores = [], []
    for row in rows:
        predicted = generate_answer(st, row["instruction"])
        reference = row["output"]
        exact.append(_normalise_answer(predicted) == _normalise_answer(reference))
        f1_scores.append(_token_f1(reference, predicted))
    return {"examples": len(rows), "exact_match": sum(exact) / len(exact),
            "token_f1": sum(f1_scores) / len(f1_scores)}
