"""Deterministic virtual-GPU test harness for Shikhi's training path.

This is a software simulation. It mocks CUDA and the Hugging Face stack; it
never loads model weights and does not measure real GPU performance or VRAM.
Run: python scripts/simulate_training.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import shikhi  # noqa: E402


class VirtualGPU:
    def __init__(self, name: str, memory_gb: float, bf16: bool = False):
        self.name = name
        self.memory_gb = memory_gb
        self.bf16 = bf16


class FakeModel:
    def named_modules(self):
        return [(f"model.layers.0.self_attn.{name}", object())
                for name in ("q_proj", "k_proj", "v_proj", "o_proj")]

    def save_pretrained(self, path):
        Path(path, "adapter_config.json").write_text("{}", encoding="utf-8")


class FakeTokenizer:
    pad_token = None
    eos_token = "</s>"

    def __call__(self, texts, **kwargs):
        if isinstance(texts, str):
            ids = list(range(1, len(texts.split()) + 1))
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return {"input_ids": [list(range(1, len(text.split()) + 1)) for text in texts],
                "attention_mask": [[1] * len(text.split()) for text in texts]}

    def save_pretrained(self, path):
        Path(path, "tokenizer_config.json").write_text("{}", encoding="utf-8")


class FakeDataset:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(next(iter(self.data.values())))

    @classmethod
    def from_dict(cls, data):
        return cls(data)


class FakeTrainer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return {"train_loss": 0.1}

    def evaluate(self):
        return {"eval_loss": 0.2}


class FakeTrainingArguments:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeBitsAndBytesConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def run_case(label, *, gpu, bits, estimated_model_gb, expect_success):
    """Run Shikhi against a mocked vGPU with a deterministic capacity guard."""
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: gpu is not None,
        is_bf16_supported=lambda: bool(gpu and gpu.bf16),
    )
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.bfloat16 = "bfloat16"

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            if gpu is None and bits != 32:
                raise RuntimeError("No virtual GPU allocated")
            if gpu is not None and estimated_model_gb > gpu.memory_gb:
                raise RuntimeError(
                    f"virtual vGPU out of memory: model estimate {estimated_model_gb} GB "
                    f"> allocated {gpu.memory_gb} GB"
                )
            return FakeModel()

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = FakeAutoModel
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda model_id: FakeTokenizer())
    transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig
    transformers.DataCollatorForLanguageModeling = lambda **kw: ("collator", kw)
    transformers.Trainer = FakeTrainer
    transformers.TrainingArguments = FakeTrainingArguments

    datasets = types.ModuleType("datasets")
    datasets.Dataset = FakeDataset
    peft = types.ModuleType("peft")
    peft.LoraConfig = lambda **kw: types.SimpleNamespace(**kw)
    peft.get_peft_model = lambda model, config: model
    peft.prepare_model_for_kbit_training = lambda model: model

    st = shikhi.State()
    st.model_id = "simulated/test-model"
    st.datasets = {"train": [{"instruction": "Question", "output": "Answer"}],
                    "valid": [{"instruction": "Validation question", "output": "Validation answer"}]}
    st.teach_cfg = {"data": "train", "epochs": 1, "lora": 8,
                    "bits": bits, "lr": 0.0002, "batch": 1, "validation": "valid"}

    with tempfile.TemporaryDirectory() as temp_dir:
        previous_cwd = os.getcwd()
        os.chdir(temp_dir)
        modules = {"torch": fake_torch, "datasets": datasets,
                   "transformers": transformers, "peft": peft}
        try:
            with patch.dict(sys.modules, modules):
                try:
                    shikhi.real_train(st)
                    outcome = "success"
                except shikhi.ShikhiError as exc:
                    if exc.__cause__ is not None:
                        traceback.print_exception(type(exc.__cause__), exc.__cause__, exc.__cause__.__traceback__)
                    outcome = f"failure: {exc}"
            success = outcome == "success"
            if success != expect_success:
                raise AssertionError(f"{label}: expected success={expect_success}, got {outcome}")
            if success and not Path(".shikhi/trained_adapter/adapter_config.json").exists():
                raise AssertionError(f"{label}: adapter artifact was not created")
            if success:
                import json
                metadata = json.loads(Path(".shikhi/trained_adapter/shikhi_model.json").read_text(encoding="utf-8"))
                if metadata.get("validation_metrics", {}).get("perplexity") is None:
                    raise AssertionError(f"{label}: validation perplexity was not recorded")
            print(f"PASS {label}: {outcome}")
        finally:
            os.chdir(previous_cwd)


def main():
    profile = VirtualGPU("VGPU-SIM-8G", memory_gb=8, bf16=True)
    print(f"Virtual GPU profile: {profile.name}, allocated memory={profile.memory_gb} GB, BF16={profile.bf16}")
    print("All model loading, CUDA and memory behaviour below is mocked; no physical GPU is used.\n")

    run_case("vGPU 8 GB / 4-bit fits", gpu=profile, bits=4,
             estimated_model_gb=6, expect_success=True)
    run_case("vGPU 8 GB / 8-bit memory overflow", gpu=profile, bits=8,
             estimated_model_gb=10, expect_success=False)
    run_case("vGPU 8 GB / 16-bit memory overflow", gpu=profile, bits=16,
             estimated_model_gb=12, expect_success=False)
    run_case("CPU-only / 4-bit rejected", gpu=None, bits=4,
             estimated_model_gb=6, expect_success=False)
    run_case("CPU-only / 32-bit training path", gpu=None, bits=32,
             estimated_model_gb=0, expect_success=True)
    print("\nRESULT: 5/5 virtual-GPU scenarios passed.")
    print("LIMIT: This validates Shikhi's mocked control flow, not real CUDA, driver, bitsandbytes, VRAM or throughput compatibility.")


if __name__ == "__main__":
    main()
