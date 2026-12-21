"""Model packaging: adapter merge, GGUF conversion, GGUF quantisation, publish manifests."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ._version import __version__
from .errors import ShikhiConfigError, ShikhiDependencyError, ShikhiError, ShikhiRuntimeError
from .security import safe_output_path, subprocess_timeout, tail

GGUF_PRECISIONS = ("f16", "bf16", "f32")
QUANT_TYPES = {"Q2_K", "Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"}
MANIFEST_NAME = "shikhi_publish_manifest.json"


def llama_cpp_dir(purpose: str) -> Path:
    value = os.environ.get("LLAMA_CPP_DIR")
    if not value or not Path(value).is_dir():
        raise ShikhiDependencyError(f"set LLAMA_CPP_DIR to an existing llama.cpp checkout before {purpose}")
    return Path(value)


def run_tool(command: list[str], what: str, output: Path) -> None:
    """Run an external tool without a shell and require a non-empty output file."""
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=subprocess_timeout())
    except subprocess.CalledProcessError as exc:
        raise ShikhiRuntimeError(f"{what} failed: {tail(exc.stderr) or exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ShikhiRuntimeError(f"{what} timed out after {exc.timeout:.0f}s "
                                 "(raise SHIKHI_SUBPROCESS_TIMEOUT if this is expected)") from exc
    except OSError as exc:
        raise ShikhiRuntimeError(f"{what} failed: {exc}") from exc
    if not output.is_file() or output.stat().st_size == 0:
        raise ShikhiRuntimeError(f"{what} finished without producing a non-empty GGUF file")


def merge_adapter(st: Any, target: Path) -> tuple[Any, Any]:
    """Reload the base model in full precision, merge the adapter and save a standalone model."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ShikhiDependencyError("model merging requires torch, transformers and peft") from exc
    try:
        # Training-time 4/8-bit weights are not a reliable merge target across PEFT backends.
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(st.model_id, torch_dtype=dtype, device_map="auto")
        peft_model = PeftModel.from_pretrained(base, st.adapter_dir)
        merge_method = getattr(peft_model, "merge_and_unload", None)
        if not callable(merge_method):
            raise ShikhiConfigError("the loaded PEFT model does not support merge_and_unload for this adapter method")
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
        raise ShikhiRuntimeError(f"model merge failed: {exc}") from exc
    return merged, tokenizer


def export_gguf(merged_dir: str, precision: str, target_arg: str) -> Path:
    precision = precision.lower()
    if precision not in GGUF_PRECISIONS:
        raise ShikhiConfigError("GGUF conversion precision must be f16, bf16 or f32; use quantize for Q formats")
    converter = llama_cpp_dir("GGUF export") / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ShikhiDependencyError(f"llama.cpp converter not found: {converter}")
    if Path(target_arg).suffix.lower() != ".gguf":
        raise ShikhiConfigError("GGUF output filename must end in .gguf")
    target = safe_output_path(target_arg, "GGUF output")
    target.parent.mkdir(parents=True, exist_ok=True)
    run_tool([sys.executable, str(converter), merged_dir, "--outfile", str(target), "--outtype", precision],
             "GGUF conversion", target)
    return target


def quantize_gguf(source_arg: str, quant: str, target_arg: str) -> tuple[Path, str]:
    source = Path(source_arg).expanduser()
    if not source.is_file() or source.suffix.lower() != ".gguf":
        raise ShikhiConfigError("quantize input must be an existing GGUF file")
    quant_type = quant.upper()
    if quant_type not in QUANT_TYPES:
        raise ShikhiConfigError(f"unsupported quantisation type; choose one of {', '.join(sorted(QUANT_TYPES))}")
    root = llama_cpp_dir("quantisation")
    quantizer = next((c for c in (root / "build" / "bin" / "llama-quantize",
                                  root / "build" / "bin" / "llama-quantize.exe") if c.is_file()), None)
    if quantizer is None:
        raise ShikhiDependencyError("llama-quantize executable not found; build llama.cpp first")
    if Path(target_arg).suffix.lower() != ".gguf":
        raise ShikhiConfigError("quantised output filename must end in .gguf")
    target = safe_output_path(target_arg, "quantised output")
    target.parent.mkdir(parents=True, exist_ok=True)
    run_tool([str(quantizer), str(source.resolve()), str(target), quant_type], "GGUF quantisation", target)
    return target, quant_type


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_publish_manifest(target: Path, base_model: str | None) -> dict[str, Any]:
    """Record a SHA-256 for every published file so the artifact can be verified later."""
    files = {str(p.relative_to(target)).replace(os.sep, "/"): sha256_file(p)
             for p in sorted(target.rglob("*")) if p.is_file() and p.name != MANIFEST_NAME}
    manifest = {"shikhi_version": __version__, "base_model": base_model, "files": files}
    (target / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
