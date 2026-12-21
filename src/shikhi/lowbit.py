"""Low-bit inference backends: llama.cpp (2-bit GGUF) and BitNet.cpp (1.58-bit ternary)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .errors import ShikhiConfigError, ShikhiDependencyError, ShikhiRuntimeError
from .security import subprocess_timeout, tail


def configure_lowbit(st: Any, args: dict[str, Any]) -> None:
    """Select a local low-bit inference backend; does not download or quantise models."""
    model = Path(args["model"]).expanduser()
    precision = str(args["precision"])
    backend = args["backend"].lower()
    device = args["device"].lower()
    if precision not in ("1.58", "2"):
        raise ShikhiConfigError("lowbit precision must be 1.58 (BitNet ternary) or 2 (2-bit GGUF)")
    if device not in ("cpu", "gpu"):
        raise ShikhiConfigError("lowbit device must be cpu or gpu")
    if backend == "bitnet" and device == "gpu":
        raise ShikhiConfigError("BitNet.cpp GPU selection is not exposed by its documented run_inference.py "
                                "interface; use CPU or a separately validated GPU-enabled runtime")
    expected_backend = "bitnet" if precision == "1.58" else "llamacpp"
    if backend != expected_backend:
        raise ShikhiConfigError(f"{precision}-bit mode requires backend {expected_backend}")
    if not model.is_file():
        raise ShikhiConfigError(f'low-bit model file not found: "{model}"')
    if model.suffix.lower() != ".gguf":
        raise ShikhiConfigError("low-bit inference currently requires a local .gguf model file")
    st.lowbit_config = {"model": str(model.resolve()), "precision": precision,
                        "backend": backend, "device": device}
    st.lowbit_engine = None
    st.runtime_model = None
    st.runtime_tokenizer = None
    st.steps.append(("LOWBIT", f"selected {precision}-bit {backend} inference on {device}; "
                               "model format not independently verified"))


def _llamacpp_engine(st: Any, cfg: dict[str, Any]) -> Any:
    """Create (once per configuration) and cache the llama.cpp engine."""
    if getattr(st, "lowbit_engine", None) is not None:
        return st.lowbit_engine
    try:
        import llama_cpp
        from llama_cpp import Llama
    except ImportError as exc:
        raise ShikhiDependencyError(
            "2-bit inference requires llama-cpp-python; install a CPU or CUDA-enabled build") from exc
    if cfg["device"] == "gpu":
        support = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        if support is None or not support():
            raise ShikhiDependencyError("the installed llama-cpp-python build does not report GPU offload support")
    st.lowbit_engine = Llama(model_path=cfg["model"], n_gpu_layers=(-1 if cfg["device"] == "gpu" else 0),
                             verbose=False)
    return st.lowbit_engine


def lowbit_generate(st: Any, question: str, max_new_tokens: int = 256) -> str:
    """Run low-bit inference.

    1.58-bit means BitNet ternary weights, not literal binary 1-bit weights.
    2-bit requires a model already quantised to a supported 2-bit GGUF format.
    """
    cfg = st.lowbit_config
    if not cfg:
        raise ShikhiConfigError("no low-bit model configured")
    if cfg["backend"] == "llamacpp":
        try:
            engine = _llamacpp_engine(st, cfg)
            result = engine.create_chat_completion(
                messages=[{"role": "user", "content": question}], max_tokens=max_new_tokens, temperature=0.0)
            answer = result["choices"][0]["message"]["content"].strip()
            if not answer:
                raise ShikhiRuntimeError("low-bit model returned an empty answer")
            return answer
        except (ShikhiRuntimeError, ShikhiDependencyError):
            raise
        except Exception as exc:
            raise ShikhiRuntimeError(f"llama.cpp low-bit inference failed: {exc}") from exc

    # BitNet.cpp's official run_inference.py interface; path supplied by the user.
    runner = os.environ.get("BITNET_RUNNER")
    if not runner or not Path(runner).is_file():
        raise ShikhiDependencyError("1.58-bit inference requires BitNet.cpp run_inference.py; "
                                    "set BITNET_RUNNER to its path")
    command = [sys.executable, runner, "-m", cfg["model"], "-p", question,
               "-n", str(max_new_tokens), "-temp", "0.0", "-cnv"]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True,
                                   timeout=min(900, subprocess_timeout()))
        answer = completed.stdout.strip()
        if not answer:
            raise ShikhiRuntimeError("BitNet.cpp returned no answer on stdout")
        return answer
    except ShikhiRuntimeError:
        raise
    except subprocess.CalledProcessError as exc:
        raise ShikhiRuntimeError(f"BitNet.cpp inference failed: {tail(exc.stderr) or exc}") from exc
    except Exception as exc:
        raise ShikhiRuntimeError(f"BitNet.cpp inference failed: {exc}") from exc
