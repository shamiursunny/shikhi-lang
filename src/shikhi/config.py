"""Validation of ``teach`` settings (pure Python, no ML imports)."""
from __future__ import annotations

from typing import Any

from .errors import ShikhiConfigError

DEFAULTS: dict[str, Any] = {
    "epochs": 3, "lora": 16, "bits": 4, "device": "auto", "lr": 2e-4, "batch": 2,
    "save_steps": 200, "keep_checkpoints": 3, "resume": "auto", "validation": None,
    "seed": 42, "max_length": 1024, "grad_accum": 1,
}


def _int_in(cfg: dict[str, Any], key: str, low: int, high: int, label: str | None = None) -> None:
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ShikhiConfigError(f"{label or key} must be an integer from {low} to {high}")


def teach_config(args: dict[str, Any]) -> dict[str, Any]:
    """Merge defaults with ``args`` and validate every field; returns a new dict."""
    cfg: dict[str, Any] = {"data": args["data"]}
    for key, default in DEFAULTS.items():
        cfg[key] = args.get(key, default)
    _int_in(cfg, "epochs", 1, 100)
    _int_in(cfg, "lora", 1, 256, "lora rank")
    if cfg["bits"] not in (4, 8, 16, 32):
        raise ShikhiConfigError("bits must be 4, 8, 16 or 32")
    if cfg["device"] not in ("auto", "cpu", "gpu", "tpu"):
        raise ShikhiConfigError("device must be auto, cpu, gpu or tpu")
    if cfg["device"] == "tpu" and cfg["bits"] in (4, 8):
        raise ShikhiConfigError("4-bit and 8-bit TPU training are not enabled; use bits 16 or 32 until a "
                                "TPU-compatible quantisation backend is implemented")
    if isinstance(cfg["lr"], bool) or not isinstance(cfg["lr"], (int, float)) or not 0 < cfg["lr"] <= 1:
        raise ShikhiConfigError("learning rate must be greater than 0 and at most 1")
    _int_in(cfg, "batch", 1, 1024, "batch size")
    _int_in(cfg, "save_steps", 1, 1_000_000)
    _int_in(cfg, "keep_checkpoints", 1, 100)
    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int):
        raise ShikhiConfigError("seed must be an integer")
    _int_in(cfg, "max_length", 8, 131_072)
    _int_in(cfg, "grad_accum", 1, 1024)
    if not isinstance(cfg["resume"], str) or not cfg["resume"].strip():
        raise ShikhiConfigError("resume must be auto, none or a checkpoint path")
    return cfg
