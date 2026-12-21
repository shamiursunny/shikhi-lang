"""Mutable interpreter state shared by all commands."""
from __future__ import annotations

from typing import Any


class State:
    """Everything a Shikhi program accumulates while it runs."""

    def __init__(self) -> None:
        self.mission: str | None = None
        self.datasets: dict[str, list[dict[str, str]]] = {}
        self.sources: dict[str, dict[str, Any]] = {}
        self.model_id: str | None = None
        self.teach_cfg: dict[str, Any] | None = None
        self.adapter_dir: str | None = None
        self.runtime_model: Any = None
        self.runtime_tokenizer: Any = None
        self.lowbit_config: dict[str, Any] | None = None
        self.lowbit_engine: Any = None
        self.merged_dir: str | None = None
        self.exported_file: str | None = None
        self.eval_results: dict[str, Any] | None = None
        self.experiment: dict[str, Any] = {"seed": 42, "cleaning": [], "dataset_reports": {}, "splits": {}}
        self.steps: list[tuple[str, str]] = []
        self.vars: dict[str, Any] = {}
        self.dry_run = False
        self.check_only = False
        self.agent: dict[str, Any] = {
            "base_url": "https://text.pollinations.ai/openai",
            "model": "openai", "api_key_env": None, "ready": False,
        }

    @property
    def preview(self) -> bool:
        """True when no side effects (training, network, writes) may happen."""
        return self.dry_run or self.check_only
