"""Structured, user-facing error types for Shikhi.

Every error carries a stable machine-readable ``code`` and a process
``exit_code`` so that CI systems and wrappers can react without parsing text.
"""
from __future__ import annotations

from typing import Any


class ShikhiError(Exception):
    """Base class for every error Shikhi reports to the user."""

    code = "E_SHIKHI"
    exit_code = 1

    def __init__(self, message: str, *, line: int | None = None, column: int | None = None,
                 source: str | None = None, hint: str | None = None, detail: str | None = None):
        super().__init__(message)
        self.line = line
        self.column = column
        self.source = source
        self.hint = hint
        # ``detail`` is the message without the "line N:" decoration.
        self.detail = detail if detail is not None else message

    def located(self, line: int, source: str) -> ShikhiError:
        """Return an error of the same class decorated with a source location."""
        if self.line is not None:
            return self
        text = f"line {line}: {self.detail}\n   -> {source}"
        if self.column is not None:
            text += "\n   " + " " * (3 + self.column) + "^"
        if self.hint:
            text += f"\n   hint: {self.hint}"
        return type(self)(text, line=line, column=self.column, source=source,
                          hint=self.hint, detail=self.detail)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.detail, "line": self.line,
                "column": self.column, "source": self.source, "hint": self.hint}


class ShikhiSyntaxError(ShikhiError):
    """The program text is not valid Shikhi."""

    code = "E_SYNTAX"
    exit_code = 2


class ShikhiConfigError(ShikhiError):
    """A statement is well-formed but its settings are invalid or unsafe."""

    code = "E_CONFIG"


class ShikhiDataError(ShikhiError):
    """A dataset is missing, malformed, too large or otherwise unusable."""

    code = "E_DATA"


class ShikhiDependencyError(ShikhiError):
    """An optional dependency or external tool required by a command is missing."""

    code = "E_DEPENDENCY"
    exit_code = 3


class ShikhiSecurityError(ShikhiError):
    """A request was refused by a safety rule (path escape, overwrite, oversize)."""

    code = "E_SECURITY"


class ShikhiRuntimeError(ShikhiError):
    """A live operation (training, inference, export, network) failed."""

    code = "E_RUNTIME"
