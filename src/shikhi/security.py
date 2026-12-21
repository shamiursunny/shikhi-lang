"""Path, size and file-write safety helpers shared by every command."""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from .errors import ShikhiConfigError, ShikhiSecurityError

_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")

DEFAULT_MAX_DATA_MB = 256.0
DEFAULT_MAX_ROWS = 2_000_000


def safe_name(value: object, what: str = "name") -> str:
    """Validate an identifier used for datasets and similar handles."""
    text = str(value).strip()
    if not _NAME_RE.fullmatch(text):
        raise ShikhiConfigError(f'invalid {what} "{text}": use letters, numbers, "_" or "-"')
    return text


def env_number(name: str, default: float, minimum: float, maximum: float) -> float:
    """Read a bounded numeric environment variable, failing loudly on junk."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ShikhiConfigError(f"environment variable {name} must be a number, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ShikhiConfigError(f"environment variable {name} must be between {minimum:g} and {maximum:g}")
    return value


def max_data_bytes() -> int:
    return int(env_number("SHIKHI_MAX_DATA_MB", DEFAULT_MAX_DATA_MB, 0.001, 1_000_000) * 1024 * 1024)


def max_rows() -> int:
    return int(env_number("SHIKHI_MAX_ROWS", DEFAULT_MAX_ROWS, 1, 1_000_000_000))


def subprocess_timeout() -> int:
    return int(env_number("SHIKHI_SUBPROCESS_TIMEOUT", 7200, 1, 604_800))


def safe_output_path(value: object, what: str = "output") -> Path:
    """Resolve an output path that must be new and stay inside the working directory.

    Absolute paths, ``..`` segments, symlink escapes and overwrites are refused.
    Nothing is created on disk by this function.
    """
    target = Path(str(value)).expanduser()
    if target.is_absolute() or ".." in target.parts or not target.parts:
        raise ShikhiSecurityError(f"{what} must be a relative path without '..'")
    resolved = target.resolve()
    try:
        resolved.relative_to(Path.cwd().resolve())
    except ValueError as exc:
        raise ShikhiSecurityError(f"{what} must remain inside the current project directory") from exc
    if resolved.exists() or target.is_symlink():
        raise ShikhiSecurityError(f'{what} "{target}" already exists; refusing to overwrite')
    return resolved


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8", newline: str | None = None) -> None:
    """Write ``text`` to a brand-new file so readers never see a partial file.

    The data is written to a temporary file in the destination directory and then
    published with ``os.link`` which fails if the destination already exists, so an
    existing file is never overwritten, even under a race.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise ShikhiSecurityError(f'"{path.name}" already exists; refusing to overwrite') from exc
        except OSError:
            # Filesystems without hard links: fall back to an exclusive create.
            with open(path, "x", encoding=encoding, newline=newline) as handle:
                handle.write(text)
    finally:
        tmp.unlink(missing_ok=True)


def tail(text: str | None, limit: int = 1000) -> str:
    """Last ``limit`` characters of captured process output."""
    return (text or "")[-limit:]
