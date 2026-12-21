"""Dataset loading, validation, cleaning, splitting and reporting (standard library only)."""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

from .errors import ShikhiConfigError, ShikhiDataError, ShikhiSecurityError
from .security import max_data_bytes, max_rows

Row = dict[str, str]
SUPPORTED_EXTENSIONS = ".csv .tsv .txt .md .json .jsonl"


def columns_of(rows: list[Any]) -> tuple[list[str], bool]:
    if not rows or any(not isinstance(row, dict) for row in rows):
        return [], False
    cols = sorted({key for row in rows for key in row})
    return cols, ({"instruction", "output"}.issubset(cols) or cols == ["text"])


def validate_rows(rows: Any, path: str) -> list[Row]:
    """Normalise parsed records into ``list[dict[str, str]]`` or raise ``ShikhiDataError``."""
    if not isinstance(rows, list) or not rows:
        raise ShikhiDataError(f'"{path}" has no data rows')
    if len(rows) > max_rows():
        raise ShikhiSecurityError(f'"{path}" has {len(rows)} rows, above the limit of {max_rows()} '
                                  "(raise SHIKHI_MAX_ROWS if this is intended)")
    if any(not isinstance(row, dict) for row in rows):
        raise ShikhiDataError(f'"{path}" must contain a list of objects/records')
    cleaned: list[Row] = []
    for number, row in enumerate(rows, 1):
        record: Row = {}
        for key, value in row.items():
            if not isinstance(key, str) or not key.strip():
                raise ShikhiDataError(f'"{path}" row {number} has an invalid column name')
            if value is None:
                value = ""
            elif not isinstance(value, (str, int, float, bool)):
                raise ShikhiDataError(f'"{path}" row {number}, column "{key}" has an unsupported value')
            record[key.strip()] = str(value).strip()
        if not record:
            raise ShikhiDataError(f'"{path}" row {number} is empty')
        cleaned.append(record)
    _, ok = columns_of(cleaned)
    if not ok:
        raise ShikhiDataError(f'"{path}" needs instruction and output columns, or exactly one text column')
    return cleaned


def load_knowledge(path: str) -> list[Row]:
    """Load a local dataset file (.csv .tsv .txt .md .json .jsonl) with size limits."""
    p = Path(path)
    if not p.is_file():
        raise ShikhiDataError(f'file not found: "{path}"')
    ext = p.suffix.lower()
    if ext not in (".csv", ".tsv", ".txt", ".md", ".json", ".jsonl"):
        raise ShikhiDataError(f'unsupported file type "{ext}" (use {SUPPORTED_EXTENSIONS})')
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise ShikhiDataError(f'cannot read "{path}": {exc}') from exc
    if size > max_data_bytes():
        raise ShikhiSecurityError(
            f'"{path}" is {size / 1_048_576:.1f} MB, above the {max_data_bytes() / 1_048_576:.0f} MB limit '
            "(raise SHIKHI_MAX_DATA_MB if this is intended)")
    try:
        if ext in (".csv", ".tsv"):
            with p.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle, delimiter="\t" if ext == ".tsv" else ",")
                if not reader.fieldnames:
                    raise ShikhiDataError(f'"{path}" is missing a header row')
                rows: Any = list(reader)
        elif ext in (".txt", ".md"):
            content = p.read_text(encoding="utf-8")
            rows = [{"text": chunk.strip()} for chunk in re.split(r"\n\s*\n", content) if chunk.strip()]
        elif ext == ".jsonl":
            rows = []
            with p.open(encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ShikhiDataError(f'"{path}" line {number} is not valid JSON: {exc.msg}') from exc
        else:
            with p.open(encoding="utf-8") as handle:
                data = json.load(handle)
            rows = data if isinstance(data, list) else [data]
    except UnicodeError as exc:
        raise ShikhiDataError(f'"{path}" is not valid UTF-8 text') from exc
    except (csv.Error, json.JSONDecodeError, OSError) as exc:
        raise ShikhiDataError(f'cannot read "{path}": {exc}') from exc
    return validate_rows(rows, path)


def fingerprint_rows(rows: list[Any]) -> list[str]:
    return [json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) for row in rows]


def dataset_report(rows: list[Row]) -> dict[str, Any]:
    columns = sorted({key for row in rows for key in row}) if rows else []
    fingerprints = fingerprint_rows(rows)
    return {
        "rows": len(rows), "columns": columns,
        "empty_cells": sum(1 for row in rows for value in row.values() if value is None or not str(value).strip()),
        "duplicates": len(fingerprints) - len(set(fingerprints)),
        "characters": sum(len(str(value)) for row in rows for value in row.values()),
    }


def clean_rows(rows: list[Row], operation: str, limit: int | None = None) -> list[Row]:
    """Pure cleaning operations used by the ``clean`` command."""
    if operation == "remove_empty":
        return [row for row in rows if any(value is not None and str(value).strip() for value in row.values())]
    if operation == "remove_duplicates":
        seen: set[str] = set()
        unique: list[Row] = []
        for row, marker in zip(rows, fingerprint_rows(rows)):
            if marker not in seen:
                seen.add(marker)
                unique.append(row)
        return unique
    if operation == "max_chars":
        if not isinstance(limit, int) or limit < 1:
            raise ShikhiConfigError("max_chars requires a positive integer")
        return [row for row in rows if sum(len(str(value)) for value in row.values()) <= limit]
    raise ShikhiConfigError(f"unsupported cleaning operation: {operation}")


def split_rows(rows: list[Row], ratios: list[int], seed: int) -> list[list[Row]]:
    """Deterministic shuffled split using the largest-remainder method."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    raw_counts = [len(shuffled) * ratio / 100 for ratio in ratios]
    counts = [int(value) for value in raw_counts]
    remainder = len(shuffled) - sum(counts)
    for index in sorted(range(len(counts)), key=lambda i: raw_counts[i] - counts[i], reverse=True)[:remainder]:
        counts[index] += 1
    for index, count in enumerate(counts):
        if count == 0:
            donor = max(range(len(counts)), key=lambda i: counts[i])
            if counts[donor] <= 1:
                raise ShikhiDataError("not enough rows to populate every split")
            counts[donor] -= 1
            counts[index] += 1
    parts, offset = [], 0
    for count in counts:
        parts.append(shuffled[offset:offset + count])
        offset += count
    return parts
