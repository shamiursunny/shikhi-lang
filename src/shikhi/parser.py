"""Strict parser: turns one Shikhi statement into ``(keyword, args)``.

The accepted syntax is unchanged from earlier releases, but anything the parser does
not understand (a mistyped option, a non-numeric value, stray words) is now a
``ShikhiSyntaxError`` with a column and, where possible, a "did you mean" hint instead
of being silently ignored.
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .errors import ShikhiSyntaxError
from .lexer import Token, join_quoted, strip_comment, sval, tokenize

ALIASES: dict[str, set[str]] = {
    "mission": {"mission", "লক্ষ্য"}, "knowledge": {"knowledge", "তথ্য"},
    "divide": {"divide", "ভাগ"}, "brain": {"brain", "মস্তিষ্ক"},
    "teach": {"teach", "শেখাও"}, "quiz": {"quiz", "পরীক্ষা"},
    "publish": {"publish", "প্রকাশ"}, "talk": {"talk", "কথা"},
    "show": {"show", "দেখাও"}, "help": {"help", "সাহায্য"},
    "agent": {"agent", "সহকারী"}, "lowbit": {"lowbit", "লোবিট"},
    "clean": {"clean", "পরিষ্কার"}, "report": {"report", "প্রতিবেদন"},
    "download": {"download", "ডাউনলোড"}, "load": {"load", "লোড"}, "merge": {"merge", "মার্জ"},
    "export": {"export", "রপ্তানি"}, "quantize": {"quantize", "কোয়ান্টাইজ"},
    "smoke_test": {"smoke_test", "স্মোক_টেস্ট"},
}
WORD_ALIASES: dict[str, set[str]] = {
    "named": {"named", "নাম"}, "with": {"with", "সাথে"},
    "on": {"on", "উপর"}, "to": {"to"}, "into": {"into", "মধ্যে"},
    "epochs": {"epochs", "বার"}, "lora": {"lora"},
    "bits": {"bits", "বিট"}, "for": {"for"},
    "lr": {"lr"}, "batch": {"batch"},
}


def keyword(word: str) -> str | None:
    w = word.lower().strip(",:")
    return next((k for k, v in ALIASES.items() if w in v), None)


def walias(word: str) -> str | None:
    w = word.lower().strip(",:")
    return next((k for k, v in WORD_ALIASES.items() if w in v), None)


def _canon(word: str) -> str:
    return walias(word) or word.lower().strip(",:")


def _col(token: str | None) -> int | None:
    return getattr(token, "col", None)


def _fail(message: str, token: str | None = None, hint: str | None = None) -> ShikhiSyntaxError:
    return ShikhiSyntaxError(message, column=_col(token), hint=hint)


def _suggest(word: str, choices: list[str]) -> str | None:
    match = difflib.get_close_matches(word.lower(), choices, n=1, cutoff=0.6)
    return f'did you mean "{match[0]}"?' if match else None


# ----- value converters ---------------------------------------------------------------

def _as_int(token: str, name: str) -> int:
    try:
        return int(token.strip(","))
    except ValueError:
        raise _fail(f'{name} expects an integer, got "{sval(token)}"', token) from None


def _as_float(token: str, name: str) -> float:
    try:
        return float(token.strip(","))
    except ValueError:
        raise _fail(f'{name} expects a number, got "{sval(token)}"', token) from None


def _as_str(token: str, name: str) -> str:
    return sval(token)


def _as_lower(token: str, name: str) -> str:
    return sval(token).strip(",").lower()


def _parse_options(words: list[str], start: int, spec: dict[str, Callable[[str, str], Any]],
                   kw: str) -> dict[str, Any]:
    """Parse ``name value`` pairs from ``start``; reject anything unknown."""
    out: dict[str, Any] = {}
    i = start
    while i < len(words):
        name = _canon(words[i])
        if name not in spec:
            raise _fail(f'unknown option "{sval(words[i])}" for {kw}', words[i],
                        _suggest(name, sorted(spec)) or f'valid options: {", ".join(sorted(spec))}')
        if i + 1 >= len(words):
            raise _fail(f'option "{name}" needs a value', words[i])
        out[name] = spec[name](words[i + 1], name)
        i += 2
    return out


# ----- per-keyword parsers --------------------------------------------------------------

def _p_mission(words: list[str]) -> dict[str, Any]:
    return {"text": join_quoted(words, 1)}


def _p_knowledge(words: list[str]) -> dict[str, Any]:
    if len(words) < 2:
        raise _fail('knowledge needs: knowledge "file.csv" [named dataset]')
    path = sval(words[1])
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(path).stem).strip("_") or "dataset"
    opts = _parse_options(words, 2, {"named": _as_str}, "knowledge")
    return {"path": path, "name": opts.get("named", name)}


def _p_divide(words: list[str]) -> dict[str, Any]:
    if len(words) < 5:
        raise _fail("divide needs: divide source 80/10/10 into train, valid, test seed 42")
    if walias(words[3]) != "into":
        raise _fail('divide needs the word "into" or "মধ্যে"', words[3])
    parts = words[2].split("/")
    if len(parts) not in (2, 3):
        raise _fail("divide supports two-way or three-way percentage splits", words[2])
    try:
        ratios = [int(p) for p in parts]
    except ValueError:
        raise _fail("split ratios must be integers", words[2]) from None
    if any(p <= 0 for p in ratios) or sum(ratios) != 100:
        raise _fail("split percentages must be positive and add to 100", words[2])
    tail = list(words[4:])
    seed = 42
    lowered = [t.lower() for t in tail]
    if "seed" in lowered:
        idx = lowered.index("seed")
        try:
            seed = int(tail[idx + 1])
        except (IndexError, ValueError):
            raise _fail("seed must be followed by an integer", tail[idx]) from None
        if idx + 2 < len(tail):
            raise _fail("unexpected text after the seed value", tail[idx + 2])
        tail = tail[:idx]
    names = " ".join(tail).split(",")
    if len(names) != len(ratios):
        raise _fail(f"this split requires exactly {len(ratios)} destination names", words[4])
    destinations = [sval(item.strip()) for item in names]
    return {"name": sval(words[1]), "pct": ratios[0], "left": destinations[0],
            "right": destinations[1], "ratios": ratios, "destinations": destinations, "seed": seed}


def _p_brain(words: list[str]) -> dict[str, Any]:
    return {"model": join_quoted(words, 1)}


_TEACH_SPEC: dict[str, Callable[[str, str], Any]] = {
    "epochs": _as_int, "lora": _as_int, "bits": _as_int, "lr": _as_float, "batch": _as_int,
    "device": _as_lower, "validation": _as_str, "resume": _as_str, "save_steps": _as_int,
    "keep_checkpoints": _as_int, "seed": _as_int, "max_length": _as_int, "grad_accum": _as_int,
}


def _p_teach(words: list[str]) -> dict[str, Any]:
    if len(words) < 4 or keyword(words[1]) != "brain" or walias(words[2]) != "with":
        raise _fail("teach needs: teach brain with dataset")
    args: dict[str, Any] = {
        "data": sval(words[3]), "epochs": 3, "lora": 16, "bits": 4, "lr": 2e-4, "batch": 2,
        "device": "auto", "save_steps": 200, "keep_checkpoints": 3, "resume": "auto",
        "validation": None, "seed": 42, "max_length": 1024, "grad_accum": 1,
    }
    seen: set[str] = set()
    i = 4
    while i < len(words):
        word = words[i]
        name = _canon(word)
        if name == "for":                      # filler word: "for 5 epochs"
            i += 1
            continue
        number_first = (i + 1 < len(words) and walias(words[i + 1]) == "epochs"
                        and re.fullmatch(r"\d+,?", word) is not None)
        if number_first:                        # "4 epochs" / "4 বার"
            name, value, step = "epochs", _as_int(word, "epochs"), 2
        elif name in _TEACH_SPEC:
            if i + 1 >= len(words):
                raise _fail(f'option "{name}" needs a value', word)
            value, step = _TEACH_SPEC[name](words[i + 1], name), 2
            if name == "resume" and str(value).lower() in ("auto", "none"):
                value = str(value).lower()
        else:
            raise _fail(f'unknown teach option "{sval(word)}"', word,
                        _suggest(name, sorted(_TEACH_SPEC)) or f'valid options: {", ".join(sorted(_TEACH_SPEC))}')
        if name in seen:
            raise _fail(f'option "{name}" given more than once', word)
        seen.add(name)
        args[name] = value
        i += step
    return args


def _p_load(words: list[str]) -> dict[str, Any]:
    if len(words) < 2:
        raise _fail('load needs: load "adapter_dir" [base "org/model"]')
    opts = _parse_options(words, 2, {"base": _as_str}, "load")
    args: dict[str, Any] = {"adapter": sval(words[1])}
    if "base" in opts:
        args["base_model"] = opts["base"]
    return args


def _skip_brain(words: list[str]) -> int:
    return 2 if len(words) > 1 and keyword(words[1]) == "brain" else 1


def _p_merge(words: list[str]) -> dict[str, Any]:
    opts = _parse_options(words, _skip_brain(words), {"to": _as_str}, "merge")
    return {"dir": opts.get("to", "merged_model")}


def _p_export(words: list[str]) -> dict[str, Any]:
    opts = _parse_options(words, _skip_brain(words),
                          {"format": _as_lower, "precision": _as_lower, "to": _as_str}, "export")
    if opts.get("format") != "gguf" or "to" not in opts:
        raise _fail('export needs: export brain format gguf precision f16 to "model.gguf"')
    return {"format": opts["format"], "precision": opts.get("precision", "f16"), "file": opts["to"]}


def _p_quantize(words: list[str]) -> dict[str, Any]:
    if len(words) != 5 or walias(words[2]) != "to":
        raise _fail('quantize needs: quantize "input.gguf" to q4_k_m "output.gguf"')
    return {"input": sval(words[1]), "type": sval(words[3]), "output": sval(words[4])}


def _p_smoke_test(words: list[str]) -> dict[str, Any]:
    return {"prompt": join_quoted(words, _skip_brain(words)) or "Reply with the word READY."}


def _p_lowbit(words: list[str]) -> dict[str, Any]:
    if len(words) < 7:
        raise _fail('lowbit needs: lowbit "model.gguf" precision 2 backend llamacpp device cpu')
    opts = _parse_options(words, 2, {"precision": _as_lower, "backend": _as_lower, "device": _as_lower}, "lowbit")
    missing = {"precision", "backend", "device"} - opts.keys()
    if missing:
        raise _fail(f'lowbit is missing options: {", ".join(sorted(missing))}')
    return {"model": sval(words[1]), **opts}


def _p_download(words: list[str]) -> dict[str, Any]:
    if len(words) < 2:
        raise _fail('download needs: download "org/dataset" split train named dataset [limit 10000]')
    opts = _parse_options(words, 2, {"split": _as_str, "named": _as_str, "limit": _as_int,
                                     "revision": _as_str}, "download")
    if "named" not in opts:
        raise _fail("download needs a destination name: named dataset")
    args: dict[str, Any] = {"dataset": sval(words[1]), "split": opts.get("split", "train"), "name": opts["named"]}
    if "limit" in opts:
        args["limit"] = opts["limit"]
    if "revision" in opts:
        args["revision"] = opts["revision"]
    return args


_CLEAN_OPS = ("remove_empty", "remove_duplicates", "max_chars")


def _p_clean(words: list[str]) -> dict[str, Any]:
    if len(words) < 3:
        raise _fail("clean needs: clean dataset remove_empty | remove_duplicates | max_chars N")
    op = words[2].lower()
    if op not in _CLEAN_OPS:
        raise _fail("clean operation must be remove_empty, remove_duplicates or max_chars", words[2],
                    _suggest(op, list(_CLEAN_OPS)))
    args: dict[str, Any] = {"name": sval(words[1]), "operation": op}
    expected = 4 if op == "max_chars" else 3
    if len(words) != expected:
        raise _fail(f"clean {op} takes " + ("one integer argument" if op == "max_chars" else "no extra arguments"),
                    words[expected] if len(words) > expected else None)
    if op == "max_chars":
        args["limit"] = _as_int(words[3], "max_chars")
    return args


def _p_report(words: list[str]) -> dict[str, Any]:
    if len(words) != 2:
        raise _fail("report needs exactly one dataset name")
    return {"name": sval(words[1])}


def _p_quiz(words: list[str]) -> dict[str, Any]:
    if len(words) >= 4 and keyword(words[1]) == "brain" and walias(words[2]) == "on":
        data, rest = sval(words[3]), 4
    elif len(words) >= 3 and walias(words[1]) == "on":
        data, rest = sval(words[2]), 3
    else:
        raise _fail("quiz needs: quiz brain on dataset")
    opts = _parse_options(words, rest, {"save": _as_str}, "quiz")
    args: dict[str, Any] = {"data": data}
    if "save" in opts:
        args["report"] = opts["save"]
    return args


def _p_publish(words: list[str]) -> dict[str, Any]:
    if len(words) < 2:
        raise _fail("publish needs a brain argument")
    opts = _parse_options(words, _skip_brain(words), {"to": _as_str}, "publish")
    return {"dir": opts.get("to", "shikhi_output")}


def _p_text(words: list[str]) -> dict[str, Any]:
    return {"text": join_quoted(words, 1)}


def _p_help(words: list[str]) -> dict[str, Any]:
    return {}


def _p_agent(words: list[str]) -> dict[str, Any]:
    if len(words) >= 2 and words[1].startswith('"'):
        return {"act": "provider", "provider": sval(words[1]).lower()}
    if len(words) >= 2 and words[1].lower() == "suggest":
        return {"act": "suggest"}
    if len(words) >= 2 and words[1].lower() == "make":
        usage = 'agent needs: agent make N examples about "topic" named dataset'
        try:
            count = int(words[2])
            if not 1 <= count <= 500 or words[3].lower() != "examples":
                raise ValueError
            opts = _parse_options(words, 4, {"about": _as_str, "named": _as_str}, "agent make")
            if not opts.get("about") or not opts.get("named"):
                raise ValueError
        except (ValueError, IndexError):
            raise _fail(usage) from None
        return {"act": "make", "count": count, "topic": opts["about"], "name": opts["named"]}
    raise _fail('agent needs a quoted provider, "make", or "suggest"')


_PARSERS: dict[str, Callable[[list[str]], dict[str, Any]]] = {
    "mission": _p_mission, "knowledge": _p_knowledge, "divide": _p_divide, "brain": _p_brain,
    "teach": _p_teach, "load": _p_load, "merge": _p_merge, "export": _p_export,
    "quantize": _p_quantize, "smoke_test": _p_smoke_test, "lowbit": _p_lowbit,
    "download": _p_download, "clean": _p_clean, "report": _p_report, "quiz": _p_quiz,
    "publish": _p_publish, "talk": _p_text, "show": _p_text, "help": _p_help, "agent": _p_agent,
}


def parse_statement(line: str) -> tuple[str, dict[str, Any]]:
    """Parse one statement (comments already removed) into ``(keyword, args)``."""
    words = tokenize(line)
    if not words:
        raise ShikhiSyntaxError("empty statement")
    kw = keyword(words[0])
    if kw is None:
        every = sorted({alias for names in ALIASES.values() for alias in names if alias.isascii()})
        raise _fail(f'unknown command "{words[0]}"', words[0], _suggest(words[0], every))
    return kw, _PARSERS[kw](words)


def is_label(line: str) -> bool:
    """A lone ``word:`` line is a section label and is ignored."""
    return len(line.split()) == 1 and line.endswith(":")


def iter_statements(text: str):
    """Yield ``(line_number, raw_line, statement_text)`` for every real statement."""
    for number, raw in enumerate(text.splitlines(), 1):
        line = strip_comment(raw)
        if not line or is_label(line):
            continue
        yield number, raw, line


def collect_syntax_errors(text: str, limit: int = 20) -> list[ShikhiSyntaxError]:
    """Parse the whole program and return every syntax error (up to ``limit``)."""
    errors: list[ShikhiSyntaxError] = []
    for number, raw, line in iter_statements(text):
        try:
            parse_statement(line)
        except ShikhiSyntaxError as exc:
            errors.append(exc.located(number, raw.strip()))  # type: ignore[arg-type]
            if len(errors) >= limit:
                break
    return errors


def validate_program(text: str) -> bool:
    """Parse-only validation: raises the first syntax error, performs no I/O."""
    errors = collect_syntax_errors(text, limit=1)
    if errors:
        raise errors[0]
    return True


__all__ = ["ALIASES", "WORD_ALIASES", "Token", "collect_syntax_errors", "is_label", "iter_statements",
           "keyword", "parse_statement", "validate_program", "walias"]
