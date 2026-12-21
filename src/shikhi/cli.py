"""Command-line interface: ``shikhi run program.ai [--plan|--check] [--json]`` and ``shikhi doctor``."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any

from ._version import __version__ as VERSION
from .errors import ShikhiError
from .interpreter import execute, render_text, to_dict

OPTIONAL_PACKAGES = ("torch", "transformers", "peft", "datasets", "accelerate", "bitsandbytes", "llama-cpp-python")


def doctor_report() -> dict[str, Any]:
    """Inspect the environment without importing any heavy ML package."""
    packages: dict[str, str | None] = {}
    for name in OPTIONAL_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    llama_dir, bitnet = os.environ.get("LLAMA_CPP_DIR"), os.environ.get("BITNET_RUNNER")
    return {
        "shikhi": VERSION, "python": platform.python_version(), "platform": platform.platform(),
        "packages": packages,
        "tools": {
            "LLAMA_CPP_DIR": {"set": bool(llama_dir), "valid": bool(llama_dir and Path(llama_dir).is_dir())},
            "BITNET_RUNNER": {"set": bool(bitnet), "valid": bool(bitnet and Path(bitnet).is_file())},
        },
        "training_ready": all(packages[p] for p in ("torch", "transformers", "peft", "datasets")),
    }


def _print_doctor(report: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(f"Shikhi {report['shikhi']} on Python {report['python']} ({report['platform']})")
    for name, version in report["packages"].items():
        print(f"  {name:18s} {version or 'not installed'}")
    for name, info in report["tools"].items():
        state = "ok" if info["valid"] else ("set but invalid" if info["set"] else "not set")
        print(f"  {name:18s} {state}")
    print("training stack: " + ("ready" if report["training_ready"] else
                                'incomplete (pip install "shikhi-lang[train]")'))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shikhi", description=f"Shikhi v{VERSION} — bilingual English/Bangla AI program runner",
        epilog="Examples: shikhi run test.ai | shikhi run test.ai --plan | shikhi run test.ai --check | shikhi doctor")
    parser.add_argument("--version", action="version", version=f"Shikhi {VERSION}")
    parser.add_argument("program", help="path to a .ai program")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="preview without training or network calls")
    group.add_argument("--check", action="store_true", help="syntax check only; no file or model access")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON on stdout (errors on stderr)")
    parser.add_argument("--log-level", default="warning", choices=["debug", "info", "warning", "error"])
    parser.add_argument("--workdir", metavar="DIR", help="run with DIR as the working directory")
    return parser


def _emit_error(exc: ShikhiError, as_json: bool, all_errors: list[ShikhiError] | None = None) -> None:
    if as_json:
        errors = all_errors or [exc]
        print(json.dumps({"ok": False, "errors": [e.to_dict() for e in errors]}, ensure_ascii=False), file=sys.stderr)
    else:
        for e in all_errors or [exc]:
            print(e, file=sys.stderr)


def _main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "doctor":
        _print_doctor(doctor_report(), "--json" in argv[1:])
        return
    # Explicit form `shikhi run program.ai`; the shorter `shikhi program.ai` remains supported.
    if argv and argv[0].lower() == "run":
        argv.pop(0)
    parser = _build_parser()
    args = parser.parse_args(argv)
    program_path = Path(args.program)
    if program_path.suffix.lower() != ".ai":
        parser.error(f'expected a Shikhi .ai program, got "{program_path.name}"')
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(name)s: %(message)s")
    mode = "check" if args.check else "plan" if args.plan else "run"
    try:
        text = program_path.read_text(encoding="utf-8")  # read before any chdir
        if args.workdir:
            os.chdir(args.workdir)
        st = execute(text, dry_run=args.plan, check_only=args.check)
    except ShikhiError as exc:
        _emit_error(exc, args.json, getattr(exc, "all_errors", None))
        parser.exit(exc.exit_code)
    except OSError as exc:
        print(f"cannot read program: {exc}", file=sys.stderr)
        parser.exit(1)
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")
    if args.json:
        print(json.dumps(to_dict(st, mode), ensure_ascii=False))
    elif args.check:
        print("SHIKHI: syntax OK")
    else:
        print(render_text(st))


def main(argv: list[str] | None = None) -> None:
    """Entry point. Closing a downstream pipe (``shikhi ... | head``) is not an error worth a traceback."""
    try:
        _main(argv)
    except BrokenPipeError:
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            pass
        raise SystemExit(1) from None
