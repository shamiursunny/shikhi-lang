"""Program execution: statement dispatch, error decoration and report rendering."""
from __future__ import annotations

import logging
from typing import Any

from . import commands
from ._version import __version__ as VERSION
from .errors import ShikhiError, ShikhiRuntimeError
from .parser import collect_syntax_errors, iter_statements, parse_statement
from .state import State

log = logging.getLogger("shikhi")

HANDLERS = {
    "mission": commands.do_mission, "knowledge": commands.do_knowledge, "divide": commands.do_divide,
    "download": commands.do_download, "brain": commands.do_brain, "teach": commands.do_teach,
    "quiz": commands.do_quiz, "clean": commands.do_clean, "report": commands.do_report,
    "publish": commands.do_publish, "talk": commands.do_talk, "show": commands.do_show,
    "help": commands.do_help, "agent": commands.do_agent, "lowbit": commands.do_lowbit,
    "load": commands.do_load, "merge": commands.do_merge, "export": commands.do_export,
    "quantize": commands.do_quantize, "smoke_test": commands.do_smoke_test,
}


def execute(text: str, dry_run: bool = False, check_only: bool = False) -> State:
    """Run a program and return its state without printing anything."""
    st = State()
    st.dry_run = dry_run
    st.check_only = check_only
    if check_only:
        errors = collect_syntax_errors(text)
        if errors:
            first = errors[0]
            first.all_errors = errors  # type: ignore[attr-defined]
            raise first
        return st
    for number, raw, line in iter_statements(text):
        source = raw.strip()
        try:
            kw, args = parse_statement(line)
            log.info("line %d: %s", number, kw)
            HANDLERS[kw](st, args)
        except ShikhiError as exc:
            raise exc.located(number, source) from exc
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # defensive: never leak a raw traceback to users
            log.debug("unexpected failure", exc_info=True)
            raise ShikhiRuntimeError(f"command failed ({exc})").located(number, source) from exc
    return st


def render_text(st: State) -> str:
    lines = ["=" * 62, f"SHIKHI v{VERSION}"]
    if st.mission:
        lines.append(f"mission: {st.mission}")
    lines.extend(f"[{kind:8s}] {message}" for kind, message in st.steps)
    if st.dry_run:
        lines.append("\n(plan only: no training or network calls)")
    return "\n".join(lines)


def to_dict(st: State, mode: str) -> dict[str, Any]:
    return {"ok": True, "version": VERSION, "mode": mode, "mission": st.mission,
            "steps": [{"kind": k, "message": m} for k, m in st.steps]}


def run(text: str, dry_run: bool = False, check_only: bool = False) -> State:
    """Execute a program and print the human-readable report (library/legacy entry point)."""
    st = execute(text, dry_run=dry_run, check_only=check_only)
    if check_only:
        print("SHIKHI: syntax OK")
    else:
        print(render_text(st))
    return st
