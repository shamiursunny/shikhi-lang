"""Shikhi: a bilingual English/Bangla language for AI data, fine-tuning, evaluation and export workflows.

The core interpreter is standard-library only; ML integrations load lazily on demand.
Names below are re-exported for backward compatibility with the 0.2/0.3 single-file module.
"""
from __future__ import annotations

import shutil  # noqa: F401  (re-exported for backward compatibility)

from ._version import __version__
from .agent import PROVIDERS, agent_chat
from .cli import main
from .commands import (do_agent, do_brain, do_clean, do_divide, do_download, do_export, do_help,
                       do_knowledge, do_load, do_merge, do_mission, do_publish, do_quantize, do_quiz,
                       do_report, do_show, do_smoke_test, do_talk, do_teach)
from .config import teach_config as _teach_config
from .data import columns_of, dataset_report, load_knowledge
from .errors import (ShikhiConfigError, ShikhiDataError, ShikhiDependencyError, ShikhiError,
                     ShikhiRuntimeError, ShikhiSecurityError, ShikhiSyntaxError)
from .inference import evaluate_dataset, generate_answer
from .interpreter import HANDLERS, execute, run
from .lexer import join_quoted, strip_comment, sval, tokenize
from .lowbit import configure_lowbit, lowbit_generate
from .parser import ALIASES, WORD_ALIASES, keyword, parse_statement, validate_program, walias
from .security import safe_name as _safe_name
from .security import safe_output_path as _safe_output_path
from .state import State
from .training import (_experiment_manifest, _find_lora_target_modules, _require_tpu,
                       _require_tpu_transformers_version, _tokenize_supervised_rows, _training_text, real_train)

VERSION = __version__
AUTHOR = "Shamiur Rashid Sunny"

__all__ = ["ALIASES", "AUTHOR", "HANDLERS", "PROVIDERS", "State", "VERSION", "WORD_ALIASES", "ShikhiConfigError",
           "ShikhiDataError", "ShikhiDependencyError", "ShikhiError", "ShikhiRuntimeError", "ShikhiSecurityError",
           "ShikhiSyntaxError", "__version__", "execute", "main", "parse_statement", "run", "validate_program"]
