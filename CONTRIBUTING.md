# Contributing

This is proprietary software (see LICENSE). Contributions are accepted only from people with the maintainer's agreement.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"      # add ,train to work on the training path
```

## Checks (all must pass)

```bash
python -m pytest                       # or: python -m unittest discover -s tests -v
ruff check src tests scripts
mypy                                   # advisory in CI until it has a clean baseline
python scripts/simulate_training.py && python scripts/simulate_lowbit.py
shikhi run examples/test.ai --check && shikhi run examples/test.ai --plan
```

## Rules

- Core modules (`lexer`, `parser`, `data`, `security`, `config`, `state`, `errors`, `commands`, `interpreter`, `cli`) must import only the standard library. ML imports go inside functions.
- Every new statement option needs: a parser entry (so typos are rejected), validation, a bilingual keyword if it is a command, tests, and a line in `docs/LANGUAGE.md` and `CHANGELOG.md`.
- Raise the specific `Shikhi*Error` subclass; never leak a bare traceback to users.
- Anything that writes a file must use `security.safe_output_path` and `security.atomic_write_text`.
- Handlers call collaborators through their module (`inference.generate_answer(...)`) so tests can patch them.
- Do not describe a hardware path as validated until a record exists in `docs/validation-log/`.

## Release

1. Update `src/shikhi/_version.py` and `CHANGELOG.md`.
2. Confirm CI is green on 3.10–3.13 and the live checklist in `docs/VALIDATION.md` reflects reality.
3. Tag `vX.Y.Z`; the release workflow builds the sdist and wheel and attaches them to a GitHub release.
