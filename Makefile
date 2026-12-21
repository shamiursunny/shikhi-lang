.PHONY: install test lint typecheck sim check build clean

install:
	python -m pip install -e ".[dev]"
test:
	python -m pytest
lint:
	ruff check src tests scripts
typecheck:
	mypy
sim:
	python scripts/simulate_training.py && python scripts/simulate_lowbit.py
check: lint test sim
	shikhi run examples/test.ai --check
build:
	python -m build && twine check dist/*
clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache .coverage *.egg-info src/*.egg-info
