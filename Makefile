PYTHON ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy
PYTEST ?= .venv/bin/pytest

.PHONY: verify test lint typecheck smoke purge

verify:
	$(RUFF) check src tests scripts
	$(MYPY) src
	$(PYTEST) --cov=src --cov-fail-under=85
	bash scripts/smoke.sh

lint:
	$(RUFF) check src tests scripts
	typecheck:
	$(MYPY) src

test:
	$(PYTEST) --cov=src --cov-fail-under=85

purge:
	$(PYTHON) scripts/purge.py
