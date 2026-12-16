RUN := uv run
WORKERS ?= $(shell $(RUN) python -c "import os; print(max(1, (os.cpu_count() or 2) // 2))")

.PHONY: setup lint format test smoke laptop figures clean

setup:
	uv sync --locked

lint:
	$(RUN) ruff format --check .
	$(RUN) ruff check .
	$(RUN) mypy

format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

test:
	$(RUN) pytest -q -n $(WORKERS)

smoke:
	$(RUN) belief-geometry sweep --profile smoke --workers $(WORKERS)
	$(RUN) belief-geometry explore --profile smoke --output results/explorer-smoke.html

laptop:
	$(RUN) belief-geometry sweep --profile laptop --workers $(WORKERS)
	$(RUN) belief-geometry explore --profile laptop

figures:
	$(RUN) belief-geometry figures --profile laptop
	$(RUN) belief-geometry explore --profile laptop
	$(RUN) belief-geometry readme

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .hypothesis dist
	find src tests -name __pycache__ -type d -prune -exec rm -rf {} +
