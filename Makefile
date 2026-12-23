.PHONY: setup check lint type test collect

setup:
	uv sync

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

type:
	uv run mypy

test:
	uv run pytest -q

check: lint type test

collect:
	uv run python -m holdingsalpha.crypto.collectors.run --out data/crypto/raw
