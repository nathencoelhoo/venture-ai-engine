.PHONY: install lint typecheck test check demo clean

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check .

typecheck:
	mypy

test:
	pytest --cov=src --cov-report=term-missing

check: lint typecheck test

demo:
	venture-ai init-db
	venture-ai simulate-deal --example

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
