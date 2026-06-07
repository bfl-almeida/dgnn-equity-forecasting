.PHONY: env test lint fmt smoke benchmark clean nb-clean

env:
	uv sync --all-extras

test:
	uv run pytest -v

lint:
	uv run ruff check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

smoke:
	uv run python scripts/run_experiment.py --edge-builder correlation --epochs 2

benchmark:
	uv run python scripts/benchmark_edges.py --epochs 10

nb-clean:
	uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name "__pycache__" -type d -exec rm -rf {} +
	find . -name "*.pyc" -delete
		Get-ChildItem -Recurse -Filter *.pyc | Remove-Item -Force"
