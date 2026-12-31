.PHONY: setup test sanity kill-test main analyze figures paper

setup:
	uv sync --extra dev

test:
	uv run pytest -q

sanity:
	uv run python scripts/00_sanity.py

kill-test:
	uv run python scripts/01_kill_test.py --config configs/kill_test.json

main:
	uv run python scripts/02_run_main.py --config configs/main_study.json

analyze:
	uv run python scripts/03_analyze.py --config configs/main_study.json

figures:
	uv run python scripts/04_make_figures.py --config configs/main_study.json

paper:
	cd paper && tectonic main.tex
