.PHONY: install test run plots lint

install:
	pip install -r requirements-offline.txt

test:
	pytest

run:
	python -m doc_agent.cli process dataset/ -o reports/package_report.json

plots:
	python -m doc_agent.cli plots dataset/ -o reports/

lint:
	ruff check src tests
