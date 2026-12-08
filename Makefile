# Development tasks. Needs Python 3.11 (Blender's version) and Blender 4.2+ on PATH.
PYTHON  ?= .venv/bin/python
BLENDER ?= blender
SITE    := $(shell $(PYTHON) -c "import site; print(site.getsitepackages()[0])" 2>/dev/null)
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' flowlab/blender_manifest.toml)

.PHONY: help venv lint format test test-core test-blender coverage clean-coverage build clean

help:  ## Show the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

venv:  ## Create .venv with the development tools
	python3.11 -m venv .venv
	$(PYTHON) -m pip install -q --upgrade pip
	$(PYTHON) -m pip install -q -e ".[dev]"

lint:  ## Static checks (ruff)
	$(PYTHON) -m ruff check flowlab tests examples

format:  ## Sort imports and apply safe fixes
	$(PYTHON) -m ruff check --fix flowlab tests examples

test-core:  ## Core tests (numpy only, no Blender)
	COVERAGE_FILE=.coverage.core $(PYTHON) -m pytest tests/core --cov --cov-report= --cov-fail-under=0 $(ARGS)

test-blender:  ## Add-on tests inside Blender
	COVERAGE_FILE=.coverage.blender FLOWLAB_TEST_SITE=$(SITE) $(BLENDER) -b --factory-startup \
		--python-exit-code 1 --python tests/run_blender.py -- --cov --cov-report= --cov-fail-under=0 $(ARGS)

test: test-core test-blender  ## All tests

coverage: clean-coverage test  ## All tests, then the combined report (fails under 100 %)
	$(PYTHON) -m coverage combine .coverage.core .coverage.blender
	$(PYTHON) -m coverage report

clean-coverage:
	rm -f .coverage .coverage.*

build:  ## Build the installable extension zip into dist/
	mkdir -p dist
	$(BLENDER) --command extension build --source-dir flowlab --output-dir dist

clean: clean-coverage  ## Remove build and test artefacts
	rm -rf dist htmlcov .pytest_cache
	find . -path ./.venv -prune -o -name __pycache__ -type d -prune -exec rm -rf {} +
