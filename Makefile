PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest

.PHONY: help setup train train-save evaluate robustness spatial figure test clean

help:
	@echo "FlareSight v3 Makefile targets:"
	@echo "  make setup       Create .venv and install package + dev dependencies"
	@echo "  make train       Run zero-leakage expanding-window pipeline (h=1 & h=2)"
	@echo "  make train-save  Run pipeline and persist LightGBM fold bundles to models/"
	@echo "  make evaluate    Print verified summary metrics, advisory tiers, and replot"
	@echo "  make robustness  Backtest the recovery shortlist from saved predictions"
	@echo "  make spatial     Run the ESDM One Map join and extra diagnostics (needs raw data)"
	@echo "  make figure      Rebuild the Appendix 3 map (downloads ESDM layers once)"
	@echo "  make test        Run pytest unit tests"
	@echo "  make clean       Remove Python caches"

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,spatial]"

train:
	$(PYTHON) scripts/train.py --config config/config.yaml

train-save:
	$(PYTHON) scripts/train.py --config config/config.yaml --save-models

evaluate:
	$(PYTHON) scripts/evaluate.py --config config/config.yaml --replot

robustness:
	$(PYTHON) scripts/run_robustness_checks.py --config config/config.yaml

spatial:
	$(PYTHON) scripts/run_scenario_b_diagnostics.py

figure:
	$(PYTHON) scripts/generate_revisi9_figure.py

test:
	$(PYTEST) -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
