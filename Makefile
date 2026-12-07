.PHONY: install db-init real-data baselines train check-ready benchmark test lint format clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev,agent]"

db-init:
	$(PYTHON) -m supply_chain.data_pipeline --init-db

real-data:
	$(PYTHON) scripts/prepare_real_retail_dataset.py

baselines:
	$(PYTHON) scripts/run_baselines_mlflow.py

train:
	$(PYTHON) scripts/train_and_register_mlflow.py

check-ready:
	$(PYTHON) -c "from pathlib import Path; from supply_chain.config import settings; from supply_chain.mlflow_loader import load_champion_bundle; assert Path(settings.sqlite_db_path).is_file(), f'Missing DB: {settings.sqlite_db_path}. Run make db-init'; bundle = load_champion_bundle(settings); print('Ready! DB:', settings.sqlite_db_path, 'Champion models:', bundle.versions)"

benchmark:
	$(PYTHON) benchmarks/evaluate_agent_vs_baselines.py

test:
	pytest tests/ -v

lint:
	ruff check src/ scripts/ benchmarks/ tests/
	mypy src/

format:
	ruff format src/ scripts/ benchmarks/ tests/

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov/ catboost_info/
