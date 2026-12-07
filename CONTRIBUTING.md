# Contributing to SupplyChain-Decision-Platform

Contributions, bug reports, and reproducibility improvements are welcome.

## Development Setup

```bash
git clone https://github.com/MarOuan20004/supply-chain-decision-platform.git
cd supply-chain-decision-platform
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,agent]"
cp .env.example .env
```

## Quality Gates

Before opening a pull request, ensure all static checks, leakage proofs, and tests pass:

```bash
ruff check src/ scripts/ benchmarks/ tests/
ruff format --check src/ scripts/ benchmarks/ tests/
mypy src/
pytest tests/ --ignore=tests/test_smoke_train.py --cov=supply_chain --cov-fail-under=70 -v
pytest tests/test_smoke_train.py -m smoke -v
```

## Architectural Rules

1. **Zero Temporal Leakage:** All new features in `src/supply_chain/data_pipeline.py` must be strictly $\mathcal{F}_t$-measurable and pass `tests/test_no_leakage.py` future mutation tests.
2. **Strict Contracts:** All API and agent schemas use `Pydantic v2` with `ConfigDict(extra="forbid")`.
3. **Non-Bypassable Guardrails:** Changes to `src/supply_chain/agent/orchestrator.py` must preserve deterministic post-generation validation in `DeterministicGuardrailEngine`.
