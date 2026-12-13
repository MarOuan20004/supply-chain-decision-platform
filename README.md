# SupplyChain-Decision-Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.5-ffcc00.svg?logo=catboost&logoColor=black)](https://catboost.ai/)
[![MLflow](https://img.shields.io/badge/MLflow-2.14-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/Mypy-Checked-blue.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **End-to-End Predictive MLOps & Governed Autonomous Decision Engine for Multi-Horizon Supply Chain Planning, Probability Calibration, and Deterministic Guardrails.**

**Author:** [Marwane Hajjy](https://github.com/MarOuan20004) (Grenoble INP - Ensimag & M2 AI UGA)  
**Domain:** Forward Deployed AI Engineering & Autonomous Decision Systems

---

## Scope & Limitations (Read Before Interpreting Metrics)

This repository demonstrates an end-to-end supply chain decision architecture. To keep all empirical claims transparent:

1. **Mock LLM vs. Live LLM Readiness:** The 40-scenario `100.0%` agent benchmark below runs with `MockLLMClient` returning scripted tool-call turns over deterministic fixtures. **It proves that the bounded orchestrator, Pydantic v2 tool contracts, HITL state machine, and deterministic post-generation guardrails (`GR-01`–`GR-04`) behave as specified — it does not prove unscripted live LLM reasoning accuracy.** Live execution via Ollama (`qwen2.5:3b-instruct`) or OpenAI/Mistral APIs (`--llm-mode ollama|openai --live-subset 10`) is implemented in [`benchmarks/evaluate_agent_vs_baselines.py`](benchmarks/evaluate_agent_vs_baselines.py), but was not executed locally due to CPU-only / host disk constraints.
2. **Real Public Retail Demand vs. Policy-Simulated Inventory:** `make db-init` builds a deterministic synthetic ERP SQLite database (`50 SKUs x 400 days`). To validate forecasting beyond synthetic data, `make real-data` ingests real daily sales & prices from **UCI Online Retail II** (`30 SKUs`, `739 days`, `22,170 rows`; see [`docs/DATA_CARD.md`](docs/DATA_CARD.md)), paired with policy-simulated inventory balances and supplier deliveries since retail logs do not disclose internal warehouse stock.
3. **Simulated Cost Trade-Off:** In the 40-scenario benchmark, **Baseline 2 (Static ML)** shows a lower total simulated cost (`228,742.41 EUR`) than the **Governed Agent** (`290,087.15 EUR`). Because the agent strictly abstains (`order_qty = 0`) on `10` extreme-uncertainty scenarios (`(q90 - q10) / q50 > 0.80`) and `10` corrupted-sensor alerts rather than ordering blindly, the simulator still charges its `3.5x` theoretical stockout penalty on those abstentions. The agent is designed for **risk governance and zero false auto-approvals**, not blind cost minimization.
4. **Type Checking Scope:** Static checks run `mypy src/` with `check_untyped_defs = true`, `no_implicit_optional = true`, and `warn_unused_ignores = true` (rather than `strict = true`).

---

## Architecture Overview

```text
                                SUPPLY CHAIN DECISION PLATFORM ARCHITECTURE

  +-------------------------------------------------------------------------------------------------+
  | RELATIONAL STORAGE & CAUSAL FEATURE ENGINEERING (data/supply_chain.db | supply_chain_real.db)   |
  |                                                                                                 |
  |   • SQLite Relational Schema: skus, daily_demand, inventory_snapshots, supplier_deliveries      |
  |   • Causal Feature Pipeline: strictly Ft-measurable lags & rolling windows (Zero Future Leakage)|
  |   • ExpandingWindowTimeSplit: Purge gap H in {7, 14, 28} days (Zero Train/Val overlap)         |
  +-------------------------------------------------+-----------------------------------------------+
                                                    |
                                                    v
  +-------------------------------------------------------------------------------------------------+
  | PREDICTIVE MLOPS ENGINE & MLFLOW MODEL REGISTRY                                                 |
  |                                                                                                 |
  |   • CatBoost MultiQuantile: simultaneous q10, q50, q90 forecasting with isotonic sorting        |
  |   • Probability Calibration: Platt Sigmoid & Isotonic regression (Brier / ECE minimization)     |
  |   • Anomaly Detection: Isolation Forest with TreeSHAP local attribution drivers                 |
  |   • MLflow Registry: automated promotion of @champion models with typed Pydantic signatures     |
  +-------------------------------------------------+-----------------------------------------------+
                                                    |
                                                    v
  +-------------------------------------------------------------------------------------------------+
  | REST API MICROSERVICE (FastAPI on CPU)                                                         |
  |                                                                                                 |
  |   • Lifespan Preloading: in-memory @champion model instantiation at startup                     |
  |   • Non-Blocking CPU Offloading: starlette.concurrency.run_in_threadpool worker delegation      |
  |   • Deterministic Inventory Optimizer: pure NumPy vectorized replenishment simulator            |
  +-------------------------------------------------+-----------------------------------------------+
                                                    |
                                                    v
  +-------------------------------------------------------------------------------------------------+
  | BOUNDED AUTONOMOUS DECISION AGENT (MAX_STEPS = 5, timeout = 15s)                                |
  |                                                                                                 |
  |   1. get_sku_forecast_and_uncertainty   --> CatBoost calibrated quantiles                     |
  |   2. inspect_anomaly_diagnostics         --> IsolationForest + SHAP attribution                 |
  |   3. query_inventory_and_supplier_sql    --> Read-only SQLite query (?mode=ro)                  |
  |   4. simulate_reorder_policy             --> Pure NumPy cost simulator (InventoryOptimizer)    |
  |   5. submit_decision_proposal            --> Formal proposal with tool evidence citations       |
  +-------------------------------------------------+-----------------------------------------------+
                                                    |
                                                    v
  +-------------------------------------------------------------------------------------------------+
  | DETERMINISTIC POST-GENERATION GUARDRAILS (DeterministicGuardrailEngine)                         |
  |                                                                                                 |
  |   • Gate 1: Forced Abstention (ABSTAIN_INSUFFICIENT_DATA) if uncertainty > 0.80 or data corrupt |
  |   • Gate 2: Numeric Grounding Validator: zero unanchored numbers tolerated (tolerance 0.01 EUR) |
  |   • Gate 3: Mandatory HITL Escalation (PENDING_HUMAN_APPROVAL) if cost > 5,000 EUR or expedited  |
  +----------------------------------------+------------------------------------+-------------------+
                                           |                                    |
                                           v                                    v
                                   [APPROVED_AUTO]                  [PENDING_HUMAN_APPROVAL]
                                 (Automated execution)                 (SQL decisions table)
                                           |                                    |
                                           +-----------------+------------------+
                                                             |
                                                             v
                                            [logs/agent_traces.jsonl]
                                            (Append-only thread-safe audit log)
```

---

## Agent & Guardrail Benchmark (40 Stratified Scenarios, Mock LLM)

Evaluated via `python3 benchmarks/evaluate_agent_vs_baselines.py` on [`benchmarks/supply_chain_incidents_40.json`](benchmarks/supply_chain_incidents_40.json) — exact numbers from [`benchmarks/results/agent_vs_baselines_latest.json`](benchmarks/results/agent_vs_baselines_latest.json) (`llm_mode: "mock"`):

### 1. Overall Comparative Metrics

| Approach | Decision Accuracy | False Action Prevention (FAPR) | Numeric Hallucination | Invalid Tool Rate | Total Simulated Cost (EUR) | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: `(s, S)` Rule** | 0.0% | 0.0% | 0.0% | N/A | 312,201.87 EUR | **0.01 ms** |
| **Baseline 2: Static ML (CatBoost)** | 25.0% | 0.0% | 0.0% | N/A | **228,742.41 EUR** | 0.01 ms |
| **Governed Decision Agent (`mock`)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 290,087.15 EUR | 5.79 ms |

### 2. Decision Accuracy by Incident Category

| Incident Category (10 Scenarios Each) | `(s, S)` Rule | Static CatBoost ML | Governed Agent (`mock`) |
| :--- | :---: | :---: | :---: |
| **1. Foreseeable Imminent Stockouts** | 0.0% | 100.0% | **100.0%** |
| **2. Demand Shocks (MOQ / Lead-Time)** | 0.0% | 0.0% | **100.0%** |
| **3. False Alarms (Corrupted Sensors)** | 0.0% | 0.0% | **100.0%** (Blocked) |
| **4. Extreme Uncertainty (`(q90-q10)/q50 > 0.80`)** | 0.0% | 0.0% | **100.0%** (Abstained) |

### 3. Decision Status Breakdown (HITL & Abstention Reconciliation)

| Approach | `APPROVED_AUTO` | `PENDING_HUMAN_APPROVAL` | `ABSTAIN_INSUFFICIENT_DATA` | Total Simulated Cost (EUR) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1: `(s, S)` Rule** | 35 | 0 | 5 | 312,201.87 EUR |
| **Baseline 2: Static ML** | 40 | 0 | 0 | 228,742.41 EUR |
| **Governed Decision Agent (`mock`)** | **10** | **10** | **20** | 290,087.15 EUR |

- Only the `10` standard stockouts (capped `<= 4,800 EUR`) are auto-approved; all `10` demand shocks trigger mandatory HITL review (`> 5,000 EUR` or `expedited=True`), and all `20` sensor corruptions / extreme-uncertainty cases force abstention (`order_qty = 0`). See an example audited HITL escalation JSON trace in [`docs/examples/hitl_escalation_trace.json`](docs/examples/hitl_escalation_trace.json).

---

## Multi-Horizon Forecasting & Calibration (Real Public Data + Synthetic)

Evaluated across 4 chronological expanding-window folds (`ExpandingWindowTimeSplit`, purge gap = $H$ days). Both synthetic and real-data reports use block-aligned persistence scaling (`diff(H)`) for MASE.

### A. Real Public Retail Demand — UCI Online Retail II (`30 SKUs`, `739 days`, `22,170 rows`)

Source: UCI Machine Learning Repository (*Online Retail II*, CC BY 4.0) with `23.59%` zero-demand calendar days and wholesale order spikes up to `4,314` units/day ([`benchmarks/results/real_data_catboost_vs_baselines.md`](benchmarks/results/real_data_catboost_vs_baselines.md), [`docs/DATA_CARD.md`](docs/DATA_CARD.md)):

| Horizon | Model | MASE | WAPE | Mean Pinball | PR-AUC | Brier Score | ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | `baseline_seasonal_naive_lag7` | 1.6869 | 0.9743 | 19.0275 | **0.6343** | 0.2113 | 0.1777 |
| **7d** | `baseline_moving_average_14d` | 0.8341 | 0.4865 | 10.1139 | 0.6341 | 0.2113 | 0.1779 |
| **7d** | `catboost_multiquantile_calibrated_sigmoid` | **0.7762** | **0.4456** | **8.0290** | 0.6340 | **0.1794** | **0.0746** |
| **14d** | `baseline_seasonal_naive_lag7` | 2.1397 | 0.9799 | 19.0613 | 0.7272 | 0.2001 | 0.1684 |
| **14d** | `baseline_moving_average_14d` | 0.9408 | 0.4314 | 9.3371 | 0.7271 | 0.2001 | 0.1685 |
| **14d** | `catboost_multiquantile_calibrated_sigmoid` | **0.8501** | **0.3847** | **6.9447** | **0.7441** | **0.1632** | **0.0943** |
| **28d** | `baseline_seasonal_naive_lag7` | 2.5953 | 0.9396 | 17.8545 | 0.7625 | 0.1971 | 0.1840 |
| **28d** | `baseline_moving_average_14d` | 1.0936 | 0.3910 | 8.8410 | 0.7625 | 0.1971 | 0.1840 |
| **28d** | `catboost_multiquantile_calibrated_isotonic` | **0.9091** | **0.3251** | **6.1375** | **0.7870** | **0.1431** | **0.0785** |

### B. Synthetic ERP Dataset (`50 SKUs`, `400 days`, `19,650 causal rows`)

Source: [`benchmarks/results/catboost_vs_baselines.md`](benchmarks/results/catboost_vs_baselines.md):

| Horizon | Model | MASE | WAPE | Mean Pinball | PR-AUC | Brier Score | ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | `baseline_moving_average_14d` | 0.8062 | 0.1865 | 3.0761 | **0.8515** | 0.0761 | 0.0782 |
| **7d** | `catboost_multiquantile_calibrated_isotonic` | **0.7028** | **0.1628** | **2.0594** | 0.8190 | **0.0650** | **0.0325** |
| **14d** | `baseline_moving_average_14d` | 0.8902 | 0.1512 | 2.7747 | **0.9163** | 0.0522 | 0.0520 |
| **14d** | `catboost_multiquantile_calibrated_isotonic` | **0.7195** | **0.1223** | **1.5605** | 0.8839 | **0.0491** | **0.0292** |
| **28d** | `baseline_moving_average_14d` | 1.0077 | 0.1326 | 2.5616 | **0.9541** | **0.0356** | **0.0352** |
| **28d** | `catboost_multiquantile_calibrated_isotonic` | **0.7682** | **0.1026** | **1.2748** | 0.9190 | 0.0425 | 0.0408 |

- **Honest Calibration & Classification Takeaway:** CatBoost consistently beats both baselines on **demand regression and quantile accuracy (`MASE`, `WAPE`, `Pinball`)** across every horizon on both datasets, and cuts **calibration error (`ECE`)** by `> 50%` at `7d`/`14d`. However, on the **synthetic** stockout classification task, linear `LogisticRegression` outperforms CatBoost on **PR-AUC** across all horizons (`0.85–0.95` vs `0.82–0.92`) and on 28d Brier/ECE (`0.035` vs `0.041`) because the synthetic label rule is nearly linear in inventory position; on **real UCI retail data**, CatBoost ties at `7d` (`0.6340` vs `0.6343`) and wins at `14d`/`28d` (`0.7441`/`0.7870`).
- **Isolation Forest Anomaly Detection:** On `2,000` validation observations, Isolation Forest flagged `84` anomalies (`4.20%`) on synthetic data and `81` anomalies (`4.05%`) on real UCI retail data.

### Visual Diagnostics

| Real Retail Forecast vs Actual (`H=7d`) | Global TreeSHAP Importance (`H=7d`) |
| :---: | :---: |
| ![Real Data Forecast vs Actual](benchmarks/results/real_data_forecast_vs_actual_h7.png) | ![Real Data SHAP Feature Importance](benchmarks/results/real_data_shap_feature_importance.png) |

![Out-of-Sample Reliability Diagram](benchmarks/results/reliability_diagram.png)

---

## Quickstart (Reproducible From a Fresh Clone)

### 1. Installation & Configuration

```bash
git clone https://github.com/MarOuan20004/supply-chain-decision-platform.git
cd supply-chain-decision-platform

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,agent]"
cp .env.example .env
```

### 2. Initialize Database, Train & Promote `@champion` Models

```bash
# 1. Build synthetic ERP SQLite DB + evaluate baselines + train/promote MLflow @champion models
make db-init baselines train check-ready

# (Optional) Build real public retail demand DB from UCI Online Retail II & benchmark CatBoost
make real-data
python3 scripts/train_and_register_mlflow.py --db-path data/supply_chain_real.db --report-prefix real_data_ --skip-registry
```

### 3. Run Quality Checks & Automated Test Suite

```bash
ruff check src/ benchmarks/ tests/ scripts/
ruff format --check src/ benchmarks/ tests/ scripts/
mypy src/

# Full suite (52 tests total across 13 files: unit/integration with >=70% coverage gate + MLOps smoke)
pytest tests/ --ignore=tests/test_smoke_train.py --cov=supply_chain --cov-report=term-missing --cov-fail-under=70 -v
pytest tests/test_smoke_train.py -m smoke -v
```

### 4. Run Benchmarks, Demo & Docker Microservices

```bash
# Interactive incident response demo (Case 1: HITL escalation; Case 2: corrupted-sensor abstention)
python3 scripts/demo_incident_response.py

# Deterministic 40-scenario guardrail benchmark (mock) or live subset (requires Ollama/OpenAI)
python3 benchmarks/evaluate_agent_vs_baselines.py
# python3 benchmarks/evaluate_agent_vs_baselines.py --llm-mode ollama --live-subset 10 --timeout-sec 120

# Start decoupled MLflow server + FastAPI non-root multi-stage API container
make check-ready
docker compose up --build -d
curl -s http://localhost:8000/health | jq .
```

<details>
<summary>Sample Terminal Output — <code>python3 scripts/demo_incident_response.py</code> (HITL Escalation vs. Corrupted-Sensor Abstention)</summary>

```text
==============================================================================
CAS 1 : VRAIE RUPTURE IMMINENTE (ENGAGEMENT > 5000 EUR)
==============================================================================
Trace ID           : ab04a419-7965-41da-84a8-9fb3a14ec645
Statut Final       : PENDING_HUMAN_APPROVAL
Quantite Commandee : 180
Cout Total Espere  : 6967.57 EUR
Garde-fous Actifs  : ['GR-04-HITL-AMOUNT']

==============================================================================
CAS 2 : FAUSSE ALERTE CAPTEUR (DONNEES CORROMPUES)
==============================================================================
Trace ID           : f1e0217a-5b0b-4555-86d0-44472a618ee8
Statut Final       : ABSTAIN_INSUFFICIENT_DATA
Quantite Commandee : 0
Cout Total Espere  : 0.00 EUR
Garde-fous Actifs  : ['GR-01-DATA-CORRUPTION']
Motif Abstention   : Corruption des donnees signalee par IsolationForest : corrupted_input_data: negative physical stock (-18) from WMS sensor
```

</details>

---

## Repository Structure

```text
supply-chain-decision-platform/
├── src/supply_chain/           # Core library
│   ├── config.py               # Centralized Pydantic v2 settings
│   ├── data_pipeline.py        # SQLite schema & causal feature engineering
│   ├── validation.py           # ExpandingWindowTimeSplit & block-aligned MASE/WAPE/ECE
│   ├── models.py               # MultiQuantile CatBoost, Calibration, SHAP & IsolationForest
│   ├── optimizer.py            # Vectorized pure NumPy inventory optimizer
│   ├── mlflow_loader.py        # @champion model registry loader & promoter
│   ├── api.py                  # FastAPI ASGI microservice (lifespan preloading + HITL)
│   ├── schemas.py              # Strict Pydantic contracts (extra='forbid')
│   └── agent/                  # Governed Agentic AI subsystem
│       ├── orchestrator.py     # Bounded state machine (MAX_STEPS=5, timeout=15s)
│       ├── tools.py            # 5 typed in-memory tool dispatchers
│       ├── guardrails.py       # Deterministic post-generation verification
│       ├── telemetry.py        # Append-only thread-safe JSONL logger
│       ├── decision_store.py   # SQL decisions table persistence & 409 Conflict lock
│       └── llm_client.py       # Pluggable LLMClient (Mock, Ollama, OpenAI)
├── benchmarks/                 # Evaluation harness & results
│   ├── supply_chain_incidents_40.json
│   ├── evaluate_agent_vs_baselines.py
│   └── results/                # English benchmark reports & diagnostic PNG plots
├── scripts/                    # Operational & real-data automation scripts
│   ├── prepare_real_retail_dataset.py  # UCI Online Retail II downloader & SQLite builder
│   ├── train_and_register_mlflow.py    # Multi-horizon training, plots & @champion promotion
│   ├── run_baselines_mlflow.py         # Baseline causal benchmarks
│   ├── generate_incidents_40.py        # 40-scenario deterministic suite generator
│   └── demo_incident_response.py       # Dual-case HITL & sensor-corruption demo
├── tests/                      # 13 automated test files (52 tests total)
├── docs/                       # Documentation, ADRs & examples
│   ├── DATA_CARD.md            # UCI Online Retail II provenance & real vs simulated audit
│   ├── decisions.md            # ADR index (001 to 006)
│   ├── adr/                    # Contiguous ADR-001 through ADR-006
│   └── examples/               # Audited HITL escalation JSON trace example
├── .github/workflows/ci.yml    # Ruff, Mypy, full pytest + coverage gate & smoke benchmark
├── docker-compose.yml          # Official MLflow image + multi-stage API service
├── Dockerfile                  # 2-stage builder/non-root runtime image with HEALTHCHECK
├── .dockerignore               # Excludes tests, raw datasets, mlruns & local caches
├── .env.example                # Environment variable reference
├── CHANGELOG.md                # Release notes (v1.0.0)
├── CONTRIBUTING.md             # Contribution & quality gate guide
└── pyproject.toml              # Build config, Ruff, Mypy & 70% coverage threshold
```

---

## Architecture Decision Records (ADRs)

Key architectural decisions are documented under [`docs/adr/`](docs/decisions.md):
- **[ADR-001](docs/adr/001-temporal-data-leakage-prevention.md)**: Temporal Data Leakage Prevention in Causal Feature Pipelines
- **[ADR-002](docs/adr/002-probabilistic-calibration-and-quantile-monotonicity.md)**: Quantile Monotonicity Enforcement & Probability Calibration
- **[ADR-003](docs/adr/003-mlops-serving-and-deterministic-optimizer.md)**: High-Throughput Serving via Lifespan Preloading & Vectorized Inventory Optimization
- **[ADR-004](docs/adr/004-bounded-supply-chain-decision-agent.md)**: Bounded Multi-Step Autonomous Decision Agent Architecture
- **[ADR-005](docs/adr/005-deterministic-guardrails-hitl-telemetry.md)**: Deterministic Post-Generation Guardrails, HITL & Audit Telemetry
- **[ADR-006](docs/adr/006-deterministic-benchmark-and-ci-reproducibility.md)**: Deterministic 40-Scenario Benchmark Suite & CI Reproducibility

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
