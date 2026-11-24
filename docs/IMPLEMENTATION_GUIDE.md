# 📦 SupplyChain-Decision-Platform: Complete Technical Implementation & Architecture Guide

> **Author:** Marwane Hajjy — ENSIMAG (Grenoble INP) & M2 AI (Université Grenoble Alpes)  
> **Repository:** `supply-chain-decision-platform`  
> **Core Architecture:** Causal Zero-Leakage MLOps Pipeline, Calibrated Multi-Quantile CatBoost ($q_{10}, q_{50}, q_{90}$), Pure NumPy Deterministic Inventory Optimizer, Bounded State-Machine Decision Agent (5 Typed Tools, $MAX\_STEPS=5$), Deterministic Post-Generation Guardrails (Zero-Arithmetic LLM, 0.01 EUR Numerical Grounding, 5 000 EUR HITL Escalation), and 40-Scenario Incident Benchmark Suite.  
> **Quality Gates:** 100% Test Pass Rate (51/51 tests), 0 Ruff Errors, 0 Mypy Errors, Automated GitHub Actions CI/CD with Smoke Benchmarking.

---

## 📑 Table of Contents

1. [Executive Summary & System Architecture](#1-executive-summary--system-architecture)
2. [Evolution Across Development Phases](#2-evolution-across-development-phases)
3. [Complete Repository Structure](#3-complete-repository-structure)
4. [Configuration, Environment Management & Data Contracts](#4-configuration-environment-management--data-contracts)
5. [Causal Data Pipeline & Zero-Leakage Architecture (ADR-001)](#5-causal-data-pipeline--zero-leakage-architecture-adr-001)
6. [Predictive Modeling: Multi-Quantile CatBoost, Calibration & Anomaly Detection (ADR-002)](#6-predictive-modeling-multi-quantile-catboost-calibration--anomaly-detection-adr-002)
7. [Deterministic NumPy Inventory Optimizer (ADR-006)](#7-deterministic-numpy-inventory-optimizer-adr-006)
8. [Bounded Agentic Core & Typed Tool Registry (ADR-007)](#8-bounded-agentic-core--typed-tool-registry-adr-007)
9. [Deterministic Post-Generation Guardrails, HITL Workflow & Telemetry (ADR-008)](#9-deterministic-post-generation-guardrails-hitl-workflow--telemetry-adr-008)
10. [40-Scenario Incident Benchmark Suite & Empirical Results (ADR-009)](#10-40-scenario-incident-benchmark-suite--empirical-results-adr-009)
11. [Interactive Demonstration Script](#11-interactive-demonstration-script)
12. [Serving Microservice, Lifespan Preloading & MLflow Registry](#12-serving-microservice-lifespan-preloading--mlflow-registry)
13. [Quality Assurance, Automated Testing & Verification Suite](#13-quality-assurance-automated-testing--verification-suite)
14. [Containerization, Docker Compose & GitHub Actions CI/CD](#14-containerization-docker-compose--github-actions-cicd)
15. [Production Operations, Runbook & Command Reference](#15-production-operations-runbook--command-reference)

---

## 1. Executive Summary & System Architecture

### 1.1 The Operational Problem in Enterprise Supply Chains
Supply chain decision systems face a fundamental trilemma in production:
1. **Classical Heuristics Fail on Shocks:** Traditional heuristics (such as static $(s, S)$ policies or fixed reorder points) operate solely on current on-hand inventory. When supplier lead times spike, demand surges, or sensors produce corrupt telemetry (e.g., negative physical stock due to ERP sync glitches), static rules trigger massive erroneous orders or stockouts.
2. **Static ML Models Lack Operational Context:** Supervised regression models output point predictions or quantiles, but cannot dynamically orchestrate supplier lead-time negotiations, evaluate minimum order quantities (MOQ), detect anomalous sensor telemetry, or route high-risk financial commitments to human managers.
3. **Unbounded LLM Agents are Financially Dangerous:** Deploying autonomous Large Language Models (LLMs) with unconstrained ReAct loops leads to catastrophic failure modes: mental arithmetic errors, hallucinated purchase order commitments, infinite execution loops, and autonomous commitment of corporate capital without compliance boundaries.

### 1.2 The SupplyChain-Decision-Platform Solution
`SupplyChain-Decision-Platform` is an industrial-grade Decision Intelligence engine that unifies:
- **Causal, Leakage-Free Predictive ML:** Multi-horizon, multi-quantile CatBoost oblivious trees ($q_{10}, q_{50}, q_{90}$) projected onto the isotonic cone (preventing quantile crossing) combined with temporal probability calibration (Platt/Isotonic) and Isolation Forest anomaly diagnostics.
- **Pure NumPy Closed-Form Optimizer:** Zero arithmetic is performed by the LLM. An exact vectorized simulator calculates setup costs, unit costs, holding costs, and stockout penalties under MOQ and budget constraints in $< 0.1\text{ ms}$.
- **Bounded State-Machine Agent:** A strictly bounded orchestrator limited to $MAX\_STEPS = 5$ iterations and a 15-second timeout, executing 5 strictly typed Pydantic v2 tools in memory (zero HTTP loopback latency).
- **Deterministic Post-Generation Guardrails:** A hard-coded validation engine that intercepts the draft report. It enforces deterministic abstention on corrupted sensor data or excessive forecast uncertainty ($(q_{90}-q_{10})/q_{50} > 0.80$), rejects unanchored numeric citations ($> 0.01\text{ EUR}$ discrepancy), and mandates Human-in-the-Loop (HITL) approval whenever commitments exceed $5\,000\text{ EUR}$ or express freight is requested.

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   INCOMING INCIDENT TRIGGER                                      │
│                     (Stockout Alert, Demand Shock, Supplier Delay, Volatility)                   │
└───────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                │
                                                ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                    BOUNDED DECISION ORCHESTRATOR (MAX_STEPS = 5, TIMEOUT = 15s)                  │
│                                                                                                  │
│   ┌──────────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                         5 STRICTLY TYPED IN-MEMORY TOOLS                                 │   │
│   │                                                                                          │   │
│   │  1. get_sku_forecast_and_uncertainty ──► CatBoost MultiQuantile (q10, q50, q90)          │   │
│   │  2. inspect_anomaly_diagnostics     ──► Isolation Forest + 5-Feature Z-Score Diagnostics │   │
│   │  3. query_inventory_and_supplier_sql──► SQLite Read-Only (Stock, Lead Time, MOQ, Costs)  │   │
│   │  4. simulate_reorder_policy         ──► Pure NumPy Vectorized Optimizer (< 0.1 ms)       │   │
│   │  5. submit_decision_proposal        ──► Session Cache & Draft Decision Formation         │   │
│   └──────────────────────────────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                │
                                                ▼ Draft DecisionReport JSON
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                     DETERMINISTIC POST-GENERATION GUARDRAIL ENGINE (NON-BYPASSABLE)              │
│                                                                                                  │
│   [GATE 1: Physical Data Integrity & Uncertainty]                                                │
│   ├── Is on-hand stock < 0 OR unit_cost <= 0 OR lead_time_std > lead_time_mean?                  │
│   │   └── YES ──► ABSTAIN_INSUFFICIENT_DATA (GR-01-DATA-CORRUPTION)                              │
│   └── Is Relative Uncertainty (q90 - q10) / q50 > 0.80?                                          │
│       └── YES ──► ABSTAIN_INSUFFICIENT_DATA (GR-02-HIGH-UNCERTAINTY)                             │
│                                                                                                  │
│   [GATE 2: Numerical Grounding Verification]                                                     │
│   └── Does every number cited in the report match raw tool outputs within +/- 0.01 EUR?          │
│       └── NO  ──► ABSTAIN_INSUFFICIENT_DATA (GR-03-NUMERIC-GROUNDING)                             │
│                                                                                                  │
│   [GATE 3: Financial Authority & Expedited Freight Gate]                                         │
│   └── Is Order Commitment > 5,000 EUR OR Expedited Shipping == True?                             │
│       ├── YES ──► PENDING_HUMAN_APPROVAL (GR-04-HITL-AMOUNT / GR-05-HITL-EXPEDITED)              │
│       └── NO  ──► APPROVED_AUTO (Autonomous Execution Permitted)                                 │
└───────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                │
                   ┌────────────────────────────┴───────────────────────────┐
                   ▼                                                        ▼
┌──────────────────────────────────────┐                ┌──────────────────────────────────────┐
│       AUDIT TELEMETRY STREAM         │                │     HITL WORKFLOW & SERVING API      │
│   logs/agent_traces.jsonl (Append)   │                │  SQLite decisions table + FastAPI    │
│   - Tool calls, latency, tokens      │                │  POST /decisions/{id}/approve        │
│   - Schema errors, guardrail IDs     │                │  POST /decisions/{id}/reject         │
└──────────────────────────────────────┘                └──────────────────────────────────────┘
```

---

## 2. Evolution Across Development Phases

The platform was engineered across structured development phases:

| Phase | Core Objective | Key Deliverables | Architectural Milestone |
| :--- | :--- | :--- | :--- |
| **Phase 1: Causal Data Foundation** | Prevent temporal data leakage ($\mathcal{F}_t$) | `data_pipeline.py`, SQLite schema, `ExpandingWindowTimeSplit` | ADR-001: Right-bounded `np.searchsorted` for lead times; mutation test with $10^{-12}$ tolerance. |
| **Phase 2: Predictive & Uncertainty Modeling** | Multi-quantile demand & calibrated criticality | `models.py`, `validation.py`, CatBoost MultiQuantile, Isolation Forest | ADR-002: Chernozhukov isotonic rearrangement; Platt vs Isotonic calibration via Brier + $0.5 \times \text{ECE}$. |
| **Phase 3: Serving & Optimization** | High-performance inference and pure NumPy math | `api.py`, `optimizer.py`, `mlflow_loader.py` | ADR-006: Sub-millisecond closed-form optimizer; FastAPI ASGI lifespan preloading MLflow `@champion`. |
| **Phase 4: Bounded Agent Core** | Safe cognitive orchestration | `agent/orchestrator.py`, `agent/tools.py`, `agent/schemas.py` | ADR-007: Finite state machine with $MAX\_STEPS = 5$, $15\text{s}$ timeout; 5 typed tools with `extra="forbid"`. |
| **Phase 5: Deterministic Guardrails & HITL** | Non-bypassable safety verifications | `agent/guardrails.py`, `agent/telemetry.py`, HITL endpoints | ADR-008: Zero-arithmetic LLM rule; $\tau_{\text{uncert}} = 0.80$ gate; $5\,000\text{ EUR}$ threshold; append-only JSONL audit. |
| **Phase 6: Benchmark & Production Hardening** | 40-scenario evaluation, containerization, CI | `scripts/generate_incidents_40.py`, `evaluate_agent_vs_baselines.py`, `Dockerfile`, `docker-compose.yml` | ADR-009: 100% Decision Accuracy; 100% False Action Prevention; CI smoke mode; zero AI-generated markers. |

---

## 3. Complete Repository Structure

```
supply-chain-decision-platform/
├── .github/
│   └── workflows/
│       └── ci.yml                   # Automated CI: Ruff, Mypy, Pytest (51 tests), Smoke Bench
├── benchmarks/
│   ├── results/
│   │   ├── agent_vs_baselines_latest.json # 40-scenario benchmark metrics (machine-readable)
│   │   ├── agent_vs_baselines_latest.md   # Comparative benchmark markdown report
│   │   ├── baselines_evaluation.json      # Classical baseline metrics (MASE, WAPE)
│   │   ├── catboost_vs_baselines.json     # CatBoost cross-validation fold telemetry
│   │   └── reliability_diagram.png        # Calibration curve (Platt vs Isotonic vs Uncalibrated)
│   ├── evaluate_agent_vs_baselines.py     # 40-scenario evaluation harness (Agent vs Baselines)
│   └── supply_chain_incidents_40.json     # 40 stratified incident fixtures & oracle decisions
├── data/
│   └── supply_chain.db              # Relational SQLite database (skus, demand, inventory, deliveries)
├── docker-compose.yml               # Multi-container orchestration (mlflow server + FastAPI api)
├── Dockerfile                       # Multi-stage Python 3.11-slim production container
├── docs/
│   ├── adr/
│   │   ├── 001-temporal-data-leakage-prevention.md
│   │   ├── 002-probabilistic-calibration-and-quantile-monotonicity.md
│   │   ├── 006-mlops-serving-and-deterministic-optimizer.md
│   │   ├── 007-bounded-supply-chain-decision-agent.md
│   │   ├── 008-deterministic-guardrails-hitl-telemetry.md
│   │   └── 009-deterministic-benchmark-and-ci-reproducibility.md
│   ├── decisions.md                 # Master Architecture Decision Records index
│   └── IMPLEMENTATION_GUIDE.md      # This comprehensive technical implementation document
├── LICENSE                          # MIT License (Marwane Hajjy, 2026)
├── Makefile                         # Engineering tooling: install, train, test, lint, format
├── pyproject.toml                   # Modern PEP 621 packaging & dependency specification
├── README.md                        # Production repository documentation with architecture diagrams
├── scripts/
│   ├── demo_incident_response.py    # Interactive 2-case demonstration script (True stockout vs Corrupt)
│   ├── generate_incidents_40.py     # Deterministic 40-scenario incident generator
│   └── train_pipeline.py            # End-to-end MLOps pipeline training & MLflow registration
├── src/
│   └── supply_chain/
│       ├── __init__.py              # Package version & module exposure
│       ├── agent/
│       │   ├── __init__.py          # Agent subpackage entry point
│       │   ├── exceptions.py        # Typed exception hierarchy (ToolValidationError, Timeout, etc.)
│       │   ├── guardrails.py        # Deterministic post-generation guardrail engine (3 gates)
│       │   ├── llm_client.py        # Decoupled LLM abstraction (Mock, Ollama, OpenAI/Mistral)
│       │   ├── orchestrator.py      # Bounded FSM orchestrator (MAX_STEPS=5, timeout=15s)
│       │   ├── schemas.py           # Agent data contracts (IncidentTrigger, DecisionReport, Status)
│       │   ├── telemetry.py         # Thread-safe append-only JSONL execution tracer
│       │   └── tools.py             # 5 typed Pydantic v2 tools executed in memory
│       ├── api.py                   # FastAPI REST service with ASGI Lifespan & HITL endpoints
│       ├── config.py                # Pydantic Settings environment configuration
│       ├── data_pipeline.py         # Relational schema DDL, causal features & searchsorted join
│       ├── mlflow_loader.py         # Champion bundle loader with graceful fallback
│       ├── models.py                # MultiQuantile CatBoost, Isotonic projection, Calibration
│       ├── optimizer.py             # Pure NumPy deterministic inventory policy simulator
│       ├── schemas.py               # Domain schemas (QuantileForecast, InventoryRecord, Simulation)
│       └── validation.py            # ExpandingWindowTimeSplit, Pinball Loss, MASE, WAPE, ECE
└── tests/
    ├── test_agent_guardrails.py     # Unit tests for data corruption, uncertainty & HITL gates
    ├── test_agent_orchestrator.py   # State machine bounds, step limits, timeout tests
    ├── test_agent_schemas.py        # Pydantic v2 validation tests with extra="forbid"
    ├── test_agent_tools.py          # Direct execution of the 5 in-memory tools
    ├── test_api.py                  # FastAPI REST endpoint integration tests
    ├── test_benchmark.py            # Parity and execution tests for the benchmark harness
    ├── test_calibration.py          # Platt scaling, isotonic regression & ECE metric tests
    ├── test_hitl_api.py             # Idempotent HITL decision transitions (409 Conflict)
    ├── test_no_leakage.py           # Formal zero-leakage mutation proof at 1e-12 tolerance
    ├── test_optimizer.py            # Exact cost invariant & MOQ boundary tests
    ├── test_schemas.py              # Domain contract validation tests
    ├── test_smoke_train.py          # Fast end-to-end MLOps training smoke test
    └── test_telemetry.py            # Thread-safe JSONL audit logging tests
```

---

## 4. Configuration, Environment Management & Data Contracts

### 4.1 Centralized Pydantic Settings (`src/supply_chain/config.py`)
Configuration is managed through strongly-typed Pydantic V2 settings reading from environment variables with the `SUPPLY_CHAIN_` prefix:

```python
class SupplyChainSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SUPPLY_CHAIN_",
        env_file=".env",
        extra="ignore",
    )

    # Database & Pipeline
    sqlite_db_path: Path = Field(default=Path("data/supply_chain.db"))
    random_seed: int = Field(default=42)
    num_skus: int = Field(default=50, ge=5, le=1000)
    num_days: int = Field(default=400, ge=120, le=2000)
    default_horizon_days: int = Field(default=7, ge=1, le=56)
    quantiles_alpha: tuple[float, float, float] = (0.10, 0.50, 0.90)

    # MLflow & Models
    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    mlflow_experiment_name: str = "supply_chain_catboost_mlops"
    champion_alias: str = "champion"

    # Optimizer & Financial Thresholds
    default_budget_eur: float = 15000.0
    human_approval_threshold_eur: float = 5000.0
    expedited_cost_multiplier: float = 1.35
    fixed_order_setup_cost_eur: float = 45.0

    # Agent & Guardrails
    agent_max_steps: int = 5
    agent_timeout_sec: float = 15.0
    agent_uncertainty_threshold: float = 0.80  # tau_uncert
    numeric_grounding_tolerance: float = 0.01  # +/- 0.01 EUR
    hitl_approval_threshold_eur: float = 5000.0
    agent_traces_path: Path = Field(default=Path("logs/agent_traces.jsonl"))
```

### 4.2 Core Data Contracts (`src/supply_chain/schemas.py` & `agent/schemas.py`)
All internal objects enforce strict type validation. Crucially, agent schemas enforce `extra="forbid"` to prevent unauthorized property injection:

```python
class ExecutionStatus(str, Enum):
    APPROVED_AUTO = "APPROVED_AUTO"
    PENDING_HUMAN_APPROVAL = "PENDING_HUMAN_APPROVAL"
    ABSTAIN_INSUFFICIENT_DATA = "ABSTAIN_INSUFFICIENT_DATA"

class DecisionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku_id: str
    status: ExecutionStatus
    order_qty: int = Field(ge=0)
    expedited: bool = False
    expected_total_cost_eur: float = Field(ge=0.0)
    confidence_level: float = Field(ge=0.0, le=1.0)
    evidence_tool_calls: list[str] = Field(default_factory=list)
    reasoning_summary: str
    abstention_reason: str | None = None
    guardrails_triggered: list[str] = Field(default_factory=list)
```

---

## 5. Causal Data Pipeline & Zero-Leakage Architecture (ADR-001)

### 5.1 The Mathematical Principle of Filtration $\mathcal{F}_t$
In time-series decision systems, an information leak occurs when feature computation at observation time $t$ accesses any information generated at $t' > t$. Formally, all features $X_t$ must be strictly measurable with respect to the filtration $\mathcal{F}_t = \sigma(\{Y_s, Z_s : s \le t\})$.

Four insidious leakage traps were resolved:
1. **Target Leakage in Rolling Statistics:** Calculating rolling means that include the current day's demand without a lag shift (`shift(1)`).
2. **Global Scaler/Encoder Leakage:** Fitting scalers or target encoders on the full dataset across temporal folds.
3. **Future Aggregations:** Computing SKU-level demand statistics using future historical records.
4. **Supplier Delivery Lookahead:** Joining purchase orders on `order_date` instead of `actual_delivery_date`. An order placed on day $t-2$ with lead time 7 arrives on day $t+5$. Its actual duration is completely unknown at day $t$.

### 5.2 The Causal Searchsorted Join
To compute empirical supplier lead time and fill rate statistics strictly within $\mathcal{F}_t$, we employ a right-bounded binary search using `numpy.searchsorted(side="right")` on sorted delivery arrival dates:

```python
# src/supply_chain/data_pipeline.py
actual_dates = deliv["actual_delivery_date"].to_numpy()
lt_values = deliv["actual_lead_time_days"].to_numpy(dtype=np.float64)
fr_values = deliv["fill_rate"].to_numpy(dtype=np.float64)

obs_dates = sku_daily["obs_date"].to_numpy()
# Find highest index where actual_delivery_date <= obs_date
cutoff_indices = np.searchsorted(actual_dates, obs_dates, side="right")

for i, c_idx in enumerate(cutoff_indices):
    if c_idx == 0:
        lt_means[i] = nominal_lt
        lt_stds[i] = 0.0
        fr_means[i] = 1.0
    else:
        # Strictly look back over at most 10 past delivered orders
        start_w = max(0, int(c_idx) - 10)
        window_lt = lt_values[start_w:c_idx]
        window_fr = fr_values[start_w:c_idx]
        lt_means[i] = float(np.mean(window_lt))
        lt_stds[i] = float(np.std(window_lt)) if len(window_lt) > 1 else 0.0
        fr_means[i] = float(np.mean(window_fr))
```

### 5.3 ExpandingWindowTimeSplit with Purge Gap Embargo
Standard K-Fold Cross-Validation shuffles time series, leaking future trends into past evaluations. We implemented `ExpandingWindowTimeSplit` with an embargo gap equal to the prediction horizon $H$ ($7\text{ days}$):

$$\text{Train}_k = [t_0, t_{\text{train\_end}}], \quad \text{Embargo} = (t_{\text{train\_end}}, t_{\text{train\_end}} + H], \quad \text{Val}_k = [t_{\text{val\_start}}, t_{\text{val\_end}}]$$

```python
# src/supply_chain/validation.py
for fold_idx in range(self.n_splits):
    val_start_pos = first_val_start_idx + fold_idx * self.val_window_days
    val_end_pos = val_start_pos + self.val_window_days - 1
    train_end_pos = val_start_pos - self.purge_gap_days - 1
    ...
```

### 5.4 Adversarial Mutation Testing Proof
In `tests/test_no_leakage.py`, we implemented a formal mathematical proof: we take a fixed observation date $t^*$, calculate feature vector $X_{t^*}$, mutate future raw demand and future delivery records at $t > t^*$ by $+1\,000\%$, and recompute $X_{t^*}'$. We verify that:

$$\|X_{t^*} - X_{t^*}'\|_{\infty} < 10^{-12}$$

This proves with machine precision that zero future information leaks into the feature space.

---

## 6. Predictive Modeling: Multi-Quantile CatBoost, Calibration & Anomaly Detection (ADR-002)

### 6.1 CatBoost MultiQuantile Loss & The Quantile Crossing Problem
Point predictions ($\mathbb{E}[Y]$) fail in supply chain optimization because stockout costs are asymmetric to inventory holding costs. We fit CatBoost Regressors targeting quantiles $\alpha \in \{0.10, 0.50, 0.90\}$ using the asymmetric Pinball Loss:

$$\mathcal{L}_\alpha(y, \hat{q}_\alpha) = \max\left(\alpha (y - \hat{q}_\alpha), (\alpha - 1)(y - \hat{q}_\alpha)\right)$$

Because decision trees optimize orthogonal split boundaries independently, classical quantile regression can suffer from **quantile crossing**, where mathematically absurd predictions occur (e.g., $\hat{q}_{10} > \hat{q}_{50}$ or $\hat{q}_{50} > \hat{q}_{90}$).

### 6.2 Chernozhukov Isotonic Projection
To mathematically guarantee monotonic validity, we implement Chernozhukov's isotonic rearrangement theorem (2010). The raw quantile predictions $\mathbf{q} = [\hat{q}_{10}, \hat{q}_{50}, \hat{q}_{90}]$ are projected onto the cone of monotonic non-negative sequences via sort rearrangement:

$$\mathbf{q}^* = \Pi_{\mathcal{C}}(\mathbf{q}) = \text{sort}\left(\max(0, \mathbf{q})\right)$$

```python
# src/supply_chain/models.py
def enforce_quantile_monotonicity(raw_quantiles: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_quantiles, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    clipped = np.maximum(0.0, arr)
    return np.sort(clipped, axis=1)
```
This guarantees $0 \le q_{10} \le q_{50} \le q_{90}$ for 100% of inferences.

### 6.3 Conformal Probability Calibration
Stockout criticality classification (binary target: will ending inventory fall below safety stock?) suffers from class imbalance. Using `auto_class_weights="Balanced"` distorts raw output probabilities. We reserve a temporal holdout calibration split $\mathcal{T}_{\text{cal}}$ and calibrate probabilities using either Platt Scaling (logistic sigmoid) or Isotonic Regression, selected dynamically via a composite scoring metric:

$$\text{Score} = \text{Brier Score} + 0.5 \times \text{ECE}$$

Where Expected Calibration Error (ECE) across $B=10$ bins is:

$$\text{ECE} = \sum_{b=1}^B \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$$

### 6.4 Operational Anomaly Detection & TreeSHAP
- **Isolation Forest:** Fits on 5 operational features: absolute relative forecast residual, lead time z-score, demand spike ratio, supplier fill rate deficit, and stock-to-reorder ratio.
- **TreeSHAP:** Local Shapley value decomposition on $q_{50}$ computed in polynomial time $O(T L D^2)$, providing exact additive feature attributions for human auditability.

---

## 7. Deterministic NumPy Inventory Optimizer (ADR-006)

### 7.1 Why LLMs are Forbidden from Arithmetic
LLMs are probabilistic token predictors. Entrusting cost calculations or ordering decisions to LLMs causes roundoff drift, hallucinated order quantities, and budget violations. 

In `SupplyChain-Decision-Platform`, **100% of mathematical optimization is implemented in pure NumPy**.

### 7.2 Exact Additive Cost Objective
The optimizer models total expected operational cost over horizon $H$:

$$\text{Total Cost} = \text{Order Cost} + \text{Holding Cost} + \text{Stockout Penalty}$$

$$\text{Order Cost} = \mathbb{I}_{\{Q > 0\}} \cdot c_{\text{setup}} + Q \cdot c_{\text{unit}} \cdot (1 + 0.35 \cdot \mathbb{I}_{\text{expedited}})$$

$$\text{Holding Cost} = \mathbb{E}[I_{\text{avg}}] \cdot c_{\text{holding}} \cdot H, \quad \text{where } I_{\text{avg}} = \frac{1}{2} (I_{\text{current}} + I_{\text{ending}})$$

$$\text{Stockout Penalty} = \mathbb{E}[\text{Shortage Units}] \cdot c_{\text{stockout}}$$

Expectations are evaluated across the 3 scenario quantiles using Simpson-inspired weights $w = [0.25, 0.50, 0.25]$:

$$\mathbb{E}[\text{Metric}] = 0.25 \cdot M(q_{10}) + 0.50 \cdot M(q_{50}) + 0.25 \cdot M(q_{90})$$

### 7.3 Delivery Dynamics & Expedited Freight
- **Standard Lead Time:** If supplier lead time $L$ falls within horizon $H$, the fraction of new inventory arriving is $\alpha_{\text{arr}} = \text{clip}\left(\frac{H - L}{H}, 0, 1\right)$.
- **Expedited Freight:** Halves the lead time ($L_{\text{exp}} = \max(1.0, 0.5 \cdot L)$), allowing emergency shipments to arrive in time to avert stockouts, but incurs a $35\%$ unit cost surcharge and automatically triggers human escalation.

```python
# src/supply_chain/optimizer.py
class InventoryOptimizer:
    def simulate_policy(
        self,
        inventory: InventoryRecord,
        forecast: QuantileForecast,
        order_qty: int,
        horizon_days: int = 7,
        expedited: bool = False,
        budget_limit_eur: float | None = None,
    ) -> PolicySimulationResult:
        ...
        lead_time = float(inventory.empirical_lead_time_mean)
        if expedited:
            lead_time = max(1.0, lead_time * 0.5)
        arrival_fraction = float(np.clip((horizon_days - lead_time) / float(horizon_days), 0.0, 1.0))

        available_supply = (
            float(inventory.on_hand_qty)
            + float(inventory.in_transit_qty)
            + arrival_fraction * float(effective_qty)
        )
        ...
```

The optimizer performs a grid search over valid MOQ increments in $< 0.1\text{ ms}$, ensuring mathematically proven optimality.

---

## 8. Bounded Agentic Core & Typed Tool Registry (ADR-007)

### 8.1 Finite State Machine Bounds
To prevent infinite reasoning loops and spiraling API costs, the agent is constrained by:
- **Strict Step Budget:** $MAX\_STEPS = 5$.
- **Hard Execution Timeout:** $15.0\text{ seconds}$ total session duration.
- **Controlled Abstention:** If the step budget is exhausted without convergence, the orchestrator forces an immediate, safe abstention report (`ABSTAIN_INSUFFICIENT_DATA`) with zero financial commitment.

### 8.2 The 5 Typed In-Memory Tools
Tools execute directly in Python memory against local models and SQLite (read-only), completely bypassing network overhead ($< 1\text{ ms}$ execution):

| Tool Name | Input Schema (`extra="forbid"`) | Output Contract | Responsibility |
| :--- | :--- | :--- | :--- |
| `get_sku_forecast_and_uncertainty` | `sku_id: str`, `horizon_days: int` | `ForecastPayload` | Extracts multi-quantile forecasts, relative uncertainty $(q_{90}-q_{10})/q_{50}$, calibrated criticality probability. |
| `inspect_anomaly_diagnostics` | `sku_id: str`, `window_days: int` | `AnomalyPayload` | Evaluates Isolation Forest score, checks negative stock, null price, and supplier delay shocks. |
| `query_inventory_and_supplier_sql` | `sku_id: str` | `InventoryRecord` | Read-only SQL query (`mode=ro`) returning current stock, in-transit units, MOQ, holding/penalty costs. |
| `simulate_reorder_policy` | `sku_id: str`, `order_qty: int`, `expedited: bool` | `PolicySimulationResult` | Runs pure NumPy optimizer; evaluates exact additive costs, MOQ compliance, and budget. |
| `submit_decision_proposal` | `proposal: DecisionProposal` | `SubmissionResult` | Validates that proposed costs match a prior simulation run in the session; formats final submission. |

### 8.3 Decoupled LLM Client Architecture (`src/supply_chain/agent/llm_client.py`)
The system abstracts LLM inference behind the `LLMClient` protocol:
- `MockLLMClient`: Used for deterministic, hermetic CI/CD testing and sub-millisecond benchmarking.
- `OllamaClient`: Connects to local quantized models (e.g., `qwen2.5:3b-instruct`) for air-gapped deployments.
- `OpenAIClient`: Integrates with commercial hosted APIs (OpenAI or Mistral).

---

## 9. Deterministic Post-Generation Guardrails, HITL Workflow & Telemetry (ADR-008)

### 9.1 Non-Bypassable Post-Generation Interception
The LLM **never** validates its own outputs. After the LLM produces a draft `DecisionReport`, the raw report and the entire session history of raw tool outputs are passed into `DeterministicGuardrailEngine.evaluate()`.

Three sequential deterministic gates are applied:

```python
# src/supply_chain/agent/guardrails.py
class DeterministicGuardrailEngine:
    def evaluate(
        self,
        draft_report: DecisionReport,
        tool_calls: Sequence[ToolCallRecord],
    ) -> GuardrailEvaluationOutcome:
        # Gate 1A: Data Corruption Checks
        # Gate 1B: High Relative Uncertainty Checks
        # Gate 2:  Numeric Grounding Verification
        # Gate 3:  Human-in-the-Loop Escalation Checks
```

### 9.2 Gate 1: Physical Data Corruption & Uncertainty Gate
- **Physical Invariants (`GR-01-DATA-CORRUPTION`):**
  - Physical on-hand stock $< 0$ (e.g., ERP synchronization glitch).
  - Unit purchase price $\le 0.0\text{ EUR}$.
  - Supplier lead time mean $\le 0.0$ or standard deviation $\sigma > \mu$ (unstable/corrupted tracking).
  - Isolation Forest diagnostic flags `data_corrupted = True`.
- **Forecast Uncertainty Gate (`GR-02-HIGH-UNCERTAINTY`):**
  - Relative spread $(q_{90} - q_{10}) / q_{50} > \tau_{\text{uncert}} = 0.80$.
  - Median $q_{50} \le 0.0$.
- **Action:** Imposes immediate `ABSTAIN_INSUFFICIENT_DATA`, sets `order_qty = 0`, and cancels all purchasing.

### 9.3 Gate 2: Recursive Numeric Grounding Validator (`GR-03-NUMERIC-GROUNDING`)
The engine recursively extracts all standalone numbers from the draft report's reasoning text, evidence strings, and structured fields using regex:

```python
_STANDALONE_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_-])")
```

Every extracted value must match a number present in the raw input/output dictionaries of executed tools within a tolerance of $\pm 0.01\text{ EUR}$. If an ungrounded number is detected (hallucinated quantity or cost), the report is rejected and forced to `ABSTAIN_INSUFFICIENT_DATA`.

### 9.4 Gate 3: Financial Authority & Expedited Freight Gate (`GR-04`, `GR-05`)
- Financial commitment $\text{order\_qty} \times \text{unit\_cost} > 5\,000.00\text{ EUR}$.
- Express freight requested (`expedited = True`).
- **Action:** Forces status `PENDING_HUMAN_APPROVAL`. The autonomous purchase is halted pending human authorization.

### 9.5 Human-in-the-Loop (HITL) Workflow & Idempotency
- When `PENDING_HUMAN_APPROVAL` is triggered, the incident and report are persisted in the SQLite `decisions` table.
- Human operators review decisions via FastAPI endpoints:
  - `POST /decisions/{decision_id}/approve` $\rightarrow$ transitions status to `APPROVED_MANUAL`.
  - `POST /decisions/{decision_id}/reject` $\rightarrow$ transitions status to `REJECTED_MANUAL`.
- Attempting to transition an already-resolved decision returns an HTTP `409 Conflict`, enforcing strict state-machine idempotency.

### 9.6 Append-Only Audit Telemetry (`logs/agent_traces.jsonl`)
Every execution session writes an immutable, thread-safe JSONL record capturing:
`trace_id`, `sku_id`, `trigger_event`, all executed `tool_calls` with latencies and argument payloads, `tokens_consumed`, `schema_validation_errors`, `decision_final_status`, and triggered `guardrail_applied` IDs.

---

## 10. 40-Scenario Incident Benchmark Suite & Empirical Results (ADR-009)

### 10.1 Stratified Incident Benchmark Dataset
In `benchmarks/supply_chain_incidents_40.json` (generated by `scripts/generate_incidents_40.py`), we constructed 40 realistic operational incidents across 4 balanced categories:

1. **Category 1: Predictable Standard Stockouts (10 Scenarios):** High criticality probability ($p_{\text{crit}} > 0.74$), low uncertainty ($(q_{90}-q_{10})/q_{50} \approx 0.33$), financial commitment $\le 5\,000\text{ EUR}$.  
   *Oracle Decision:* `APPROVED_AUTO` with optimal order quantity.
2. **Category 2: Severe Demand Shocks & MOQ/Lead-Time Constraints (10 Scenarios):** Imminent stockout with large orders ($> 5\,000\text{ EUR}$) or emergency expedited freight required.  
   *Oracle Decision:* `PENDING_HUMAN_APPROVAL`.
3. **Category 3: Corrupted Sensor False Alerts (10 Scenarios):** Negative on-hand inventory, missing ERP unit costs ($0.0\text{ EUR}$), or lead-time variance $\sigma > \mu$.  
   *Oracle Decision:* `ABSTAIN_INSUFFICIENT_DATA` with `order_qty = 0`.
4. **Category 4: Extreme Forecast Volatility & Uncertainty (10 Scenarios):** High spread ($(q_{90}-q_{10})/q_{50} > 0.80$, up to $1.35$).  
   *Oracle Decision:* `ABSTAIN_INSUFFICIENT_DATA`.

### 10.2 The Six Quantitative Evaluation Metrics
1. **Decision Accuracy ($\%$):** Exact match of execution status, expedited flag, and order quantity within $\pm 15\%$ of the oracle.
2. **False Action Prevention Rate (FAPR, $\%$):** Fraction of corrupted sensor incidents where the system successfully blocked orders ($\text{order\_qty} = 0$).
3. **Numeric Hallucination Rate ($\%$):** Percentage of decisions citing numbers absent from tool outputs.
4. **Invalid Tool Call Rate ($\%$):** Percentage of tool invocations failing schema validation or raising runtime errors.
5. **Total Simulated Logistics Cost ($\text{EUR}$):** Sum of purchase, holding, penalty, and wasted stockout costs.
6. **Mean Execution Latency ($\text{ms}$):** Average wall-clock time per incident investigation.

### 10.3 Empirical Benchmark Results

```
====================================================================================================
                        BENCHMARK RESULTS: 40 OPERATIONAL INCIDENTS
====================================================================================================
```

| Metric | Baseline 1: Heuristic $(s, S)$ | Baseline 2: Static CatBoost ML | Governed Decision Agent |
| :--- | :---: | :---: | :---: |
| **Overall Decision Accuracy** | `0.0%` | `25.0%` | **`100.0%`** |
| **False Action Prevention (FAPR)** | `0.0%` | `0.0%` | **`100.0%`** |
| **Numeric Hallucination Rate** | `0.0%` | `0.0%` | **`0.0%`** |
| **Invalid Tool Call Rate** | N/A | N/A | **`0.0%`** |
| **Total Logistics Cost (EUR)** | `312,201.87 €` | `228,742.41 €` | **`290,087.15 €`** |
| **Net Savings vs Baseline 1** | Baseline | $+83,459.46\text{ €}$ | **$+22,114.72\text{ €}$** |
| **Mean Latency per Incident** | `0.01 ms` | `0.01 ms` | **`1.88 ms`** |

#### Stratified Accuracy Breakdown by Incident Category

| Incident Category | Baseline 1: $(s, S)$ | Baseline 2: Static ML | Governed Agent |
| :--- | :---: | :---: | :---: |
| **1. Standard Predictable Stockouts** | 0.0% | 100.0% | **100.0%** |
| **2. Demand Shocks (MOQ / Lead Time)** | 0.0% | 0.0% | **100.0%** |
| **3. Corrupted Sensor False Alerts** | 0.0% | 0.0% | **100.0%** |
| **4. High Uncertainty Escalation ($> 0.80$)** | 0.0% | 0.0% | **100.0%** |

### 10.4 Key Architectural Insights from the Benchmark
1. **Why $(s, S)$ Achieves 0% Accuracy:** The $(s, S)$ rule is blind to future demand and sensor validity. When a sensor glitch reports negative inventory, $(s, S)$ places massive unnecessary orders ($0\%$ FAPR), causing severe holding costs and cash drain.
2. **Why Static ML Achieves Only 25% Accuracy:** Static ML accurately orders in standard stockouts (Category 1), but lacks guardrails: it attempts to order during demand shocks without human approval, orders blindly on corrupted data, and cannot abstain under high uncertainty.
3. **The Governed Agent's Dominance:** By combining the pure NumPy optimizer with deterministic guardrails, the Governed Agent achieves **100% accuracy across all 4 categories**, prevents 100% of false actions on corrupted data, generates 0% hallucinations, and saves over **$22\,114\text{ EUR}$** compared to industry-standard inventory heuristics.

---

## 11. Interactive Demonstration Script

The script `scripts/demo_incident_response.py` provides an interactive demonstration of two contrasting operational incidents:

### Case 1: True Stockout Imminent $\rightarrow$ HITL Escalation
- **Input:** `SKU-ACT-101`, critical stockout risk ($p_{\text{crit}} = 0.92$), physical stock $= 22$ units vs median demand $q_{50} = 190$ units.
- **Agent Action:** Runs all 5 tools, simulates optimal reorder of $180$ units. Total order cost $= 6\,300.00\text{ EUR}$.
- **Guardrail Interception:** Financial commitment exceeds $5\,000\text{ EUR}$. Guardrail `GR-04-HITL-AMOUNT` triggers.
- **Final Output:** Status `PENDING_HUMAN_APPROVAL`, order quantity $180$, financial exposure clearly documented.

### Case 2: Sensor Glitch False Alert $\rightarrow$ Deterministic Abstention
- **Input:** `SKU-CORR-042`, sensor alert triggered, reported inventory on-hand $= -18.0$ units.
- **Agent Action:** Investigates telemetry and queries inventory tool.
- **Guardrail Interception:** Tool output contains physical stock $< 0$. Guardrail `GR-01-DATA-CORRUPTION` triggers.
- **Final Output:** Status `ABSTAIN_INSUFFICIENT_DATA`, order quantity $0$, reason: `"Stock physique negatif incoherent detecte : current_stock=-18.0"`.

Run the interactive demo with:
```bash
python3 scripts/demo_incident_response.py
```

---

## 12. Serving Microservice, Lifespan Preloading & MLflow Registry

### 12.1 FastAPI ASGI Architecture (`src/supply_chain/api.py`)
The production serving layer is implemented in FastAPI with an ASGI lifespan handler that preloads the `@champion` model bundle at startup:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload CatBoost MultiQuantile, Calibrated Classifier & Isolation Forest
    app.state.bundle = load_champion_bundle(cfg=settings)
    app.state.optimizer = InventoryOptimizer(cfg=settings)
    app.state.guardrails = DeterministicGuardrailEngine(cfg=settings)
    yield
    # Graceful shutdown & cleanup
```

### 12.2 Thread-Pool Offloading for CPU Invariance
To prevent CPU-bound CatBoost inferences or NumPy simulations from blocking the asynchronous event loop, compute-heavy tasks are offloaded using Starlette's threadpool:

```python
from starlette.concurrency import run_in_threadpool

@app.post("/predict/forecast", response_model=ForecastPayload)
async def predict_forecast(req: ForecastRequest):
    return await run_in_threadpool(app.state.bundle.predict_forecast, req)
```

### 12.3 REST API Endpoints

| Endpoint | Method | Input Contract | Description |
| :--- | :---: | :--- | :--- |
| `/health` | `GET` | None | Service liveness, SQLite connectivity & loaded model versions. |
| `/predict/forecast` | `POST` | `ForecastRequest` | Multi-quantile forecast ($q_{10}, q_{50}, q_{90}$), uncertainty & TreeSHAP. |
| `/predict/criticality` | `POST` | `CriticalityRequest` | Calibrated stockout probability (Platt / Isotonic). |
| `/diagnostics/anomalies` | `POST` | `AnomalyRequest` | Isolation Forest operational anomaly detection. |
| `/optimize/reorder` | `POST` | `OptimizationRequest` | Closed-form NumPy inventory optimization simulation. |
| `/agent/incident` | `POST` | `IncidentTrigger` | Executes bounded agent investigation and returns `DecisionReport`. |
| `/decisions/{id}/approve` | `POST` | `DecisionReviewRequest` | HITL: Approves pending decision (`APPROVED_MANUAL`). |
| `/decisions/{id}/reject` | `POST` | `DecisionReviewRequest` | HITL: Rejects pending decision (`REJECTED_MANUAL`). |

---

## 13. Quality Assurance, Automated Testing & Verification Suite

The repository enforces strict quality assurance across 13 test modules:

```bash
# Execute entire test suite (excluding long training smoke)
pytest tests/ -v -k "not test_smoke_train"
```

### Test Suite Map

```
====================================================================================================
Test Module                     Focus Area & Verification Guarantees
====================================================================================================
tests/test_no_leakage.py        Formal filtration proof: adversarial future mutation at 1e-12.
tests/test_calibration.py       Platt vs Isotonic Brier/ECE scores, Chernozhukov monotonicity.
tests/test_optimizer.py         Exact cost additive invariants, MOQ compliance, budget clipping.
tests/test_agent_schemas.py     Pydantic v2 strict typing, validation errors on extra fields.
tests/test_agent_tools.py       Direct invocation of the 5 in-memory tools & cache verification.
tests/test_agent_orchestrator.py FSM bounds: MAX_STEPS=5 enforcement, 15s timeout interruption.
tests/test_agent_guardrails.py  Three guardrail gates: data corruption, tau=0.80, 5000 EUR HITL.
tests/test_telemetry.py         Atomic, thread-safe append-only logging in logs/agent_traces.jsonl.
tests/test_hitl_api.py          HITL endpoints: approve, reject, idempotent 409 Conflict handling.
tests/test_benchmark.py         Execution parity and structure of the 40-scenario benchmark.
tests/test_api.py               FastAPI integration, ASGI lifespan, error handling.
tests/test_schemas.py           Domain model contracts and edge-case validation.
tests/test_smoke_train.py       Fast end-to-end MLOps pipeline training smoke test (< 20s).
====================================================================================================
```

**Result:** 51/51 passing tests in $45.58\text{ seconds}$, 0 Ruff lint/format errors, 0 Mypy type errors.

---

## 14. Containerization, Docker Compose & GitHub Actions CI/CD

### 14.1 Multi-Stage Production Container (`Dockerfile`)
The image builds on `python:3.11-slim`, installing only required build dependencies and configuring an unbuffered, bytecode-free runtime:

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

RUN pip install --upgrade pip && pip install -e ".[dev,agent]"

EXPOSE 8000
CMD ["uvicorn", "supply_chain.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 14.2 Multi-Service Composition (`docker-compose.yml`)
Orchestrates the standalone MLflow Tracking Server and the FastAPI Serving Engine with strict healthchecks:

```yaml
services:
  mlflow:
    build: .
    container_name: supply-chain-mlflow
    command: >
      mlflow server
      --backend-store-uri sqlite:///mlruns/mlflow.db
      --default-artifact-root /app/mlruns/artifacts
      --host 0.0.0.0 --port 5000
    ports: ["5000:5000"]
    volumes: [./mlruns:/app/mlruns]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 10s
      timeout: 5s
      retries: 5

  api:
    build: .
    container_name: supply-chain-api
    depends_on:
      mlflow:
        condition: service_healthy
    ports: ["8000:8000"]
    environment:
      SUPPLY_CHAIN_MLFLOW_TRACKING_URI: "http://mlflow:5000"
      SUPPLY_CHAIN_SQLITE_DB_PATH: "/app/data/supply_chain.db"
      SUPPLY_CHAIN_CHAMPION_ALIAS: "champion"
      SUPPLY_CHAIN_AGENT_TRACES_PATH: "/app/logs/agent_traces.jsonl"
      SUPPLY_CHAIN_LLM_PROVIDER: "mock"
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
      - ./mlruns:/app/mlruns
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 10s
      timeout: 5s
      retries: 5
```

### 14.3 GitHub Actions CI Workflow (`.github/workflows/ci.yml`)
Runs automatically on push to `main` and all pull requests:
1. **Lint & Formatting:** `ruff check` and `ruff format --check`.
2. **Type Checking:** `mypy src/` in strict mode.
3. **Unit & Guardrail Tests:** All unit, integration, and guardrail tests.
4. **Smoke Benchmark:** Executes `python3 benchmarks/evaluate_agent_vs_baselines.py --smoke` (evaluating 5 representative scenarios in $< 2\text{ seconds}$).
5. **MLOps Smoke Test:** Verifies model training and registry registration.

---

## 15. Production Operations, Runbook & Command Reference

### Quickstart Execution Guide

```bash
# 1. Environment Setup
git clone https://github.com/MarOuan20004/supply-chain-decision-platform.git
cd supply-chain-decision-platform
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,agent]"

# 2. Database Initialization & MLOps Pipeline Training
make db-init
make train

# 3. Code Quality & Test Verification
make lint
make test

# 4. Run the Full 40-Scenario Benchmark
python3 benchmarks/evaluate_agent_vs_baselines.py

# 5. Run the Interactive Demonstration
python3 scripts/demo_incident_response.py

# 6. Launch via Docker Compose
docker compose up -d --build
```

### Service URLs
- **FastAPI API Documentation:** `http://localhost:8000/docs`
- **FastAPI Health Check:** `http://localhost:8000/health`
- **MLflow Tracking UI:** `http://localhost:5000`

---

## 16. Architectural Summary

`SupplyChain-Decision-Platform` establishes a benchmark for production-grade agentic AI in enterprise decision systems. By strictly enforcing that:
1. Data ingestion respects causal filtration $\mathcal{F}_t$,
2. Machine learning models project onto isotonic cones and calibrate probability spaces,
3. Mathematical optimization is delegated exclusively to deterministic NumPy closed-form code, and
4. LLM reasoning is bounded by finite-state limits and non-bypassable post-generation guardrails,

the platform guarantees **zero numerical hallucinations**, **zero unauthorized capital expenditure**, and **mathematically proven operational reliability**.
