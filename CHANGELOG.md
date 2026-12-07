# Changelog

All notable changes to **SupplyChain-Decision-Platform** are documented in this file.

## [1.0.0] - 2026-12-07

### Added
- **Real Public Retail Dataset Evaluation:** Added `scripts/prepare_real_retail_dataset.py` and `docs/DATA_CARD.md` evaluating CatBoost MultiQuantile and causal baselines on a 30-SKU, 739-day slice of UCI Online Retail II (`2009-12-01` to `2011-12-09`), alongside policy-simulated inventory snapshots.
- **Live LLM Benchmark Readiness:** Added `--llm-mode ollama|openai --live-subset 10 --timeout-sec 120` execution flags, runtime error capturing, and assistant tool-call history formatting in `BoundedSupplyChainOrchestrator` (scripted `MockLLMClient` remains the CI-verified default).
- **Diagnostic Visualizations:** Added forecast-vs-actual quantile ribbon plots (`forecast_vs_actual_h7.png`) and global TreeSHAP feature importance plots (`shap_feature_importance.png`) for both synthetic and real datasets, plus an audited HITL trace example (`docs/examples/hitl_escalation_trace.json`).
- **Production Container & Operational Readiness:** Multi-stage non-root `Dockerfile`, `.dockerignore`, decoupled official MLflow image in `docker-compose.yml`, `.env.example`, and `make check-ready` pre-flight check.

### Fixed
- **MASE Scaling Bug:** Corrected `naive_diffs` in `src/supply_chain/validation.py` and `src/supply_chain/models.py` from `.diff(1)` to `.diff(horizon_days)` on the $H$-day forward target so MASE measures genuine persistence improvement without overlapping-window inflation.
- **CI Coverage & Calibration Tests:** Added `tests/test_calibration.py` back to GitHub Actions CI with `--cov-fail-under=70`.
- **Smoke Benchmark Overwrite & English Reporting:** Prevented `--smoke` runs from overwriting `agent_vs_baselines_latest.*`, added HITL/abstention status breakdown reconciliation, and translated all benchmark reports and source docstrings to English.
- **ADR Numbering:** Consolidated Architecture Decision Records cleanly as `ADR-001` through `ADR-006`.
