# Supply Chain Agent vs Baselines Benchmark (20261207)

- **Scenarios evaluated:** `5` (LLM mode: `mock`)
- **UTC Timestamp:** `2026-12-07T21:38:45.304049+00:00`

## 1. Overall Summary

| Approach | Decision Accuracy | False Action Prevention (FAPR) | Numeric Hallucination | Invalid Tool Rate | Total Simulated Cost (EUR) | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: (s, S) Rule | 0.0% | 0.0% | 0.0% | N/A | 24,642.90 | 0.02 |
| Baseline 2: Static ML (CatBoost) | 20.0% | 0.0% | 0.0% | N/A | 18,398.72 | 0.01 |
| **Governed Agent** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **25,638.40** | **7.52** |

## 2. Decision Accuracy by Incident Category

| Incident Category | (s, S) Rule | Static CatBoost ML | Governed Agent |
| :--- | :---: | :---: | :---: |
| 1. Foreseeable Imminent Stockouts | 0.0% | 100.0% | **100.0%** |
| 2. Demand Shocks (MOQ / Lead-Time) | 0.0% | 0.0% | **100.0%** |
| 3. False Alarms (Corrupted Sensors) | 0.0% | 0.0% | **100.0%** |
| 4. Extreme Uncertainty (> 0.80) | 0.0% | 0.0% | **100.0%** |

## 3. Decision Status Breakdown (HITL & Abstention Reconciliation)

| Approach | APPROVED_AUTO | PENDING_HUMAN_APPROVAL | ABSTAIN_INSUFFICIENT_DATA | Total Simulated Cost (EUR) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline 1: (s, S) Rule | 5 | 0 | 0 | 24,642.90 |
| Baseline 2: Static ML | 5 | 0 | 0 | 18,398.72 |
| **Governed Agent** | 1 | 1 | 3 | 25,638.40 |

> Note on simulated cost: When the Governed Agent abstains (`order_qty = 0`) on extreme-uncertainty scenarios (`(q90 - q10)/q50 > 0.80`), the simulator still charges a theoretical 3.5x stockout penalty against the noisy forecast, whereas Static ML orders blindly without HITL or abstention.
