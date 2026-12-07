# SupplyChain-Decision-Platform — CatBoost MLOps Report (UCI Online Retail II Real Demand Slice)
## Baselines vs CatBoost MultiQuantile & Calibration

### 1. Multi-Horizon Summary across 4 Temporal Folds

| Horizon | Model | MASE (Mean +/- Std) | WAPE | Mean Pinball | PR-AUC (Mean +/- Std) | Brier Score | ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | `baseline_seasonal_naive_lag7` | **1.6869** +/- 0.1561 | 0.9743 | 19.0275 | **0.6343** +/- 0.1126 | **0.2113** | **0.1777** |
| **7d** | `baseline_moving_average_14d` | **0.8341** +/- 0.0495 | 0.4865 | 10.1139 | **0.6341** +/- 0.1126 | **0.2113** | **0.1779** |
| **7d** | `catboost_multiquantile_calibrated_sigmoid` | **0.7762** +/- 0.0961 | 0.4456 | 8.0290 | **0.6340** +/- 0.0911 | **0.1794** | **0.0746** |
| **14d** | `baseline_seasonal_naive_lag7` | **2.1397** +/- 0.3080 | 0.9799 | 19.0613 | **0.7272** +/- 0.0705 | **0.2001** | **0.1684** |
| **14d** | `baseline_moving_average_14d` | **0.9408** +/- 0.0923 | 0.4314 | 9.3371 | **0.7271** +/- 0.0704 | **0.2001** | **0.1685** |
| **14d** | `catboost_multiquantile_calibrated_sigmoid` | **0.8501** +/- 0.1784 | 0.3847 | 6.9447 | **0.7441** +/- 0.0608 | **0.1632** | **0.0943** |
| **28d** | `baseline_seasonal_naive_lag7` | **2.5953** +/- 0.1772 | 0.9396 | 17.8545 | **0.7625** +/- 0.0754 | **0.1971** | **0.1840** |
| **28d** | `baseline_moving_average_14d` | **1.0936** +/- 0.1915 | 0.3910 | 8.8410 | **0.7625** +/- 0.0754 | **0.1971** | **0.1840** |
| **28d** | `catboost_multiquantile_calibrated_isotonic` | **0.9091** +/- 0.1786 | 0.3251 | 6.1375 | **0.7870** +/- 0.0598 | **0.1431** | **0.0785** |

### 2. Out-of-Sample Probability Calibration Impact (H = 7 days)

| Method | PR-AUC | Brier Score | ECE (10 bins) | Mean Predicted Prob | Empirical Positive Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `uncalibrated` | 0.7281 | **0.2209** | **0.1577** | 0.5946 | 0.4369 |
| `sigmoid` | 0.7281 | **0.1929** | **0.0363** | 0.4224 | 0.4369 |
| `isotonic` | 0.7171 | **0.1929** | **0.0340** | 0.4239 | 0.4369 |

### 3. Global TreeSHAP Feature Importance (H = 7 days, Top 8 Features)

| Rank | Causal Feature | Mean Abs(SHAP) |
| :---: | :--- | :---: |
| 1 | `demand_roll_mean_28` | 15.0438 |
| 2 | `inventory_position` | 9.3468 |
| 3 | `doy_cos` | 4.0057 |
| 4 | `doy_sin` | 3.7027 |
| 5 | `demand_roll_mean_14` | 3.4967 |
| 6 | `demand_roll_mean_7` | 2.6884 |
| 7 | `demand_roll_std_28` | 1.5220 |
| 8 | `in_transit_qty` | 1.4760 |

### 4. IsolationForest Anomaly Detector Diagnostics

- **Observations analyzed:** `2000`
- **Anomalies detected:** `81` (`4.05%`)
- **Registered MLflow models:** `supply_chain_catboost_forecaster`, `supply_chain_criticality_classifier`, `supply_chain_anomaly_detector`
