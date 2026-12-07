# SupplyChain-Decision-Platform — CatBoost MLOps Report (Synthetic ERP Dataset)
## Baselines vs CatBoost MultiQuantile & Calibration

### 1. Multi-Horizon Summary across 4 Temporal Folds

| Horizon | Model | MASE (Mean +/- Std) | WAPE | Mean Pinball | PR-AUC (Mean +/- Std) | Brier Score | ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | `baseline_seasonal_naive_lag7` | **1.9658** +/- 0.2182 | 0.4570 | 5.7520 | **0.8517** +/- 0.0232 | **0.0760** | **0.0780** |
| **7d** | `baseline_moving_average_14d` | **0.8062** +/- 0.1263 | 0.1865 | 3.0761 | **0.8515** +/- 0.0232 | **0.0761** | **0.0782** |
| **7d** | `catboost_multiquantile_calibrated_isotonic` | **0.7028** +/- 0.1016 | 0.1628 | 2.0594 | **0.8190** +/- 0.0200 | **0.0650** | **0.0325** |
| **14d** | `baseline_seasonal_naive_lag7` | **2.5798** +/- 0.2937 | 0.4405 | 5.4697 | **0.9163** +/- 0.0064 | **0.0522** | **0.0517** |
| **14d** | `baseline_moving_average_14d` | **0.8902** +/- 0.1419 | 0.1512 | 2.7747 | **0.9163** +/- 0.0065 | **0.0522** | **0.0520** |
| **14d** | `catboost_multiquantile_calibrated_isotonic` | **0.7195** +/- 0.1140 | 0.1223 | 1.5605 | **0.8839** +/- 0.0103 | **0.0491** | **0.0292** |
| **28d** | `baseline_seasonal_naive_lag7` | **3.2438** +/- 0.3404 | 0.4293 | 5.1851 | **0.9543** +/- 0.0067 | **0.0353** | **0.0342** |
| **28d** | `baseline_moving_average_14d` | **1.0077** +/- 0.1625 | 0.1326 | 2.5616 | **0.9541** +/- 0.0066 | **0.0356** | **0.0352** |
| **28d** | `catboost_multiquantile_calibrated_isotonic` | **0.7682** +/- 0.1142 | 0.1026 | 1.2748 | **0.9190** +/- 0.0090 | **0.0425** | **0.0408** |

### 2. Out-of-Sample Probability Calibration Impact (H = 7 days)

| Method | PR-AUC | Brier Score | ECE (10 bins) | Mean Predicted Prob | Empirical Positive Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `uncalibrated` | 0.8165 | **0.1056** | **0.0757** | 0.3171 | 0.2414 |
| `sigmoid` | 0.8165 | **0.0979** | **0.0522** | 0.2287 | 0.2414 |
| `isotonic` | 0.7942 | **0.0945** | **0.0384** | 0.2339 | 0.2414 |

### 3. Global TreeSHAP Feature Importance (H = 7 days, Top 8 Features)

| Rank | Causal Feature | Mean Abs(SHAP) |
| :---: | :--- | :---: |
| 1 | `demand_roll_mean_28` | 7.9446 |
| 2 | `doy_sin` | 2.8035 |
| 3 | `on_hand_qty` | 1.9485 |
| 4 | `demand_roll_mean_14` | 1.9370 |
| 5 | `causal_lead_time_mean` | 1.4688 |
| 6 | `inventory_position` | 1.3790 |
| 7 | `days_of_supply_est` | 1.2629 |
| 8 | `in_transit_qty` | 0.9801 |

### 4. IsolationForest Anomaly Detector Diagnostics

- **Observations analyzed:** `2000`
- **Anomalies detected:** `84` (`4.20%`)
- **Registered MLflow models:** `supply_chain_catboost_forecaster`, `supply_chain_criticality_classifier`, `supply_chain_anomaly_detector`
