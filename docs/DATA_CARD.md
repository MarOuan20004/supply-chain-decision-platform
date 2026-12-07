# Data Card — UCI Online Retail II Public Demand Slice

## 1. Dataset Overview & Provenance

| Attribute | Value |
| :--- | :--- |
| **Source** | UCI Machine Learning Repository — *Online Retail II* (Dataset ID `502`) |
| **URL** | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip |
| **License** | Creative Commons Attribution 4.0 International (**CC BY 4.0**) |
| **Preparation Script** | [`scripts/prepare_real_retail_dataset.py`](../scripts/prepare_real_retail_dataset.py) |
| **Target SQLite Database** | `data/supply_chain_real.db` (reproducible via `make real-data`) |
| **Date Range** | `2009-12-01` to `2011-12-09` (`739` contiguous calendar days) |
| **Selected SKUs** | `30` consistently active product `StockCode`s (prefixed `UCI-`) |
| **Total Daily Observations** | `22,170` rows (`30 SKUs x 739 days`) |

### Sample Real SKUs Included

| `sku_id` | Description |
| :--- | :--- |
| `UCI-85123A` | `WHITE HANGING HEART T-LIGHT HOLDER` |
| `UCI-21212` | `PACK OF 72 RETRO SPOT CAKE CASES` |
| `UCI-20725` | `LUNCH BAG RED SPOTTY` |
| `UCI-85099B` | `JUMBO BAG RED WHITE SPOTTY` |
| `UCI-21080` | `SET/20 RED SPOTTY PAPER NAPKINS` |

---

## 2. Empirical Distribution Summary (Real Observed Sales)

Computed across all `22,170` SKU-day observations (`benchmarks/results/real_data_stats.json`):

| Metric | Value |
| :--- | :--- |
| **Zero-demand calendar day rate** | `23.59%` |
| **Daily demand mean** | `52.78` units/day |
| **Daily demand median** | `20.00` units/day |
| **Daily demand p90** | `133.00` units/day |
| **Daily demand max** | `4,314.00` units/day (B2B/wholesale bulk order spikes) |
| **Observed unit price range (min / median / max)** | `0.41` / `1.65` / `26.04` (source currency GBP, stored in `unit_price_eur`) |

---

## 3. Filtering & Cleaning Rules

1. Excluded cancelled credit-note invoices (`Invoice` starting with `'C'`).
2. Excluded non-product fee/service codes (`POST`, `DOT`, `M`, `BANK CHARGES`, `ADJUST`, `AMAZONFEE`, `CRUK`, etc.).
3. Retained positive valid transactions (`Quantity > 0`, `Price > 0`).
4. Aggregated invoice lines by `(StockCode, Date)` using `sum(Quantity)` for daily demand and `median(Price)` for daily unit price.
5. Reindexed onto a contiguous `739`-day calendar (`2009-12-01` to `2011-12-09`), filling non-sale days with `0.0` demand and forward/backward-filling daily price.

---

## 4. Real Observed Fields vs Policy-Simulated Operational Fields

Because public retail transaction logs do not disclose internal warehouse inventory levels or supplier purchase orders, `prepare_real_retail_dataset.py` explicitly separates **real observed demand/price signals** from **policy-simulated operational state**:

| Table / Field | Provenance | Method / Notes |
| :--- | :--- | :--- |
| `daily_demand.demand_qty` | **Real (UCI)** | Exact sum of daily sold units from non-cancelled invoices |
| `daily_demand.unit_price_eur` | **Real (UCI)** | Exact daily median transaction price (forward-filled on 0-sale days) |
| `daily_demand.is_promo` | **Derived from Real Price** | `1` if daily observed price drops `>= 10%` below trailing 28-day SKU median |
| `skus.unit_cost_eur` | **Anchored Heuristic** | `0.65 x` median observed SKU retail price |
| `inventory_snapshots.*` | **Policy-Simulated** | Deterministic `(s, S)` inventory balance driven by the real daily demand stream |
| `supplier_deliveries.*` | **Policy-Simulated** | `2,452` simulated purchase orders with stochastic lead-time shocks (`3–7` nominal days) |

---

## 5. Honest Takeaway on Real vs Synthetic Performance

- **Demand Forecasting (`MASE` / `WAPE` / `Pinball`):** On real intermittent/spiky B2B/B2C retail demand (`WAPE ~ 0.33–0.45`, `23.6%` zero-sale days, max `4,314`), CatBoost MultiQuantile beats both Moving Average (14d) and Seasonal Naive (7d) across all three horizons (`MASE 0.7762` at 7d, `0.8501` at 14d, `0.9091` at 28d).
- **Criticality Classification (`PR-AUC` vs Calibration):** At `H=7d`, linear `LogisticRegression` baselines (`PR-AUC 0.6343`) essentially match CatBoost (`0.6340`), whereas CatBoost + Platt Sigmoid reduces `ECE` from `0.1777` to `0.0746` and `Brier` from `0.2113` to `0.1794`. At `14d` and `28d`, CatBoost pulls ahead on `PR-AUC` as well (`0.7441` and `0.7870`).
