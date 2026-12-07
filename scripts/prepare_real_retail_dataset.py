#!/usr/bin/env python3
"""Prepare a real public retail demand slice (UCI Online Retail II) in SupplyChain SQLite format.

Real observed fields (from UCI Online Retail II transactions):
- sku_id (from StockCode)
- obs_date (contiguous daily calendar from 2009-12-01 to 2011-12-09)
- demand_qty (actual daily units sold across non-cancelled invoices)
- unit_price_eur (actual daily median transaction unit price; GBP source stored in price col)
- is_promo (derived from real daily price discount >= 10% below trailing 28d SKU median price)

Policy-simulated operational fields (not present in UCI retail transaction logs):
- inventory_snapshots (on_hand_qty, in_transit_qty, reorder_point_s, order_up_to_S)
- supplier_deliveries (orders, delays, delivered quantities under a deterministic (s, S) policy)
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import urllib.request
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl

from supply_chain.data_pipeline import SQL_SCHEMA_DDL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("prepare_real_retail_dataset")

UCI_ONLINE_RETAIL_II_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "CRUK",
    "D",
    "S",
    "B",
    "C2",
    "TEST001",
    "TEST002",
}


def download_and_extract_dataset(zip_path: Path, xlsx_path: Path) -> None:
    """Download and unzip UCI Online Retail II if not already present."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not xlsx_path.is_file():
        if not zip_path.is_file():
            logger.info("Downloading UCI Online Retail II from %s...", UCI_ONLINE_RETAIL_II_URL)
            urllib.request.urlretrieve(UCI_ONLINE_RETAIL_II_URL, zip_path)
        logger.info("Extracting %s...", zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(xlsx_path.parent)


def parse_daily_transactions(
    xlsx_path: Path,
) -> tuple[dict[tuple[str, date], float], dict[tuple[str, date], list[float]], dict[str, str]]:
    """Stream-parse both Excel worksheets into daily aggregated demand and price lists."""
    daily_qty: dict[tuple[str, date], float] = defaultdict(float)
    daily_prices: dict[tuple[str, date], list[float]] = defaultdict(list)
    descriptions: dict[str, str] = {}

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    for sheet_name in wb.sheetnames:
        logger.info("Parsing worksheet '%s'...", sheet_name)
        ws = wb[sheet_name]
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            continue
        col_idx = {str(name).strip(): idx for idx, name in enumerate(header) if name is not None}
        i_inv = col_idx["Invoice"]
        i_sku = col_idx["StockCode"]
        i_desc = col_idx["Description"]
        i_qty = col_idx["Quantity"]
        i_dt = col_idx["InvoiceDate"]
        i_price = col_idx["Price"]

        for row in rows:
            inv_val = row[i_inv]
            sku_val = row[i_sku]
            qty_val = row[i_qty]
            dt_val = row[i_dt]
            price_val = row[i_price]

            if (
                inv_val is None
                or sku_val is None
                or qty_val is None
                or dt_val is None
                or price_val is None
            ):
                continue
            inv_str = str(inv_val).strip()
            if inv_str.startswith("C"):
                continue

            sku_str = str(sku_val).strip().upper()
            if (
                not sku_str
                or sku_str in NON_PRODUCT_CODES
                or not any(ch.isdigit() for ch in sku_str)
            ):
                continue

            try:
                qty_f = float(qty_val)
                price_f = float(price_val)
            except (TypeError, ValueError):
                continue
            if qty_f <= 0.0 or price_f <= 0.0:
                continue

            if isinstance(dt_val, datetime):
                obs_dt = dt_val.date()
            elif isinstance(dt_val, date):
                obs_dt = dt_val
            else:
                continue

            key = (sku_str, obs_dt)
            daily_qty[key] += qty_f
            daily_prices[key].append(price_f)
            if sku_str not in descriptions and row[i_desc]:
                descriptions[sku_str] = str(row[i_desc]).strip()

    wb.close()
    return daily_qty, daily_prices, descriptions


def build_real_sqlite_db(
    xlsx_path: Path,
    db_path: Path,
    num_skus: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Build SQLite DB from top consistently active real SKUs and policy-simulated inventory."""
    daily_qty, daily_prices, descriptions = parse_daily_transactions(xlsx_path)

    active_days_by_sku: dict[str, int] = defaultdict(int)
    total_qty_by_sku: dict[str, float] = defaultdict(float)
    all_dates: list[date] = []
    for (sku, dt), qty in daily_qty.items():
        active_days_by_sku[sku] += 1
        total_qty_by_sku[sku] += qty
        all_dates.append(dt)

    min_date = min(all_dates)
    max_date = max(all_dates)
    total_calendar_days = (max_date - min_date).days + 1

    ranked_skus = sorted(
        active_days_by_sku.keys(),
        key=lambda s: (active_days_by_sku[s], total_qty_by_sku[s]),
        reverse=True,
    )[:num_skus]

    logger.info(
        "Selected %d top active SKUs over %d calendar days (%s to %s)",
        len(ranked_skus),
        total_calendar_days,
        min_date.isoformat(),
        max_date.isoformat(),
    )

    rng = np.random.default_rng(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    sku_rows: list[tuple[Any, ...]] = []
    demand_rows: list[tuple[Any, ...]] = []
    inventory_rows: list[tuple[Any, ...]] = []
    delivery_rows: list[tuple[Any, ...]] = []

    order_counter = 1
    real_demands_all: list[float] = []
    real_prices_all: list[float] = []
    zero_day_count = 0

    for stock_code in ranked_skus:
        sku_id = f"UCI-{stock_code}"
        sku_prices_all = [
            float(np.median(daily_prices[(stock_code, min_date + timedelta(days=d))]))
            for d in range(total_calendar_days)
            if (stock_code, min_date + timedelta(days=d)) in daily_prices
        ]
        median_price = float(np.median(sku_prices_all))
        unit_cost = round(max(0.25, median_price * 0.65), 2)
        holding_cost = round(unit_cost * 0.002, 4)
        penalty_cost = round(unit_cost * 0.45, 2)

        sku_series = [
            daily_qty.get((stock_code, min_date + timedelta(days=d)), 0.0)
            for d in range(total_calendar_days)
        ]
        mean_daily = float(np.mean(sku_series))
        std_daily = float(np.std(sku_series))

        lead_time_nom = int(rng.integers(3, 8))
        moq = int(max(10, round(mean_daily * lead_time_nom * 0.5)))
        safety_stock = int(max(5, round(1.4 * std_daily * (lead_time_nom**0.5))))
        reorder_s = float(round(safety_stock + mean_daily * lead_time_nom, 2))
        order_up_to_S = float(round(reorder_s + max(float(moq), mean_daily * 7.0), 2))

        sku_rows.append(
            (
                sku_id,
                "UCI_Online_Retail_II",
                unit_cost,
                holding_cost,
                penalty_cost,
                moq,
                lead_time_nom,
                safety_stock,
            )
        )

        last_price = median_price
        price_history: list[float] = []

        on_hand = float(order_up_to_S * 0.85)
        active_shipments: list[tuple[int, int]] = []

        for d_idx in range(total_calendar_days):
            curr_date = min_date + timedelta(days=d_idx)
            curr_date_str = curr_date.isoformat()

            arrived_qty = sum(qty for arr_day, qty in active_shipments if arr_day == d_idx)
            active_shipments = [
                (arr_day, qty) for arr_day, qty in active_shipments if arr_day > d_idx
            ]
            on_hand += float(arrived_qty)

            observed_d = round(float(daily_qty.get((stock_code, curr_date), 0.0)), 2)
            if observed_d == 0.0:
                zero_day_count += 1
            real_demands_all.append(observed_d)

            if (stock_code, curr_date) in daily_prices:
                obs_price = round(float(np.median(daily_prices[(stock_code, curr_date)])), 2)
                last_price = obs_price
                real_prices_all.append(obs_price)
            else:
                obs_price = round(last_price, 2)

            trailing_med = float(np.median(price_history[-28:])) if price_history else median_price
            is_promo = 1 if obs_price <= trailing_med * 0.90 else 0
            price_history.append(obs_price)

            on_hand = round(max(0.0, on_hand - observed_d), 2)
            in_transit = float(sum(qty for _, qty in active_shipments))

            inventory_position = on_hand + in_transit
            if inventory_position <= reorder_s:
                raw_order = max(moq, int(round(order_up_to_S - inventory_position)))
                delay_shock = int(
                    rng.choice([0, 0, 0, 1, 2, 3], p=[0.55, 0.15, 0.10, 0.10, 0.06, 0.04])
                )
                actual_lt = max(1, lead_time_nom + delay_shock)
                deliv_day_idx = d_idx + actual_lt
                expected_deliv_date = (curr_date + timedelta(days=lead_time_nom)).isoformat()
                actual_deliv_date = (curr_date + timedelta(days=actual_lt)).isoformat()
                delivered_qty = int(round(raw_order * float(rng.uniform(0.96, 1.0))))

                order_id = f"UCI-ORD-{order_counter:06d}"
                order_counter += 1
                delivery_rows.append(
                    (
                        order_id,
                        sku_id,
                        curr_date_str,
                        expected_deliv_date,
                        actual_deliv_date,
                        raw_order,
                        delivered_qty,
                        actual_lt,
                    )
                )
                active_shipments.append((deliv_day_idx, delivered_qty))
                in_transit += float(delivered_qty)

            demand_rows.append((sku_id, curr_date_str, observed_d, is_promo, obs_price))
            inventory_rows.append(
                (sku_id, curr_date_str, on_hand, round(in_transit, 2), reorder_s, order_up_to_S)
            )

    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(SQL_SCHEMA_DDL)
        conn.executemany("INSERT INTO skus VALUES (?, ?, ?, ?, ?, ?, ?, ?)", sku_rows)
        conn.executemany("INSERT INTO daily_demand VALUES (?, ?, ?, ?, ?)", demand_rows)
        conn.executemany(
            "INSERT INTO inventory_snapshots VALUES (?, ?, ?, ?, ?, ?)", inventory_rows
        )
        conn.executemany(
            "INSERT INTO supplier_deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?)", delivery_rows
        )
        conn.commit()

    dem_arr = np.asarray(real_demands_all, dtype=np.float64)
    prc_arr = np.asarray(real_prices_all, dtype=np.float64)
    stats: dict[str, Any] = {
        "source": "UCI Machine Learning Repository — Online Retail II (ID 502)",
        "url": UCI_ONLINE_RETAIL_II_URL,
        "license": "CC BY 4.0",
        "db_path": str(db_path),
        "num_skus": len(sku_rows),
        "calendar_days": total_calendar_days,
        "date_start": min_date.isoformat(),
        "date_end": max_date.isoformat(),
        "total_daily_rows": len(demand_rows),
        "supplier_deliveries_simulated": len(delivery_rows),
        "zero_demand_day_rate_pct": round(100.0 * zero_day_count / max(len(demand_rows), 1), 2),
        "demand_mean": round(float(np.mean(dem_arr)), 2),
        "demand_median": round(float(np.median(dem_arr)), 2),
        "demand_p90": round(float(np.percentile(dem_arr, 90)), 2),
        "demand_max": round(float(np.max(dem_arr)), 2),
        "price_min": round(float(np.min(prc_arr)), 2),
        "price_median": round(float(np.median(prc_arr)), 2),
        "price_max": round(float(np.max(prc_arr)), 2),
        "sample_skus": [
            {"sku_id": f"UCI-{s}", "description": descriptions.get(s, "")} for s in ranked_skus[:5]
        ],
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build real public retail SQLite database from UCI Online Retail II."
    )
    parser.add_argument("--raw-zip", type=Path, default=Path("data/online_retail_ii.zip"))
    parser.add_argument("--raw-xlsx", type=Path, default=Path("data/online_retail_II.xlsx"))
    parser.add_argument("--db-path", type=Path, default=Path("data/supply_chain_real.db"))
    parser.add_argument("--num-skus", type=int, default=30)
    parser.add_argument(
        "--stats-out", type=Path, default=Path("benchmarks/results/real_data_stats.json")
    )
    args = parser.parse_args()

    download_and_extract_dataset(args.raw_zip, args.raw_xlsx)
    stats = build_real_sqlite_db(
        xlsx_path=args.raw_xlsx,
        db_path=args.db_path,
        num_skus=args.num_skus,
    )
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Real retail database ready: %s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
