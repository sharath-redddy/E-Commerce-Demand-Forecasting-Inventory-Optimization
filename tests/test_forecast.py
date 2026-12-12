import sys
from pathlib import Path
import sqlite3
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))
from forecast_inventory import build_forecast_for_product, compute_inventory_metrics, WEEKLY_AGG_SQL

def test_constant_demand():
    result = compute_inventory_metrics(pd.Series([70, 70, 70]), 10)
    assert result["safety_stock"] == 0
    assert result["reorder_point"] == 100

def test_weekly_monday_boundary():
    with sqlite3.connect(":memory:") as conn:
        conn.executescript("""
        CREATE TABLE sales_transactions(order_id, date, customer_id, product_id, quantity, promotion_applied);
        CREATE TABLE products(product_id, unit_price, unit_cost);
        INSERT INTO products VALUES (1, 10, 5);
        INSERT INTO sales_transactions VALUES (1, '2025-01-06', 1, 1, 2, 0), (2, '2025-01-12', 1, 1, 3, 0);
        """)
        rows = pd.read_sql_query(WEEKLY_AGG_SQL, conn)
    assert len(rows) == 1
    assert rows.iloc[0]["week_start"] == "2025-01-06"
    assert rows.iloc[0]["total_quantity_sold"] == 5

def test_future_forecast_and_inventory():
    dates = pd.date_range("2023-01-02", periods=104, freq="W-MON")
    data = pd.DataFrame({"product_id": 1, "ds": dates, "y": [20 + i % 5 for i in range(len(dates))]})
    data.attrs["observation_end"] = dates[-1] + pd.Timedelta(days=9)
    inventory = pd.Series({"product_id": 1, "current_stock_level": 0, "lead_time_days": 10})
    result = build_forecast_for_product(data, inventory)
    future = result[result["is_forecast"]]
    assert len(future) == 12
    assert future["ds"].min() > data.attrs["observation_end"]
    assert future["Forecasted_Demand"].ge(0).all()
    assert result["Inventory_Status"].eq("Critical").all()
    assert result["reorder_point"].iloc[0] == pytest.approx(result["lead_time_demand"].iloc[0] + result["safety_stock"].iloc[0])
    assert result["baseline_mae"].notna().all()
