import logging
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from model_selection import predict, select_and_evaluate, simulate_policy
from sklearn.metrics import mean_absolute_error


# Configuration
DB_PATH = Path(__file__).resolve().parents[1] / "Data" / "ecommerce_data.db"
FORECAST_WEEKS = 12
TEST_WEEKS = 12
TOP_N_PRODUCTS = None  # Set to None to process all products
MIN_HISTORY_WEEKS = 24
Z_SCORE_95 = 1.645
OUTPUT_TABLE = "predicted_inventory_forecast"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


WEEKLY_AGG_SQL = """
WITH clean_sales AS (
  SELECT
    order_id,
    date(date) AS date,
    COALESCE(CAST(customer_id AS TEXT), 'Unknown') AS customer_id,
    product_id,
    quantity,
    promotion_applied
  FROM sales_transactions
  WHERE quantity IS NOT NULL
),
weekly AS (
  SELECT
    s.product_id,
    date(s.date, '-6 days', 'weekday 1') AS week_start,
    SUM(s.quantity) AS total_quantity_sold,
    SUM(s.quantity * p.unit_price) AS total_revenue,
    SUM(s.quantity * (p.unit_price - p.unit_cost)) AS total_profit,
    CASE
      WHEN SUM(CASE WHEN s.promotion_applied = 1 THEN s.quantity ELSE 0 END) = 0 THEN NULL
      ELSE SUM(CASE WHEN s.promotion_applied = 1 THEN s.quantity * p.unit_price ELSE 0 END) * 1.0
           / SUM(CASE WHEN s.promotion_applied = 1 THEN s.quantity ELSE 0 END)
    END AS avg_price_discount
  FROM clean_sales s
  JOIN products p USING (product_id)
  GROUP BY s.product_id, week_start
)
SELECT
  product_id,
  week_start,
  total_quantity_sold,
  total_revenue,
  total_profit,
  avg_price_discount,
  AVG(total_quantity_sold) OVER (
    PARTITION BY product_id
    ORDER BY week_start
    ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
  ) AS rolling_4wk_avg
FROM weekly
ORDER BY product_id, week_start;
"""


def load_inventory_status(connection: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT product_id, current_stock_level, lead_time_days FROM inventory_status",
        connection,
    )


def normalize_weekly_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "week_start_date" in df.columns:
        df = df.rename(columns={"week_start_date": "ds"})
    elif "week_start" in df.columns:
        df = df.rename(columns={"week_start": "ds"})

    if "total_quantity_sold" in df.columns:
        df = df.rename(columns={"total_quantity_sold": "y"})

    if "ds" not in df.columns or "y" not in df.columns:
        raise ValueError("weekly sales DataFrame must contain 'ds' and 'y' columns")

    df["ds"] = pd.to_datetime(df["ds"])
    return df


def select_products(df: pd.DataFrame, top_n: int | None = TOP_N_PRODUCTS) -> list[int]:
    product_ranking = df.groupby("product_id")["y"].sum().sort_values(ascending=False)
    if top_n is None:
        return product_ranking.index.tolist()
    return product_ranking.head(top_n).index.tolist()


def create_prophet_model() -> Prophet:
    model = Prophet(
        weekly_seasonality=False,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="additive",
    )
    return model


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> tuple[float, float]:
    mae = mean_absolute_error(actual, predicted)
    nonzero_mask = actual != 0
    if nonzero_mask.any():
        mape = np.mean(np.abs((actual[nonzero_mask] - predicted[nonzero_mask]) / actual[nonzero_mask])) * 100
    else:
        mape = float("nan")
    return mae, mape


def compute_inventory_metrics(quantity_series: pd.Series, lead_time_days: int) -> dict[str, float]:
    avg_daily_demand = quantity_series.mean() / 7.0
    sigma_d = quantity_series.std(ddof=0) / math.sqrt(7.0)
    safety_stock = Z_SCORE_95 * math.sqrt(lead_time_days) * sigma_d
    reorder_point = avg_daily_demand * lead_time_days + safety_stock
    return {
        "avg_daily_demand": avg_daily_demand,
        "sigma_d": sigma_d,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
    }


def build_forecast_for_product(
    product_df: pd.DataFrame,
    inventory_row: pd.Series,
    forecast_weeks: int = FORECAST_WEEKS,
    test_weeks: int = TEST_WEEKS,
) -> pd.DataFrame:
    observation_end = product_df.attrs.get("observation_end")
    product_df = product_df.sort_values("ds").reset_index(drop=True)
    if observation_end is not None:
        product_df.attrs["observation_end"] = observation_end
    if len(product_df) < test_weeks + 4:
        raise ValueError(
            f"Product {product_df['product_id'].iloc[0]} has only {len(product_df)} weeks; need at least {test_weeks + 4} weeks"
        )

    train_df = product_df.iloc[:-test_weeks].copy()
    test_df = product_df.iloc[-test_weeks:].copy()

    selected, scores, test_predictions, baseline = select_and_evaluate(product_df, test_weeks, create_prophet_model)
    actual_series = test_df["y"].reset_index(drop=True)
    mae, mape = compute_metrics(actual_series, pd.Series(test_predictions))
    cutoff = product_df.attrs.get("observation_end")
    if cutoff is None:
        cutoff = pd.Timestamp(product_df["ds"].max()) + pd.DateOffset(days=6)
    cutoff = pd.Timestamp(cutoff)
    all_dates = pd.date_range(pd.Timestamp(product_df["ds"].max()) + pd.DateOffset(weeks=1),
                              periods=forecast_weeks + 1, freq="W-MON")
    # Predict from the last complete week, including any skipped partial week.
    all_predictions = predict(product_df, all_dates, selected, create_prophet_model)
    forecast = pd.DataFrame({"ds": all_dates, "Forecasted_Demand": all_predictions})
    forecast = forecast.loc[forecast["ds"] > cutoff].head(forecast_weeks).copy()
    forecast["Forecasted_Demand"] = forecast["Forecasted_Demand"].round(2)
    inventory_metrics = compute_inventory_metrics(product_df["y"], inventory_row["lead_time_days"])
    lead = int(inventory_row["lead_time_days"])
    remaining = lead
    lead_demand = 0.0
    for weekly in forecast["Forecasted_Demand"]:
        days = min(7, remaining)
        lead_demand += weekly * days / 7
        remaining -= days
        if remaining == 0:
            break
    if remaining:
        raise ValueError("Lead time exceeds forecast horizon")
    inventory_metrics["reorder_point"] = lead_demand + inventory_metrics["safety_stock"]
    actual = actual_series.to_numpy()
    pred = test_predictions
    absolute = np.abs(actual - pred)
    denom = np.abs(actual).sum()
    evaluation = {"rmse": float(np.sqrt(np.mean((actual-pred)**2))),
                  "wape": float(100*absolute.sum()/denom) if denom else np.nan,
                  "baseline_mae": float(np.mean(np.abs(actual-baseline))),
                  "test_absolute_error": float(absolute.sum()),
                  "test_actual_volume": float(denom),
                  "test_count": len(actual)}

    evaluation["selected_model"] = selected
    for name, score in scores.items():
        evaluation["validation_mae_" + name] = score
    # Compare policies on the untouched test using identical initial stock and buffer.
    test_buffer = compute_inventory_metrics(train_df["y"], lead)["safety_stock"]
    initial = float(train_df["y"].mean() * max(1, math.ceil(lead / 7)) + test_buffer)
    for prefix, predictions in [("selected", pred), ("baseline", baseline)]:
        for key, value in simulate_policy(actual, predictions, lead, initial, test_buffer).items():
            evaluation["sim_" + prefix + "_" + key] = value
    evaluation["bulk_like_weeks"] = int((product_df["y"] > 100).sum())
    history_rows = product_df.copy()
    history_rows["Forecasted_Demand"] = np.nan
    history_rows["lead_time_days"] = inventory_row["lead_time_days"]
    history_rows["current_stock_level"] = inventory_row["current_stock_level"]
    history_rows["sigma_d"] = inventory_metrics["sigma_d"]
    history_rows["avg_daily_demand"] = inventory_metrics["avg_daily_demand"]
    history_rows["safety_stock"] = inventory_metrics["safety_stock"]
    history_rows["reorder_point"] = inventory_metrics["reorder_point"]
    history_rows["mae"] = mae
    history_rows["mape"] = mape
    history_rows["period"] = "history"
    history_rows["is_forecast"] = False

    forecast_rows = pd.DataFrame(
        {
            "product_id": inventory_row["product_id"],
            "ds": forecast["ds"],
            "total_quantity_sold": np.nan,
            "total_revenue": np.nan,
            "total_profit": np.nan,
            "avg_price_discount": np.nan,
            "rolling_4wk_avg": np.nan,
            "Forecasted_Demand": forecast["Forecasted_Demand"],
            "lead_time_days": inventory_row["lead_time_days"],
            "current_stock_level": inventory_row["current_stock_level"],
            "sigma_d": inventory_metrics["sigma_d"],
            "avg_daily_demand": inventory_metrics["avg_daily_demand"],
            "safety_stock": inventory_metrics["safety_stock"],
            "reorder_point": inventory_metrics["reorder_point"],
            "mae": mae,
            "mape": mape,
            "period": "forecast",
            "is_forecast": True,
        }
    )

    result = pd.concat([history_rows, forecast_rows], ignore_index=True)
    result["total_quantity_sold"] = result["y"]
    result["lead_time_demand"] = lead_demand
    stock = float(inventory_row["current_stock_level"])
    rop = inventory_metrics["reorder_point"]
    result["Inventory_Status"] = "Critical" if stock < rop else ("Warning" if stock < 1.5 * rop else "Healthy")
    for key, value in evaluation.items():
        result[key] = value
    return result


def write_forecast_to_db(connection: sqlite3.Connection, df: pd.DataFrame) -> None:
    df.to_sql(OUTPUT_TABLE, connection, if_exists="replace", index=False)
    logger.info("Wrote %d rows to '%s'", len(df), OUTPUT_TABLE)


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}")

    with sqlite3.connect(DB_PATH) as conn:
        weekly_sales = pd.read_sql_query(WEEKLY_AGG_SQL, conn)
        inventory = load_inventory_status(conn)
        products = pd.read_sql_query("SELECT * FROM products", conn)
        bounds = conn.execute("SELECT MIN(date), MAX(date) FROM sales_transactions").fetchone()

    weekly_sales = normalize_weekly_columns(weekly_sales)
    required_columns = {
        "product_id",
        "ds",
        "y",
        "total_revenue",
        "total_profit",
        "avg_price_discount",
        "rolling_4wk_avg",
    }
    missing_columns = required_columns - set(weekly_sales.columns)
    if missing_columns:
        raise ValueError(f"Missing required weekly sales columns: {missing_columns}")

    # Exclude incomplete boundary weeks; fill missing complete weeks with zero observed sales.
    start = pd.Timestamp(bounds[0])
    end = pd.Timestamp(bounds[1])
    first = start + pd.Timedelta(days=(-start.weekday()) % 7)
    last = end - pd.Timedelta(days=(end.weekday() - 6) % 7 + 6)
    weeks = pd.date_range(first, last, freq="W-MON")
    if len(weeks) < MIN_HISTORY_WEEKS:
        raise ValueError("Insufficient complete weekly history")
    idx = pd.MultiIndex.from_product([inventory["product_id"], weeks], names=["product_id", "ds"])
    weekly_sales = weekly_sales.set_index(["product_id", "ds"]).reindex(idx).reset_index()
    for col in ["y", "total_revenue", "total_profit"]:
        weekly_sales[col] = weekly_sales[col].fillna(0)
    weekly_sales["rolling_4wk_avg"] = weekly_sales.groupby("product_id")["y"].transform(lambda x: x.rolling(4, min_periods=1).mean())
    selected_products = select_products(weekly_sales, TOP_N_PRODUCTS)
    logger.info("Selected %d products for forecasting", len(selected_products))

    consolidated = []
    for product_id in selected_products:
        product_df = weekly_sales[weekly_sales["product_id"] == product_id].copy()
        if product_df.empty:
            logger.warning("No weekly data for product_id %s", product_id)
            continue

        product_df.attrs["observation_end"] = end
        inventory_row = inventory[inventory["product_id"] == product_id]
        if inventory_row.empty:
            logger.warning("Missing inventory row for product_id %s", product_id)
            continue
        inventory_row = inventory_row.iloc[0]

        try:
            product_consolidated = build_forecast_for_product(product_df, inventory_row)
            consolidated.append(product_consolidated)
            logger.info("Processed product_id %s with %d history rows and %d forecast rows",
                        product_id,
                        len(product_df),
                        FORECAST_WEEKS,
                        )
        except Exception as exc:
            logger.exception("Skipping product_id %s due to error: %s", product_id, exc)

    if len(consolidated) != len(selected_products):
        raise RuntimeError("One or more products failed; refusing to publish incomplete output")
    if not consolidated:
        raise RuntimeError("No forecasts were generated")

    forecast_df = pd.concat(consolidated, ignore_index=True)
    forecast_df = forecast_df.sort_values(["product_id", "ds"]) 

    forecast_df = forecast_df.merge(products[["product_id", "product_name", "category"]], on="product_id", how="left", validate="many_to_one")
    # Validate future dates before publishing.
    future = forecast_df[forecast_df["is_forecast"]]
    assert future.groupby("product_id").size().eq(FORECAST_WEEKS).all()
    assert future["ds"].min() > end
    # Write results back to SQLite
    with sqlite3.connect(DB_PATH) as conn:
        write_forecast_to_db(conn, forecast_df)

    forecast_df.to_csv(DB_PATH.parent / "predicted_inventory_forecast.csv", index=False)
    forecast_df.to_csv(DB_PATH.parent / "final_dashboard_data.csv", index=False)
    report_cols = ["product_id", "mae", "mape", "rmse", "wape", "baseline_mae", "test_absolute_error", "test_actual_volume", "test_count", "selected_model", "bulk_like_weeks"]
    report_cols += [c for c in forecast_df if c.startswith(("validation_mae_", "sim_"))]
    report = forecast_df.drop_duplicates("product_id")[report_cols]
    report[["product_id"] + [c for c in report if c.startswith("sim_")]].to_csv(DB_PATH.parent / "inventory_simulation.csv", index=False)
    report.to_csv(DB_PATH.parent / "model_evaluation.csv", index=False)
    logger.info("Forecasting completed successfully")
    


if __name__ == "__main__":
    main()
