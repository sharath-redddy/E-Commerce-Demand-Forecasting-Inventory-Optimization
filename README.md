# E-Commerce Demand Forecasting & Inventory Optimization

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57.svg)
![Forecasting](https://img.shields.io/badge/Forecasting-Facebook%20Prophet-orange.svg)
![Visualization](https://img.shields.io/badge/Visualization-Tableau-E97627.svg)
![Analytics](https://img.shields.io/badge/Domain-Retail%20Analytics-success.svg)

## Overview

An end-to-end retail analytics project that transforms historical e-commerce transactions into demand forecasts and inventory planning decisions.

The solution uses **Python, SQLite, SQL, Facebook Prophet, and Tableau** to generate realistic retail data, forecast weekly demand for individual products, calculate inventory control metrics, identify products needing attention, and present insights through an executive dashboard.

Unlike a standard forecasting project, this workflow connects forecast output directly to replenishment decisions through **Safety Stock**, **Reorder Point**, and **Inventory Risk Classification**.

---

## Business Problem

Retail businesses must balance two costly risks:

- **Stockouts** that lead to lost revenue and poor customer experience.
- **Overstocking** that increases storage and working-capital costs.

This project addresses those risks by forecasting future product demand and translating the forecast into practical inventory recommendations.

---

## Project Objectives

- Generate a realistic multi-year e-commerce dataset.
- Store transactional and inventory data in a relational SQLite database.
- Aggregate product sales into weekly demand series using SQL.
- Forecast demand for the next 12 weeks using validation-selected models.
- Calculate inventory planning metrics including safety stock and reorder point.
- Classify products as Healthy, Warning, or Critical.
- Build an executive Tableau dashboard for retail and supply-chain decision support.

---

## End-to-End Workflow

```text
Synthetic Retail Data Generation
            │
            ▼
SQLite Relational Database
            │
            ▼
SQL Weekly Sales Aggregation
            │
            ▼
Product-Level Demand Forecasting
            │
            ▼
Inventory Optimization Logic
            │
            ▼
Tableau Executive Dashboard
```

---

## Tech Stack

| Area | Tools and Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Querying | SQL |
| Forecasting | Prophet, Robust Prophet, Moving Average, Seasonal Naive, Exponential Smoothing |
| Model Evaluation | Scikit-learn, MAE, MAPE, RMSE, WAPE |
| Visualization | Tableau |
| Version Control and CI | Git, GitHub, GitHub Actions, pytest |

---

## Repository Structure

```text
Data/                 SQLite database and generated CSV exports
Scripts/              Data generator and forecasting engine
Dashboard/            Packaged Tableau workbook (.twbx) and legacy .twb
Images/               Final dashboard screenshot
tests/                Regression tests
run_pipeline.py       End-to-end pipeline runner
requirements.txt      Python dependencies
```

## Dataset Summary

The project creates a synthetic but business-realistic retail dataset with:

- **3 years** of data from January 2023 to December 2025
- **120 products**
- **5,000 customers**
- **50,000+ transactions**
- Seasonal demand spikes during November and December
- Lower demand during January and February
- Promotions
- Bulk-order outliers
- Missing-value scenarios
- Product stockout periods
- Product-level current inventory and lead-time data

### Database Tables

| Table | Description |
|---|---|
| `customers` | Customer master data, including country and acquisition channel |
| `products` | Product catalog with category, unit cost, and unit price |
| `sales_transactions` | Transaction-level sales data with quantity and promotion flag |
| `inventory_status` | Current stock level and supplier lead time for each product |
| `predicted_inventory_forecast` | Historical demand, forecast output, and inventory planning metrics |

---

## Phase 1 — Data Generation and SQL Setup

A Python data generator creates the transactional database and simulates realistic retail behavior.

### Key Data Engineering Features

- Relational SQLite database design
- Customer, product, transaction, and inventory tables
- Seasonal sales behavior
- Promotion flags
- Bulk order anomalies
- Null values for data quality handling
- Product stockout events

---

## Phase 2 — Demand Forecasting and Inventory Optimization

### Demand Forecasting

Sales transactions are aggregated into weekly demand at the product level.

For every product, the forecasting pipeline:

1. Sorts historical weekly demand.
2. Creates training and testing periods.
3. Compares five candidates on the validation period and selects the lowest-MAE model.
4. Produces a 12-week forward forecast.
5. Calculates MAE, MAPE, RMSE and WAPE on a 12-week holdout, compares against a four-week historical mean baseline, then refits on all complete historical weeks.
6. Saves results to the SQLite forecast output table.

### Inventory Optimization Metrics

The pipeline calculates:

- Average Daily Demand
- Demand Variability
- Safety Stock
- Reorder Point
- Lead-Time Demand

### Inventory Risk Classification

| Status | Business Meaning |
|---|---|
| 🟢 Healthy | Current stock is at least 1.5 times the reorder point |
| 🟠 Warning | Current stock is at least the reorder point but below 1.5 times the reorder point |
| 🔴 Critical | Current stock is below the reorder point and requires immediate attention |

---

## Phase 3 — Tableau Dashboard and Business Insights

The Tableau dashboard is designed for retail managers, demand planners, and supply-chain stakeholders.

### Dashboard Preview

![Final Tableau dashboard](Images/Dashboard.png)

[Download the packaged Tableau workbook](Dashboard/E-Commerce%20Demand%20Forecasting.twbx) (recommended; the legacy `.twb` is retained as source history and may not open in Tableau Public).

### Executive KPI Layer

- Total Revenue
- Total Profit
- Forecast Demand
- Products Requiring Attention
- Forecast Horizon
- Products Forecasted

### Sales and Forecasting Analytics

- Revenue Trend
- Actual Sales vs 12-Week Demand Forecast
- Top 15 Revenue-Generating Products

### Inventory Optimization Analytics

- Inventory Status Donut
- Inventory Risk Matrix
- Reorder Action Table
- Product-level stock risk monitoring

---

## Previous dashboard results (before pipeline correction)

| Metric | Result |
|---|---:|
| Revenue Analysed | ₹99.2 Million |
| Profit Analysed | ₹41.8 Million |
| Products Forecasted | 120 |
| Forecast Horizon | 12 Weeks |
| Products Requiring Attention | 38 |
| Critical Products Identified | 1 |

---

These figures are historical snapshot values, not validated results of the corrected pipeline. Regenerate the exports and refresh Tableau before using updated metrics. Revenue and profit are synthetic sales value and gross margin; currency is a presentation assumption, not a real financial result.

## Business Value

This solution helps retail teams:

- Plan replenishment more proactively.
- Identify products with potential stockout risk.
- Prioritize products requiring inventory attention.
- Connect demand forecasting with operational inventory decisions.
- Monitor revenue, profit, product performance, and inventory health from one dashboard.

---

## How to Run the Project

### Prerequisites

- Python 3.10 or later
- Git
- Tableau Desktop or Tableau Public
- A virtual environment is recommended

### 1. Clone the Repository

```bash
git clone https://github.com/sharath-redddy/E-Commerce-Demand-Forecasting-Inventory-Optimization.git
cd E-Commerce-Demand-Forecasting-Inventory-Optimization
```

### 2. Create and Activate a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the complete pipeline

From the repository root:

```bash
python run_pipeline.py
python -m pytest -q
```

The runner regenerates the seeded synthetic database, computes weekly sales, trains and evaluates models, refits them and exports:

- `Data/ecommerce_data.db`
- `Data/predicted_inventory_forecast.csv`
- `Data/final_dashboard_data.csv`
- `Data/model_evaluation.csv`
- `Data/inventory_simulation.csv`

Open the packaged `Dashboard/E-Commerce Demand Forecasting.twbx` in Tableau. To incorporate newly regenerated data, reconnect to `Data/final_dashboard_data.csv`, refresh the extract and save a new package. Verify forecast dates, KPI aggregation and inventory risk counts before updating the screenshot. Inventory measures repeat across product-week rows: use one value per product, not a sum across weeks.

### Methodology and limitations

- Weekly buckets begin Monday. Partial boundary weeks are excluded from model training; missing complete weeks are represented as zero observed sales. Zero sales during stockouts do not necessarily mean zero true demand.
- Prophet uses yearly seasonality; weekly seasonality is not identifiable from one observation per week. The final forecast starts after the raw observation cutoff.
- Holdout evaluation uses the last 12 complete historical weeks, with the preceding 12 weeks reserved for model selection. Baseline predictions are the mean of the preceding four training weeks. MAPE excludes zero actuals; WAPE is undefined if total actual demand is zero.
- Safety stock uses historical weekly variability converted to an approximate daily standard deviation under independent daily demand and fixed lead time assumptions. Reorder point uses prorated future weekly demand over supplier lead time plus safety stock. The first forecast week begins on the next Monday; this planning approximation omits any intervening partial week.
- Warning threshold is a configurable business convention (1.5 times reorder point), not a statistically validated threshold.
- Bulk orders remain in the source and evaluation targets; robust Prophet is a training-only capped candidate. Stockout-censored demand modelling requires further investigation. Promotion flags are not model regressors; the source has no actual discount amount.
- No real-world stockout reduction or cost savings have been demonstrated. This is a synthetic decision-support prototype, not a production replenishment system.

## Multi-model forecasting upgrade

Five candidates are compared per product: four-week moving average, seasonal naive (52 weeks), simple exponential smoothing (alpha 0.2), Prophet, and robust Prophet (training-only 95th percentile upper cap). The original synthetic data and raw evaluation targets are unchanged.

The last 24 complete weeks are divided into a 12-week validation period and a separate 12-week test within each run. Candidate selection minimizes validation MAE. The selected model and moving-average baseline are refitted on all pre-test history and scored on the final test; the selected model is subsequently refitted on full history for operational forecasts. Selection does not guarantee better test performance.

The model evaluation export includes selected_model, validation MAE for each candidate, and bulk_like_weeks (weeks with observed sales above 100 units, an illustrative diagnostic, not confirmed anomalies). Robust Prophet caps the training series only; other candidates retain raw data. The dashboard CSV preserves previous column names and adds model information.

### Inventory simulation

Data/inventory_simulation.csv compares the selected model and moving-average baseline on the same final test demand with identical starting stock and safety stock derived from pre-test data. Weekly review, rounded-up weekly fixed lead times, lost sales, fractional order quantities and no initial pipeline orders are assumed. A forecast-based order-up-to target covers lead time plus one review week, truncated at the end of the simulation. Results are illustrative, not a calibrated inventory cost optimization or proof of real-world savings.

### Automated checks

Run `python -m pytest -v` for six regression tests. GitHub Actions is configured to run tests on pushes and pull requests. A workflow configuration is not evidence of a successful run.

### Results status

The preceding Prophet-only local run reported 120 products, 1,440 future records, 20,160 combined records, MAE 19.65, WAPE 116.93%, baseline MAE 22.95 and 3 passing tests. These are user-reported local validation results before the multi-model upgrade; they do not describe the newly upgraded model. Regenerate outputs, inspect final holdout metrics and refresh Tableau before publishing new results.

### Latest multi-model local validation (reported by project owner)

| Metric | Result |
|---|---:|
| Products forecasted | 120 |
| Combined product-week records | 20,160 |
| Future product-week records | 1,440 |
| Forecast horizon | 12 weeks (2026-01-05 to 2026-03-23, week starts) |
| Forecast demand | 18,399.01 units |
| Synthetic revenue | 98,828,848.93 |
| Synthetic gross profit | 41,603,395.30 |
| Inventory status | 119 Healthy, 1 Critical |
| Mean MAE | 16.51 |
| Moving-average baseline MAE | 22.95 |
| Relative MAE improvement | 28.04% |
| Mean MAPE | 167.31% |
| Mean RMSE | 33.22 |
| Overall WAPE | 98.25% |
| Products strictly beating baseline | 51 of 120 |

Selected models: Robust Prophet 39, Moving Average 37, Exponential Smoothing 31, Prophet 9, Seasonal Naive 4.

| Simulated holdout inventory metric | Baseline | Selected models |
|---|---:|---:|
| Lost units | 8,236.65 | 7,994.44 |
| Served units | 15,967.35 | 16,209.56 |
| Fill rate | 65.97% | 66.97% |
| Average ending stock per product | 129.55 | 116.18 |
| Ordered units | 16,140.81 | 14,030.92 |

Local checks reported zero duplicate product-week rows, zero negative forecasts and exactly 12 future weeks per product. The reported 28.04% MAE reduction is relative to the baseline, not forecast accuracy. Absolute errors remain high, and the simulated inventory policy is not validated against real operations. Although model selection within this run uses a separate validation period, the same final holdout was previously inspected during project development; a new unseen dataset or prospective test is necessary for a truly independent final assessment. These metrics come from the owner's local run. The regenerated CSVs, packaged workbook and updated screenshot were published in commit `662a103`; the dashboard KPI values were checked against the local results during development. The package has not been independently reopened by this review, and the latest local test output has not been supplied. The earlier multi-model GitHub Actions run completed successfully.

## Skills Demonstrated

- Data Engineering
- Synthetic Data Generation
- Relational Database Design
- SQL Aggregation
- Data Cleaning
- Time-Series Forecasting
- Demand Planning
- Inventory Optimization
- Supply Chain Analytics
- Tableau Dashboard Development
- KPI Design
- Business Storytelling
- Git and GitHub

---

## Future Enhancements

- Extend the existing five-model benchmark with XGBoost, LightGBM or ARIMA.
- Add model monitoring and automated retraining.
- Add supplier-level lead-time analysis.
- Integrate a cloud data warehouse such as BigQuery.
- Build a Streamlit application for operational users.
- Replace synthetic data with real ERP, POS, or e-commerce platform data.

---


## Final Outcome

This project demonstrates how a retail analytics workflow can move beyond simple sales reporting. It uses predictive demand signals to support inventory planning decisions, helping stakeholders identify what to replenish, when to act, and where inventory risk is concentrated.
