# Deploying Market Pilot on Snowflake Data Cloud

This guide explains how to deploy and run the **Market Pilot AI Quant Trading Platform** entirely within the **Snowflake Data Cloud**, utilizing:
1. **Snowflake Tables & Internal Stages**: Centralized storage for multi-asset OHLCV data, feature stores, and model weights (`@MODELS_STAGE`).
2. **Snowpark Python Compute**: In-database feature engineering, volatility calculations, and inference executed directly inside virtual warehouses (`QUANT_WH`).
3. **Streamlit in Snowflake (SiS)**: Hosting the institutional executive terminal natively inside Snowflake Snowsight with zero external servers.

---

## 🏛️ Snowflake Architecture Overview

```
                      [ Historical OHLCV Stream ] (Equities & Crypto)
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────────┐
       │                   SNOWFLAKE DATA CLOUD                      │
       │                                                             │
       │  [ Snowflake Storage ]                                      │
       │  ├── Table: MARKET_OHLCV (Clustered on Symbol, Date)        │
       │  ├── Table: ENGINEERED_FEATURES (20+ Stationary Signals)    │
       │  ├── Table: PORTFOLIO_NAV (Daily Equity Trajectories)       │
       │  ├── Table: TRADE_JOURNAL (Audit Logs & Interventions)      │
       │  └── Stage: @MODELS_STAGE (ppo_agent.zip, scaler.pkl)       │
       │                                                             │
       │  [ Snowpark Virtual Warehouse (QUANT_WH) ]                  │
       │  ├── In-Database Feature Engineering (Window Functions)     │
       │  ├── Risk Management Circuit Breakers                       │
       │  └── PPO Policy Inference Stored Procedures                 │
       │                                                             │
       │  [ Streamlit in Snowflake (SiS) ]                           │
       │  └── Native Executive Multi-Asset Terminal Dashboard        │
       │      (Direct session query, zero port exposure, SSO secure) │
       └─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Step-by-Step Deployment Guide

### Step 1: Run the Snowflake DDL Initialization Script
1. Log into your **Snowflake Snowsight Console**.
2. Open a new **SQL Worksheet**.
3. Copy and run the script [`snowflake/setup_snowflake.sql`](file:///d:/Market_pilot/snowflake/setup_snowflake.sql):
   - Creates the `QUANT_WH` compute warehouse (auto-suspends after 60s to save cost).
   - Creates the `MARKET_PILOT_DB` database and `QUANT_STRATEGY` schema.
   - Sets up internal stages: `@DATA_STAGE` and `@MODELS_STAGE`.
   - Creates `MARKET_OHLCV`, `ENGINEERED_FEATURES`, `PORTFOLIO_NAV`, `TRADE_JOURNAL`, and `BENCHMARK_SCORECARD` tables.

---

### Step 2: Upload Data & Trained Models to Snowflake Stages
From your local terminal, set your Snowflake environment variables:
```bash
export SNOWFLAKE_ACCOUNT="your_account_identifier"
export SNOWFLAKE_USER="your_username"
export SNOWFLAKE_PASSWORD="your_password"
export SNOWFLAKE_WAREHOUSE="QUANT_WH"
export SNOWFLAKE_DATABASE="MARKET_PILOT_DB"
export SNOWFLAKE_SCHEMA="QUANT_STRATEGY"
```

Run the connector script to upload historical OHLCV data and model checkpoints:
```python
from pathlib import Path
import pandas as pd
from snowflake.snowflake_connector import SnowflakeQuantConnector

# Initialize connector
connector = SnowflakeQuantConnector()

# 1. Upload cached historical OHLCV data
spy_df = pd.read_csv("data/raw/SPY_2019-01-01_2024-06-30.csv", index_col=0)
connector.upload_ohlcv(spy_df, symbol="SPY")

# 2. Stage trained PPO weights and regime models
connector.upload_model_artifacts(models_dir=Path("models"))
connector.close()
```

Verify staged models in Snowflake:
```sql
LIST @MODELS_STAGE;
```

---

### Step 3: Run In-Database Snowpark Transformations
Execute feature calculations and volatility metrics directly inside Snowflake compute without pulling data locally:
```bash
python snowflake/snowpark_pipeline.py
```
This leverages Snowflake's parallelized virtual warehouses (`QUANT_WH`) using Snowpark window functions for maximum query speed.

---

### Step 4: Deploy Executive Dashboard in Streamlit in Snowflake (SiS)
Snowflake allows you to run Streamlit apps natively inside your Snowflake account:

1. In **Snowsight**, navigate to **Projects** $\rightarrow$ **Streamlit**.
2. Click **+ Streamlit App**.
3. Set:
   - **App Name**: `Market_Pilot_Executive_Terminal`
   - **Warehouse**: `QUANT_WH`
   - **App Location**: Database `MARKET_PILOT_DB`, Schema `QUANT_STRATEGY`.
4. Click **Create**.
5. Replace the template code with the contents of [`snowflake/streamlit_in_snowflake.py`](file:///d:/Market_pilot/snowflake/streamlit_in_snowflake.py).
6. Under **Packages** (or the left package management panel), upload/verify the [`snowflake/environment.yml`](file:///d:/Market_pilot/snowflake/environment.yml) file:
   - `python=3.10`
   - `snowflake-snowpark-python`
   - `plotly`
   - `pandas`
   - `numpy`
   - `scikit-learn`
7. Click **Run**.

The dashboard will open directly inside your Snowflake browser window, with real-time access to your Snowflake tables and models!

---

## 🔒 Enterprise Benefits of Running on Snowflake
- **Zero Local Server Overhead**: Streamlit in Snowflake runs on managed infrastructure with enterprise Single Sign-On (SSO) and Role-Based Access Control (RBAC).
- **Auto-Suspending Compute**: The `QUANT_WH` warehouse automatically suspends when idle, reducing cloud compute bills.
- **Data Governance**: All market feeds, execution logs, and proprietary neural network weights stay within your secure Snowflake security perimeter.
