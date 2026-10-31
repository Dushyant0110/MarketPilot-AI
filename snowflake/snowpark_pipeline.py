"""Snowpark Quantitative Pipeline
Executes technical feature transformations, volatility estimators,
and inference directly inside Snowflake's virtual compute warehouse (QUANT_WH).
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from snowflake.snowpark import Session
    from snowflake.snowpark.functions import col, lit, lag, avg, stddev, sqrt
    from snowflake.snowpark.window import Window
    SNOWPARK_AVAILABLE = True
except ImportError:
    SNOWPARK_AVAILABLE = False


def run_snowpark_feature_pipeline(session: "Session", symbol: str = "SPY"):
    """Demonstrates in-database feature engineering using Snowpark Window functions."""
    print(f"[Snowpark] Executing in-database feature pipeline for {symbol}...")

    # Load OHLCV table from Snowflake
    ohlcv_df = session.table("MARKET_PILOT_DB.QUANT_STRATEGY.MARKET_OHLCV").filter(col("SYMBOL") == symbol)

    # Window definitions
    window_20 = Window.partition_by("SYMBOL").order_by("TIMESTAMP").rows_between(-19, 0)
    window_50 = Window.partition_by("SYMBOL").order_by("TIMESTAMP").rows_between(-49, 0)
    lag_1 = Window.partition_by("SYMBOL").order_by("TIMESTAMP")

    # In-database computation using virtual warehouse
    featured_df = ohlcv_df.with_column("PREV_CLOSE", lag(col("CLOSE"), 1).over(lag_1)) \
                          .with_column("RETURNS", (col("CLOSE") - col("PREV_CLOSE")) / col("PREV_CLOSE")) \
                          .with_column("SMA_20", avg(col("CLOSE")).over(window_20)) \
                          .with_column("SMA_50", avg(col("CLOSE")).over(window_50)) \
                          .with_column("VOLATILITY_20", stddev(col("RETURNS")).over(window_20) * sqrt(lit(252)))

    # Save directly to ENGINEERED_FEATURES table
    featured_df.write.mode("append").save_as_table("MARKET_PILOT_DB.QUANT_STRATEGY.ENGINEERED_FEATURES")
    print(f"[Snowpark] Successfully transformed and saved features into Snowflake table.")


if __name__ == "__main__":
    if not SNOWPARK_AVAILABLE:
        print("[Notice] snowflake-snowpark-python not installed locally. Run: pip install snowflake-snowpark-python")
    else:
        print("[Snowpark] Ready for connection.")
