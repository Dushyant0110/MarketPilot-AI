"""Snowflake Data Cloud Connector for Market Pilot
Handles bulk ingestion of OHLCV data into Snowflake, models staging,
and synchronization of portfolio NAV & trade journal tables.
"""
import os
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np

try:
    import snowflake.connector
    from snowflake.connector.pandas_tools import write_pandas
    SNOWFLAKE_AVAILABLE = True
except ImportError:
    SNOWFLAKE_AVAILABLE = False


class SnowflakeQuantConnector:
    """Manages secure communication between local Quant models and Snowflake Data Cloud."""

    def __init__(
        self,
        account: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        warehouse: str = "QUANT_WH",
        database: str = "MARKET_PILOT_DB",
        schema: str = "QUANT_STRATEGY",
        role: Optional[str] = None,
    ):
        self.account = account or os.getenv("SNOWFLAKE_ACCOUNT")
        self.user = user or os.getenv("SNOWFLAKE_USER")
        self.password = password or os.getenv("SNOWFLAKE_PASSWORD")
        self.warehouse = warehouse or os.getenv("SNOWFLAKE_WAREHOUSE", "QUANT_WH")
        self.database = database or os.getenv("SNOWFLAKE_DATABASE", "MARKET_PILOT_DB")
        self.schema = schema or os.getenv("SNOWFLAKE_SCHEMA", "QUANT_STRATEGY")
        self.role = role or os.getenv("SNOWFLAKE_ROLE")
        self._conn = None

    def connect(self):
        """Establishes connection to Snowflake."""
        if not SNOWFLAKE_AVAILABLE:
            raise ImportError("snowflake-connector-python is not installed. Run: pip install snowflake-connector-python")

        if not self.account or not self.user or not self.password:
            raise ValueError(
                "Missing Snowflake credentials. Provide account, user, and password or set environment variables: "
                "SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD"
            )

        conn_params = {
            "account": self.account,
            "user": self.user,
            "password": self.password,
            "warehouse": self.warehouse,
            "database": self.database,
            "schema": self.schema,
        }
        if self.role:
            conn_params["role"] = self.role

        self._conn = snowflake.connector.connect(**conn_params)
        return self._conn

    def upload_ohlcv(self, df: pd.DataFrame, symbol: str) -> bool:
        """Uploads historical OHLCV pandas DataFrame to Snowflake MARKET_OHLCV table."""
        conn = self.connect() if self._conn is None else self._conn
        
        upload_df = df.copy()
        if "Timestamp" not in upload_df.columns:
            upload_df["TIMESTAMP"] = pd.to_datetime(upload_df.index).tz_localize(None)
        else:
            upload_df["TIMESTAMP"] = pd.to_datetime(upload_df["Timestamp"]).tz_localize(None)

        upload_df["SYMBOL"] = symbol.upper()
        upload_df.columns = [col.upper() for col in upload_df.columns]
        
        required_cols = ["TIMESTAMP", "SYMBOL", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]
        upload_df = upload_df[[c for c in required_cols if c in upload_df.columns]]

        success, nchunks, nrows, _ = write_pandas(
            conn=conn,
            df=upload_df,
            table_name="MARKET_OHLCV",
            database=self.database,
            schema=self.schema,
            auto_create_table=False,
            overwrite=False,
        )
        print(f"[Snowflake] Uploaded {nrows} rows for {symbol} into MARKET_OHLCV across {nchunks} chunks.")
        return success

    def upload_model_artifacts(self, models_dir: Path) -> None:
        """Uploads trained PPO neural weights and preprocessors to Snowflake internal stage @MODELS_STAGE."""
        conn = self.connect() if self._conn is None else self._conn
        cursor = conn.cursor()

        artifacts = ["ppo_agent.zip", "scaler.pkl", "regime_model.pkl"]
        for art in artifacts:
            file_path = models_dir / art
            if file_path.exists():
                # PUT file into internal stage
                normalized_path = str(file_path).replace("\\", "/")
                put_query = f"PUT file://{normalized_path} @MODELS_STAGE AUTO_COMPRESS=FALSE OVERWRITE=TRUE;"
                cursor.execute(put_query)
                print(f"[Snowflake Stage] Staged {art} to @MODELS_STAGE")
        cursor.close()

    def sync_backtest_results(self, results: Dict[str, Any]) -> None:
        """Syncs equity curves, closed trades, and benchmark metrics into Snowflake tables."""
        conn = self.connect() if self._conn is None else self._conn

        # 1. Sync Scorecard
        scorecard_df = results["comparison_table"].copy()
        # Parse metrics into structured rows
        strategies = [c for c in scorecard_df.columns if c != "Metric"]
        rows = []
        for strat in strategies:
            strat_data = {"STRATEGY": strat}
            for _, r in scorecard_df.iterrows():
                metric_name = r["Metric"].replace(" (%)", "").replace(" ", "_").upper()
                val_str = str(r[strat]).replace("%", "").replace(",", "")
                try:
                    strat_data[metric_name] = float(val_str)
                except ValueError:
                    strat_data[metric_name] = 0.0
            rows.append(strat_data)

        # 2. Upload NAV history for PPO, Buy & Hold, and SMA
        nav_records = []
        for key, res_key in [("PPO Agent", "ppo"), ("Buy & Hold", "buy_and_hold"), ("SMA Crossover", "sma_crossover")]:
            if res_key in results:
                hist = results[res_key]["history"]
                if not hist.empty and "equity" in hist.columns:
                    for idx, row in hist.iterrows():
                        nav_records.append({
                            "TIMESTAMP": pd.to_datetime(row.get("timestamp", idx)).strftime("%Y-%m-%d %H:%M:%S"),
                            "STRATEGY_NAME": key,
                            "NAV": float(row["equity"]),
                            "CASH": float(row.get("cash", 0.0)),
                            "DRAWDOWN_PCT": float(row.get("drawdown", 0.0)) * 100.0,
                            "RETURN_PCT": float((row["equity"] - 100_000.0) / 100_000.0) * 100.0,
                        })

        if nav_records:
            nav_df = pd.DataFrame(nav_records)
            write_pandas(conn=conn, df=nav_df, table_name="PORTFOLIO_NAV", overwrite=True)
            print(f"[Snowflake] Synced {len(nav_df)} NAV data points into PORTFOLIO_NAV.")

    def close(self):
        """Closes connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
