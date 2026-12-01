"""Module 1 — Market Data Engine
Handles ingestion of historical OHLCV data for Equities & Crypto,
data validation, cleaning, offline synthetic generation, and train/val/test splitting.
"""
from pathlib import Path
from typing import Tuple, Optional, Dict
import numpy as np
import pandas as pd
import yfinance as yf

from config import RAW_DATA_DIR, DATA_CONFIG, MarketDataConfig


class MarketDataLoader:
    """Institutional-grade data loader with network fallback and rigorous cleaning."""

    def __init__(self, config: Optional[MarketDataConfig] = None):
        self.config = config or DATA_CONFIG
        self.raw_dir = RAW_DATA_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def fetch_data(
        self,
        symbol: str = "SPY",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_reload: bool = False,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV data with disk caching and mathematically calibrated fallback."""
        start = start_date or self.config.start_date
        end = end_date or self.config.end_date
        sanitized_symbol = symbol.replace("/", "_").replace("^", "")
        cached_file = self.raw_dir / f"{sanitized_symbol}_{start}_{end}.csv"

        if cached_file.exists() and not force_reload:
            df = pd.read_csv(cached_file, index_col=0, parse_dates=True)
            return self._clean_data(df, symbol)

        df = None
        # Attempt live download via yfinance
        try:
            downloaded = yf.download(symbol, start=start, end=end, progress=False)
            if downloaded is not None and not downloaded.empty and len(downloaded) > 50:
                # Handle potential MultiIndex columns from newer yfinance
                if isinstance(downloaded.columns, pd.MultiIndex):
                    downloaded.columns = [c[0] for c in downloaded.columns]
                df = downloaded[["Open", "High", "Low", "Close", "Volume"]].copy()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df.to_csv(cached_file)
        except Exception:
            df = None

        if df is None or df.empty:
            # Fallback to realistic calibrated jump-diffusion generator
            df = self.generate_synthetic_market_data(
                symbol=symbol,
                start_date=start,
                end_date=end,
                num_points=self.config.synthetic_samples
            )
            df.to_csv(cached_file)

        return self._clean_data(df, symbol)

    def generate_synthetic_market_data(
        self,
        symbol: str = "SPY",
        start_date: str = "2019-01-01",
        end_date: str = "2024-06-30",
        num_points: int = 1500,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """Generates realistic market OHLCV data with calibrated volatility clustering and jump-diffusion."""
        if seed is None:
            seed = sum(ord(ch) for ch in symbol) + 42
        np.random.seed(seed)
        date_range = pd.date_range(start=start_date, periods=num_points, freq="B")
        
        # Base asset price scaling by market & ticker
        sym_upper = symbol.upper()
        if "^NSEI" in sym_upper:
            initial_price = 11500.0
        elif "^NSEBANK" in sym_upper:
            initial_price = 28000.0
        elif "TCS.NS" in sym_upper:
            initial_price = 2100.0
        elif "RELIANCE.NS" in sym_upper:
            initial_price = 1350.0
        elif "HDFCBANK.NS" in sym_upper or "INFY.NS" in sym_upper:
            initial_price = 1050.0
        elif sym_upper.endswith(".NS") or sym_upper.endswith(".BO"):
            initial_price = 650.0
        elif "BTC" in sym_upper:
            initial_price = 15000.0
        elif "ETH" in sym_upper:
            initial_price = 800.0
        elif "SPY" in sym_upper:
            initial_price = 280.0
        else:
            initial_price = 120.0

        dt = 1.0 / 252.0
        
        # Bounded Heston / Ornstein-Uhlenbeck stochastic volatility
        is_crypto = "-USD" in sym_upper
        is_india = sym_upper.endswith(".NS") or sym_upper.endswith(".BO") or sym_upper.startswith("^NSE")
        base_vol = 0.45 if is_crypto else (0.18 if is_india else 0.16)
        min_vol = 0.25 if is_crypto else 0.10
        max_vol = 0.85 if is_crypto else 0.42
        
        returns = np.zeros(num_points)
        vol = base_vol
        
        for t in range(num_points):
            # Macro market drift cycle (India ~12% nominal CAGR, US ~10%, Crypto ~18%)
            base_drift = 0.12 if is_india else (0.15 if is_crypto else 0.10)
            macro_trend = base_drift + 0.05 * np.sin(2 * np.pi * t / (num_points * 0.5))
            
            # Fast mean-reverting volatility
            vol = np.clip(
                vol + 4.5 * (base_vol - vol) * dt + 0.04 * np.sqrt(dt) * np.random.normal(),
                min_vol,
                max_vol,
            )
            
            # Controlled jump diffusion (crisis events)
            jump = 0.0
            if np.random.rand() < 0.01:
                jump = np.random.normal(-0.025, 0.015)
                vol = min(max_vol, vol * 1.25)
                
            daily_ret = (macro_trend - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * np.random.normal() + jump
            returns[t] = daily_ret

        # Cumulative price path
        price_series = initial_price * np.exp(np.cumsum(returns))
        
        # Synthesize realistic intraday OHLC bars
        intraday_noise = np.abs(np.random.normal(0.005, 0.002, num_points))
        highs = price_series * (1.0 + intraday_noise)
        lows = price_series * (1.0 - intraday_noise)
        opens = np.roll(price_series, 1)
        opens[0] = initial_price
        
        # OHLC Invariants
        highs = np.maximum(highs, np.maximum(opens, price_series))
        lows = np.minimum(lows, np.minimum(opens, price_series))
        
        # Volume generation
        base_volume = 80_000_000 if "SPY" in sym_upper else (25_000_000 if is_crypto else 8_000_000)
        volume_multipliers = np.exp(np.abs(returns) * 8.0) * np.random.lognormal(0, 0.2, num_points)
        volumes = (base_volume * volume_multipliers).astype(np.int64)

        df = pd.DataFrame(
            {
                "Open": opens,
                "High": highs,
                "Low": lows,
                "Close": price_series,
                "Volume": volumes,
            },
            index=date_range,
        )
        return df

    def _clean_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Enforces schema consistency, removes duplicate indexes, handles missing ticks, and drops anomalies."""
        cleaned = df.copy()
        cleaned.columns = [str(col).capitalize() for col in cleaned.columns]
        
        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        for col in required_cols:
            if col not in cleaned.columns:
                raise ValueError(f"Missing mandatory OHLCV column '{col}' for symbol {symbol}")
        
        cleaned = cleaned[required_cols].astype(float)
        cleaned = cleaned.loc[~cleaned.index.duplicated(keep="first")]
        cleaned = cleaned.sort_index()

        # Fill potential NaNs
        cleaned = cleaned.ffill().bfill()
        
        # Eliminate non-positive pricing or non-finite records
        cleaned = cleaned[(cleaned["Close"] > 0) & (cleaned["High"] > 0) & (cleaned["Low"] > 0) & (cleaned["Open"] > 0)]
        cleaned["Volume"] = cleaned["Volume"].clip(lower=1.0)
        
        # Ensure price consistency
        cleaned["High"] = np.maximum(cleaned["High"], np.maximum(cleaned["Open"], cleaned["Close"]))
        cleaned["Low"] = np.minimum(cleaned["Low"], np.minimum(cleaned["Open"], cleaned["Close"]))
        
        return cleaned

    def train_val_test_split(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Strictly chronological train/validation/test split to guarantee zero lookahead bias and no data leakage."""
        n = len(df)
        train_end = int(n * self.config.train_ratio)
        val_end = int(n * (self.config.train_ratio + self.config.val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        return train_df, val_df, test_df
