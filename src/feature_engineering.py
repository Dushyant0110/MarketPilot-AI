"""Module 2 (Part A) — Feature Engineering Engine
Calculates 20+ technical indicators, volatility estimators, and microstructure proxies.
Includes chronological normalization fitted strictly on training data to prevent leakage.
"""
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import RobustScaler

from config import FEATURE_CONFIG, FeatureConfig, MODELS_DIR


class FeatureEngineer:
    """Computes technical indicators, volatility proxies, and normalizes feature tensors."""

    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FEATURE_CONFIG
        self.scaler: Optional[RobustScaler] = None
        self.feature_columns: List[str] = []

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes comprehensive technical indicator matrix (20+ features) from OHLCV series."""
        data = df.copy()

        # 1. Price Returns
        data["log_return"] = np.log(data["Close"] / data["Close"].shift(1))
        data["returns"] = data["Close"].pct_change()
        data["return_5d"] = data["Close"].pct_change(5)
        data["return_20d"] = data["Close"].pct_change(20)

        # 2. Moving Averages & Normalized Displacements
        for period in self.config.sma_periods:
            sma_col = f"sma_{period}"
            data[sma_col] = data["Close"].rolling(window=period).mean()
            data[f"dist_{sma_col}"] = (data["Close"] - data[sma_col]) / (data[sma_col] + 1e-8)

        for period in self.config.ema_periods:
            ema_col = f"ema_{period}"
            data[ema_col] = data["Close"].ewm(span=period, adjust=False).mean()
            data[f"dist_{ema_col}"] = (data["Close"] - data[ema_col]) / (data[ema_col] + 1e-8)

        # 3. Relative Strength Index (RSI)
        delta = data["Close"].diff()
        gain = (delta.where(delta > 0, 0.0)).rolling(window=self.config.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=self.config.rsi_period).mean()
        rs = gain / (loss + 1e-8)
        data["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        # 4. Moving Average Convergence Divergence (MACD)
        fast_ema = data["Close"].ewm(span=self.config.macd_fast, adjust=False).mean()
        slow_ema = data["Close"].ewm(span=self.config.macd_slow, adjust=False).mean()
        data["macd_line"] = fast_ema - slow_ema
        data["macd_signal"] = data["macd_line"].ewm(span=self.config.macd_signal, adjust=False).mean()
        data["macd_diff"] = data["macd_line"] - data["macd_signal"]

        # 5. Bollinger Bands & %B
        bb_mean = data["Close"].rolling(window=self.config.bollinger_period).mean()
        bb_std = data["Close"].rolling(window=self.config.bollinger_period).std()
        data["bb_upper"] = bb_mean + (bb_std * self.config.bollinger_std)
        data["bb_lower"] = bb_mean - (bb_std * self.config.bollinger_std)
        data["bb_pct"] = (data["Close"] - data["bb_lower"]) / ((data["bb_upper"] - data["bb_lower"]) + 1e-8)
        data["bb_bandwidth"] = (data["bb_upper"] - data["bb_lower"]) / (bb_mean + 1e-8)

        # 6. Average True Range (ATR) & Normalized Ratio
        high_low = data["High"] - data["Low"]
        high_close = (data["High"] - data["Close"].shift(1)).abs()
        low_close = (data["Low"] - data["Close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        data["atr_14"] = true_range.rolling(window=self.config.atr_period).mean()
        data["atr_ratio"] = data["atr_14"] / (data["Close"] + 1e-8)

        # 7. Volatility Estimators: Rolling Std & Parkinson Extreme Value Volatility
        data["volatility_20"] = data["returns"].rolling(window=self.config.volatility_window).std() * np.sqrt(252)
        hl_ratio = np.log(data["High"] / (data["Low"] + 1e-8)) ** 2
        data["parkinson_vol"] = np.sqrt(
            (1.0 / (4.0 * np.log(2.0))) * hl_ratio.rolling(window=self.config.volatility_window).mean() * 252
        )

        # 8. Momentum Oscillators (ROC)
        for p in self.config.momentum_periods:
            data[f"roc_{p}"] = data["Close"].pct_change(periods=p)

        # 9. Volume Dynamics & On-Balance Volume (OBV)
        vol_sma = data["Volume"].rolling(window=20).mean()
        data["volume_ratio"] = data["Volume"] / (vol_sma + 1e-8)
        obv_direction = np.sign(data["Close"].diff()).fillna(0)
        data["obv"] = (obv_direction * data["Volume"]).cumsum()
        data["obv_roc"] = data["obv"].pct_change(10).replace([np.inf, -np.inf], 0.0)

        # Drop initial NaN warmup window
        cleaned_data = data.dropna().copy()

        # Identify standard observation features (excluding raw prices to ensure stationarity)
        feature_cols = [
            "log_return", "return_5d", "return_20d",
            "dist_sma_10", "dist_sma_20", "dist_sma_50", "dist_sma_200",
            "dist_ema_12", "dist_ema_26",
            "rsi_14", "macd_diff", "bb_pct", "bb_bandwidth",
            "atr_ratio", "volatility_20", "parkinson_vol",
            "roc_5", "roc_10", "roc_20", "volume_ratio", "obv_roc"
        ]
        self.feature_columns = feature_cols
        return cleaned_data

    def fit_scaler(self, train_df: pd.DataFrame, save_path: Optional[Path] = None) -> RobustScaler:
        """Fits RobustScaler on training partition only to prevent data leakage."""
        self.scaler = RobustScaler()
        features = train_df[self.feature_columns].values
        self.scaler.fit(features)

        if save_path:
            joblib.dump(self.scaler, save_path)
        else:
            default_path = MODELS_DIR / "scaler.pkl"
            joblib.dump(self.scaler, default_path)

        return self.scaler

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Applies fitted scaler to feature matrix."""
        if self.scaler is None:
            scaler_path = MODELS_DIR / "scaler.pkl"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
            else:
                raise ValueError("Scaler is not fitted yet. Call fit_scaler() with training data first.")

        scaled = self.scaler.transform(df[self.feature_columns].values)
        return np.clip(scaled, -5.0, 5.0)  # Clip extreme outliers for neural net stability
