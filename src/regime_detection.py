"""Module 2 (Part B) — Market Intelligence & Regime Detection
Uses unsupervised K-Means clustering to classify market states:
Bull Trend, Bear Trend, Range-Bound Sideways, and High-Volatility Crisis.
Ensures zero data leakage: fitted strictly on the training partition.
"""
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import REGIME_CONFIG, RegimeConfig, MODELS_DIR


class MarketRegimeDetector:
    """Classifies market regimes (Bull, Bear, Sideways, High-Vol Crisis) using unsupervised clustering."""

    def __init__(self, config: Optional[RegimeConfig] = None):
        self.config = config or REGIME_CONFIG
        self.kmeans: Optional[KMeans] = None
        self.scaler: Optional[StandardScaler] = None
        self.cluster_mapping: Dict[int, int] = {}  # Maps raw clusters to standardized semantic regime IDs
        self.regime_names = self.config.regime_names

    def fit(self, train_df: pd.DataFrame, save_path: Optional[Path] = None) -> "MarketRegimeDetector":
        """Fits KMeans on the training set features and orders clusters into interpretable economic regimes."""
        features = train_df[self.config.feature_columns].values
        self.scaler = StandardScaler()
        scaled_features = self.scaler.fit_transform(features)

        self.kmeans = KMeans(
            n_clusters=self.config.n_regimes,
            random_state=self.config.random_state,
            n_init=15,
            max_iter=300
        )
        raw_labels = self.kmeans.fit_predict(scaled_features)

        # Economic Regime Identification based on cluster centroid statistics
        # Analyze average return and average volatility for each raw cluster
        cluster_stats = []
        for c in range(self.config.n_regimes):
            mask = (raw_labels == c)
            avg_ret = train_df["returns"].iloc[mask].mean()
            avg_vol = train_df["volatility_20"].iloc[mask].mean()
            cluster_stats.append({"cluster": c, "ret": avg_ret, "vol": avg_vol})

        stats_df = pd.DataFrame(cluster_stats)
        
        # Determine semantic mapping:
        # Highest volatility -> Crisis (3)
        crisis_raw = stats_df.sort_values(by="vol", ascending=False).iloc[0]["cluster"]
        remaining = stats_df[stats_df["cluster"] != crisis_raw]
        
        # Of remaining: highest return -> Bull Trend (0)
        bull_raw = remaining.sort_values(by="ret", ascending=False).iloc[0]["cluster"]
        remaining = remaining[remaining["cluster"] != bull_raw]
        
        # Lowest return -> Bear Trend (1)
        bear_raw = remaining.sort_values(by="ret", ascending=True).iloc[0]["cluster"]
        remaining = remaining[remaining["cluster"] != bear_raw]
        
        # Remainder -> Sideways / Range-bound (2)
        sideways_raw = remaining.iloc[0]["cluster"]

        self.cluster_mapping = {
            int(bull_raw): 0,      # Bull
            int(bear_raw): 1,      # Bear
            int(sideways_raw): 2,  # Sideways
            int(crisis_raw): 3     # Crisis
        }

        # Save artifacts
        model_payload = {
            "kmeans": self.kmeans,
            "scaler": self.scaler,
            "mapping": self.cluster_mapping,
            "features": self.config.feature_columns
        }
        target_path = save_path or (MODELS_DIR / "regime_model.pkl")
        joblib.dump(model_payload, target_path)

        return self

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts semantic regime IDs (0..3) and regime one-hot probabilities for given data."""
        if self.kmeans is None or self.scaler is None:
            self._load_model()

        scaled_features = self.scaler.transform(df[self.config.feature_columns].values)
        raw_labels = self.kmeans.predict(scaled_features)
        
        # Map raw labels to semantic regime IDs
        semantic_labels = np.array([self.cluster_mapping.get(c, 2) for c in raw_labels], dtype=np.int64)

        # Compute soft distance-based regime probabilities
        distances = self.kmeans.transform(scaled_features)
        inv_dist = 1.0 / (distances + 1e-5)
        raw_probs = inv_dist / inv_dist.sum(axis=1, keepdims=True)

        # Reorder probabilities to match semantic regime indices 0, 1, 2, 3
        semantic_probs = np.zeros_like(raw_probs)
        for raw_c, sem_c in self.cluster_mapping.items():
            semantic_probs[:, sem_c] = raw_probs[:, raw_c]

        return semantic_labels, semantic_probs

    def _load_model(self):
        target_path = MODELS_DIR / "regime_model.pkl"
        if not target_path.exists():
            raise FileNotFoundError("Regime model not found. Fit the model on training data first.")
        payload = joblib.load(target_path)
        self.kmeans = payload["kmeans"]
        self.scaler = payload["scaler"]
        self.cluster_mapping = payload["mapping"]
