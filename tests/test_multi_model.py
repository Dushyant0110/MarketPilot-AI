"""Unit Tests for Multi-Model Zoo, Ensemble Agent, and Indian Market Integration."""
import numpy as np
import pandas as pd
import pytest

from config import MARKET_UNIVERSES, get_market_metadata
from src.data_loader import MarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.regime_detection import MarketRegimeDetector
from src.trading_environment import TradingEnvironment
from src.model_zoo import MultiModelZoo, MLAlphaModel, EnsembleTradingAgent, ContinuousActionWrapper


def test_indian_market_metadata():
    meta_nifty = get_market_metadata("^NSEI")
    assert meta_nifty["market"] == "INDIA (NSE)"
    assert meta_nifty["currency"] == "₹"
    assert meta_nifty["currency_code"] == "INR"

    meta_rel = get_market_metadata("RELIANCE.NS")
    assert meta_rel["market"] == "INDIA (NSE)"
    assert meta_rel["currency"] == "₹"

    meta_spy = get_market_metadata("SPY")
    assert meta_spy["market"] == "US EQUITIES"
    assert meta_spy["currency"] == "$"

    assert "^NSEI" in MARKET_UNIVERSES["INDIA (NSE)"]
    assert "RELIANCE.NS" in MARKET_UNIVERSES["INDIA (NSE)"]


def test_ml_alpha_and_ensemble_pipeline(tmp_path):
    loader = MarketDataLoader()
    df = loader.generate_synthetic_market_data(symbol="RELIANCE.NS", num_points=450)
    fe = FeatureEngineer()
    featured = fe.compute_features(df)
    train_df, val_df, test_df = loader.train_val_test_split(featured)

    fe.fit_scaler(train_df, save_path=tmp_path / "scaler.pkl")
    reg = MarketRegimeDetector()
    reg.fit(train_df, save_path=tmp_path / "regime.pkl")

    train_scaled = fe.transform_features(train_df)
    _, train_probs = reg.predict(train_df)
    test_scaled = fe.transform_features(test_df)
    test_labels, test_probs = reg.predict(test_df)

    ml_gbm = MLAlphaModel("hist_gbm").fit(train_df, train_scaled, train_probs, save_path=tmp_path / "ml_hist_gbm.pkl")
    ml_rf = MLAlphaModel("random_forest").fit(train_df, train_scaled, train_probs, save_path=tmp_path / "ml_rf.pkl")

    env = TradingEnvironment(test_df, test_scaled, test_labels, test_probs)
    obs, _ = env.reset()

    act_gbm, _ = ml_gbm.predict(obs)
    act_rf, _ = ml_rf.predict(obs)
    assert act_gbm in (0, 1, 2)
    assert act_rf in (0, 1, 2)

    ensemble = EnsembleTradingAgent(models={"HIST_GBM": ml_gbm, "RANDOM_FOREST": ml_rf}, weights={"HIST_GBM": 0.6, "RANDOM_FOREST": 0.4})
    ens_act, meta = ensemble.predict(obs)
    assert ens_act in (0, 1, 2)
    assert "votes" in meta


def test_continuous_wrapper_for_sac():
    n = 60
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    prices = 1000.0 + np.cumsum(np.random.normal(0.5, 5.0, n))
    df = pd.DataFrame({
        "Date": dates,
        "Open": prices * 0.99,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": np.full(n, 1_000_000),
        "volatility_20": np.full(n, 0.18),
    })
    env = TradingEnvironment(
        df=df,
        scaled_features=np.zeros((n, 21), dtype=np.float32),
        regime_labels=np.zeros(n, dtype=np.int64),
        regime_probs=np.full((n, 4), 0.25, dtype=np.float32),
    )
    wrapped = ContinuousActionWrapper(env)
    assert wrapped.action_space.shape == (1,)
    assert wrapped.action(np.array([0.8])) == 1
    assert wrapped.action(np.array([-0.8])) == 2
    assert wrapped.action(np.array([0.0])) == 0
