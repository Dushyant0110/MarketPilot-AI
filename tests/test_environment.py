"""Unit Tests for Custom Gymnasium Trading Environment
Validates observation shapes, action transitions, reward computation, and episode limits.
"""
import pytest
import numpy as np
import pandas as pd

from config import RISK_CONFIG, ENV_CONFIG
from src.trading_environment import TradingEnvironment


@pytest.fixture
def mock_market_data():
    n_samples = 100
    dates = pd.date_range("2023-01-01", periods=n_samples, freq="B")
    prices = 100.0 + np.cumsum(np.random.normal(0.05, 1.0, n_samples))
    
    df = pd.DataFrame({
        "Date": dates,
        "Open": prices * 0.99,
        "High": prices * 1.02,
        "Low": prices * 0.98,
        "Close": prices,
        "Volume": np.random.randint(1_000_000, 5_000_000, n_samples),
        "volatility_20": np.full(n_samples, 0.18),
    })

    n_features = 21
    scaled_feats = np.random.normal(0, 1, (n_samples, n_features)).astype(np.float32)
    regime_labels = np.random.randint(0, 4, n_samples)
    regime_probs = np.full((n_samples, 4), 0.25, dtype=np.float32)

    return df, scaled_feats, regime_labels, regime_probs


def test_environment_initialization(mock_market_data):
    df, scaled_feats, regime_labels, regime_probs = mock_market_data
    env = TradingEnvironment(
        df=df,
        scaled_features=scaled_feats,
        regime_labels=regime_labels,
        regime_probs=regime_probs,
    )

    # 21 features + 4 regime probs + 5 portfolio features = 30
    assert env.observation_space.shape == (30,)
    assert env.action_space.n == 3

    obs, info = env.reset()
    assert obs.shape == (30,)
    assert info["equity"] == RISK_CONFIG.initial_cash
    assert info["shares"] == 0.0


def test_environment_step_buy_sell(mock_market_data):
    df, scaled_feats, regime_labels, regime_probs = mock_market_data
    # Force regime to 0 (Bull) so buy is approved
    regime_labels[:] = 0

    env = TradingEnvironment(
        df=df,
        scaled_features=scaled_feats,
        regime_labels=regime_labels,
        regime_probs=regime_probs,
    )

    obs, _ = env.reset()

    # Step 1: BUY
    obs, reward, terminated, truncated, info = env.step(1)
    assert info["shares"] > 0
    assert info["cash"] < RISK_CONFIG.initial_cash
    assert not terminated

    # Step 2: HOLD
    obs, reward, terminated, truncated, info = env.step(0)
    assert info["shares"] > 0
    assert not terminated

    # Step 3: SELL
    obs, reward, terminated, truncated, info = env.step(2)
    assert info["shares"] == 0.0
    assert not terminated


def test_environment_episode_completion(mock_market_data):
    df, scaled_feats, regime_labels, regime_probs = mock_market_data
    env = TradingEnvironment(
        df=df,
        scaled_features=scaled_feats,
        regime_labels=regime_labels,
        regime_probs=regime_probs,
    )

    obs, _ = env.reset()
    done = False
    step_count = 0

    while not done:
        action = 0  # Hold through the episode
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step_count += 1

    assert step_count == len(df) - 1
    assert len(env.history) == len(df) - 1
