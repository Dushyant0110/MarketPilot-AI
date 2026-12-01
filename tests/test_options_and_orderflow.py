"""Unit Tests for Black-Scholes Option Theory, Greeks, and OrderGlow Microstructure."""
import numpy as np
import pandas as pd
import pytest

from src.options_theory import (
    BlackScholesEngine,
    OrderFlowAnalyzer,
    build_option_chain_surface,
    build_option_strategy_payoff,
)


def test_black_scholes_put_call_parity_and_greeks():
    S, K, T, r, sigma, q = 22500.0, 22500.0, 30.0 / 365.0, 0.068, 0.16, 0.012
    call = BlackScholesEngine.price_and_greeks(S, K, T, r, sigma, q, "call")
    put = BlackScholesEngine.price_and_greeks(S, K, T, r, sigma, q, "put")

    # Put-Call Parity: C - P = S * exp(-qT) - K * exp(-rT)
    lhs = call["price"] - put["price"]
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert abs(lhs - rhs) < 1e-4

    # Greek bounds
    assert 0.0 < call["delta"] < 1.0
    assert -1.0 < put["delta"] < 0.0
    assert abs((call["delta"] - put["delta"]) - np.exp(-q * T)) < 1e-4
    assert call["gamma"] > 0.0
    assert call["vega"] > 0.0
    assert call["theta"] < 0.0


def test_implied_volatility_recovery():
    S, K, T, r, true_iv = 500.0, 520.0, 45.0 / 365.0, 0.045, 0.28
    call = BlackScholesEngine.price_and_greeks(S, K, T, r, true_iv, 0.0, "call")
    recovered_iv = BlackScholesEngine.implied_volatility(call["price"], S, K, T, r, 0.0, "call")
    assert abs(recovered_iv - true_iv) < 1e-4


def test_option_chain_and_strategy_payoff():
    surface_df, gex_df = build_option_chain_surface(spot_price=22500.0, base_vol=0.16)
    assert not surface_df.empty
    assert not gex_df.empty
    assert {"Strike", "DTE", "IV_Pct", "Call_Delta", "Gamma", "Theta", "Vega"}.issubset(surface_df.columns)

    iron_condor = build_option_strategy_payoff("Iron Condor", spot_price=22500.0, dte=30, iv=0.16)
    assert len(iron_condor["legs"]) == 4
    assert len(iron_condor["expiry_pnl"]) == len(iron_condor["spot_range"])


def test_orderglow_microstructure_and_lob():
    n = 50
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    prices = 1000.0 + np.cumsum(np.random.normal(0.5, 5.0, n))
    df = pd.DataFrame({
        "Open": prices * 0.995,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": np.full(n, 2_000_000.0),
    }, index=dates)

    of_df = OrderFlowAnalyzer.compute_orderflow_series(df)
    assert {"buy_volume", "sell_volume", "volume_delta", "cvd", "ofi_14", "vwap_20"}.issubset(of_df.columns)
    assert np.allclose(of_df["buy_volume"] + of_df["sell_volume"], of_df["Volume"])
    assert (of_df["ofi_14"].abs() <= 1.0 + 1e-6).all()

    lob_df = OrderFlowAnalyzer.simulate_lob_ladder(spot_price=float(prices[-1]), levels=10)
    assert len(lob_df) == 10
    assert (lob_df["Bid_Price"] < prices[-1]).all()
    assert (lob_df["Ask_Price"] > prices[-1]).all()
