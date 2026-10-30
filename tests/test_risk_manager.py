"""Unit Tests for Risk Management Engine
Validates drawdown circuit breakers, stop-loss triggers, position sizing, and slippage calculations.
"""
import pytest
import numpy as np

from config import RiskConfig
from src.risk_manager import RiskManager


@pytest.fixture
def risk_cfg():
    return RiskConfig(
        initial_cash=100_000.0,
        max_drawdown_limit=0.15,
        max_position_size=0.40,
        stop_loss_pct=0.05,
        take_profit_pct=0.12,
        transaction_fee_pct=0.0010,
        slippage_pct=0.0005,
        use_volatility_sizing=True,
    )


@pytest.fixture
def risk_manager(risk_cfg):
    return RiskManager(risk_cfg)


def test_standard_buy_sizing(risk_manager):
    decision = risk_manager.validate_action(
        proposed_action=1,  # BUY
        current_price=100.0,
        cash=100_000.0,
        shares=0.0,
        peak_equity=100_000.0,
        current_volatility=0.15,
        regime_id=0,
    )

    assert decision["action"] == 1  # BUY approved
    assert decision["target_shares"] > 0
    # Should be bounded by max_position_size (40% of 100k = ~40k / 100 = ~400 shares)
    assert 350 < decision["target_shares"] <= 405
    assert decision["execution_price"] > 100.0  # Slippage added on buy
    assert decision["fee"] > 0.0


def test_circuit_breaker_liquidation(risk_manager):
    # Simulate equity at 80,000 against peak 100,000 -> 20% drawdown > 15% limit
    decision = risk_manager.validate_action(
        proposed_action=0,  # HOLD proposed by agent
        current_price=80.0,
        cash=0.0,
        shares=1000.0,
        peak_equity=100_000.0,
        entry_price=100.0,
        current_volatility=0.25,
        regime_id=1,
    )

    assert decision["action"] == 2  # Overridden to SELL
    assert decision["target_shares"] == 1000.0
    assert "CIRCUIT_BREAKER_TRIGGERED" in decision["reason"]
    assert risk_manager.circuit_breaker_active is True


def test_stop_loss_trigger(risk_manager):
    # Entry at 100.0, current price at 94.0 -> -6% loss > 5% stop loss threshold
    decision = risk_manager.validate_action(
        proposed_action=0,  # Agent wants to hold
        current_price=94.0,
        cash=50_000.0,
        shares=500.0,
        peak_equity=100_000.0,
        entry_price=100.0,
        current_volatility=0.18,
        regime_id=1,
    )

    assert decision["action"] == 2  # Overridden to SELL
    assert decision["target_shares"] == 500.0
    assert "STOP_LOSS_TRIGGERED" in decision["reason"]


def test_take_profit_trigger(risk_manager):
    # Entry at 100.0, current price at 115.0 -> +15% gain > 12% take profit target
    decision = risk_manager.validate_action(
        proposed_action=0,  # Agent wants to hold
        current_price=115.0,
        cash=50_000.0,
        shares=500.0,
        peak_equity=100_000.0,
        entry_price=100.0,
        current_volatility=0.18,
        regime_id=0,
    )

    assert decision["action"] == 2  # SELL to lock in profit
    assert "TAKE_PROFIT_TRIGGERED" in decision["reason"]


def test_crisis_regime_buy_suppression(risk_manager):
    # Proposed BUY during Regime 3 (High-volatility crisis)
    decision = risk_manager.validate_action(
        proposed_action=1,
        current_price=100.0,
        cash=100_000.0,
        shares=0.0,
        peak_equity=100_000.0,
        current_volatility=0.45,
        regime_id=3,  # Crisis
    )

    assert decision["action"] == 0  # Replaced with HOLD
    assert decision["target_shares"] == 0.0
    assert "CRISIS_REGIME_BLOCK" in decision["reason"]
