"""Module 4 — Risk Management Engine
Independent protective layer operating between Agent proposals and the Execution simulator.
Enforces Maximum Drawdown limits, Stop-Loss / Take-Profit triggers, Volatility-Targeted Position Sizing,
and realistic Fee & Slippage models.
"""
from typing import Dict, Any, Tuple, Optional
import numpy as np

from config import RISK_CONFIG, RiskConfig


class RiskManager:
    """Institutional Risk Management Gatekeeper."""

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RISK_CONFIG
        self.circuit_breaker_active = False

    def validate_action(
        self,
        proposed_action: int,  # 0: HOLD, 1: BUY, 2: SELL
        current_price: float,
        cash: float,
        shares: float,
        peak_equity: float,
        entry_price: Optional[float] = None,
        current_volatility: float = 0.20,
        regime_id: int = 0,
        avg_volume: float = 1_000_000.0,
    ) -> Dict[str, Any]:
        """Validates and modifies proposed agent action according to strict institutional risk limits.

        Returns a dictionary containing:
        - action: Final approved action (0: HOLD, 1: BUY, 2: SELL)
        - target_shares: Share quantity to transact
        - execution_price: Price adjusted for market impact and bid-ask slippage
        - fee: Brokerage transaction fee
        - slippage: Slippage impact cost
        - reason: Risk governance audit string
        """
        current_equity = cash + (shares * current_price)
        drawdown = (peak_equity - current_equity) / (peak_equity + 1e-8) if peak_equity > 0 else 0.0

        # 1. Circuit Breaker: Max Drawdown Violation
        if drawdown >= self.config.max_drawdown_limit:
            self.circuit_breaker_active = True
            if shares > 0:
                # Force liquidation into cash
                exec_price, slippage_cost = self._calculate_execution_price(
                    current_price, shares, "SELL", current_volatility
                )
                fee = (shares * exec_price) * self.config.transaction_fee_pct
                return {
                    "action": 2,  # SELL
                    "target_shares": shares,
                    "execution_price": exec_price,
                    "fee": fee,
                    "slippage": slippage_cost,
                    "reason": f"CIRCUIT_BREAKER_TRIGGERED: Drawdown {drawdown*100:.2f}% >= {self.config.max_drawdown_limit*100:.1f}%. Forcing liquidation.",
                }
            else:
                return {
                    "action": 0,  # HOLD
                    "target_shares": 0.0,
                    "execution_price": current_price,
                    "fee": 0.0,
                    "slippage": 0.0,
                    "reason": f"CIRCUIT_BREAKER_ACTIVE: Drawdown {drawdown*100:.2f}%. Rejecting BUY proposals.",
                }

        # 2. Stop-Loss & Take-Profit check on existing long inventory
        if shares > 0 and entry_price is not None and entry_price > 0:
            price_change = (current_price - entry_price) / entry_price
            
            # Stop-loss check (e.g. -5%)
            if price_change <= -self.config.stop_loss_pct:
                exec_price, slippage_cost = self._calculate_execution_price(
                    current_price, shares, "SELL", current_volatility
                )
                fee = (shares * exec_price) * self.config.transaction_fee_pct
                return {
                    "action": 2,  # SELL
                    "target_shares": shares,
                    "execution_price": exec_price,
                    "fee": fee,
                    "slippage": slippage_cost,
                    "reason": f"STOP_LOSS_TRIGGERED: Loss {price_change*100:.2f}% crossed stop boundary (-{self.config.stop_loss_pct*100:.1f}%).",
                }

            # Optional Take-Profit check (e.g. +12%)
            if self.config.take_profit_pct > 0 and price_change >= self.config.take_profit_pct:
                exec_price, slippage_cost = self._calculate_execution_price(
                    current_price, shares, "SELL", current_volatility
                )
                fee = (shares * exec_price) * self.config.transaction_fee_pct
                return {
                    "action": 2,  # SELL
                    "target_shares": shares,
                    "execution_price": exec_price,
                    "fee": fee,
                    "slippage": slippage_cost,
                    "reason": f"TAKE_PROFIT_TRIGGERED: Gain {price_change*100:.2f}% crossed take-profit target (+{self.config.take_profit_pct*100:.1f}%).",
                }

        # 3. Handle Crisis Regime Behavior: reject aggressive buying in high-volatility crisis
        if proposed_action == 1 and regime_id == 3:  # High-volatility crisis
            return {
                "action": 0,  # HOLD
                "target_shares": 0.0,
                "execution_price": current_price,
                "fee": 0.0,
                "slippage": 0.0,
                "reason": "CRISIS_REGIME_BLOCK: Suppressing BUY orders in high-volatility regime.",
            }

        # 4. Process Standard Proposed Actions
        if proposed_action == 1:  # BUY
            # Calculate controlled sizing
            target_allocation = self.config.max_position_size
            
            # Volatility targeting sizing scale
            if self.config.use_volatility_sizing:
                target_vol = 0.18
                vol_scale = min(1.0, target_vol / max(current_volatility, 0.05))
                target_allocation *= vol_scale

            target_capital = current_equity * target_allocation
            current_position_value = shares * current_price
            capital_to_deploy = max(0.0, target_capital - current_position_value)
            
            # Bound by available cash and portfolio exposure limit
            max_cash_allowed = max(0.0, cash - (current_equity * (1.0 - self.config.max_portfolio_exposure)))
            capital_to_deploy = min(capital_to_deploy, max_cash_allowed)

            if capital_to_deploy <= current_price * 1.05:  # Cannot afford even 1 unit + friction
                return {
                    "action": 0,  # HOLD
                    "target_shares": 0.0,
                    "execution_price": current_price,
                    "fee": 0.0,
                    "slippage": 0.0,
                    "reason": "INSUFFICIENT_EXPOSURE_BUDGET: Max exposure reached or insufficient cash.",
                }

            # Calculate raw units to purchase
            approx_shares = capital_to_deploy / current_price
            exec_price, slippage_cost = self._calculate_execution_price(
                current_price, approx_shares, "BUY", current_volatility
            )
            # Re-verify total cost with fees
            fee = (approx_shares * exec_price) * self.config.transaction_fee_pct
            total_required = (approx_shares * exec_price) + fee

            if total_required > cash:
                # Scale back slightly to fit within cash
                approx_shares *= (cash / (total_required + 1e-8)) * 0.99
                fee = (approx_shares * exec_price) * self.config.transaction_fee_pct

            return {
                "action": 1,  # BUY
                "target_shares": approx_shares,
                "execution_price": exec_price,
                "fee": fee,
                "slippage": slippage_cost,
                "reason": "APPROVED_BUY: Position sized according to risk parameters.",
            }

        elif proposed_action == 2:  # SELL
            if shares <= 0:
                return {
                    "action": 0,  # HOLD
                    "target_shares": 0.0,
                    "execution_price": current_price,
                    "fee": 0.0,
                    "slippage": 0.0,
                    "reason": "NO_POSITION_TO_SELL: Inventory is empty.",
                }
            
            exec_price, slippage_cost = self._calculate_execution_price(
                current_price, shares, "SELL", current_volatility
            )
            fee = (shares * exec_price) * self.config.transaction_fee_pct

            return {
                "action": 2,  # SELL
                "target_shares": shares,
                "execution_price": exec_price,
                "fee": fee,
                "slippage": slippage_cost,
                "reason": "APPROVED_SELL: Order validated.",
            }

        else:  # HOLD
            return {
                "action": 0,
                "target_shares": 0.0,
                "execution_price": current_price,
                "fee": 0.0,
                "slippage": 0.0,
                "reason": "HOLD: Action maintained.",
            }

    def _calculate_execution_price(
        self, price: float, shares: float, side: str, volatility: float
    ) -> Tuple[float, float]:
        """Calculates realistic execution price factoring in base spread, market impact, and volatility."""
        # Volatility-scaled slippage
        vol_multiplier = max(1.0, volatility / 0.15)
        effective_slippage = self.config.slippage_pct * vol_multiplier
        
        slippage_cost = price * effective_slippage
        if side.upper() == "BUY":
            exec_price = price + slippage_cost
        else:
            exec_price = max(0.01, price - slippage_cost)
            
        return exec_price, slippage_cost
