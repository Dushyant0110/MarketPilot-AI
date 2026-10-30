"""Module 3 (Part A) — Custom Gymnasium Trading Environment
Integrates multi-dimensional state space (technical indicators + market regimes + portfolio context),
discrete action space (HOLD, BUY, SELL), risk-gated execution via RiskManager,
and institutional risk-adjusted reward formulation.
"""
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from config import RISK_CONFIG, ENV_CONFIG, RiskConfig, EnvironmentConfig
from src.risk_manager import RiskManager


class TradingEnvironment(gym.Env):
    """Reinforcement Learning Gymnasium Environment for Quantitative Trading."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        scaled_features: np.ndarray,
        regime_labels: np.ndarray,
        regime_probs: np.ndarray,
        risk_config: Optional[RiskConfig] = None,
        env_config: Optional[EnvironmentConfig] = None,
    ):
        super().__init__()
        self.df = df.reset_index(drop=False)
        self.scaled_features = scaled_features
        self.regime_labels = regime_labels
        self.regime_probs = regime_probs
        
        self.risk_config = risk_config or RISK_CONFIG
        self.env_config = env_config or ENV_CONFIG
        self.risk_manager = RiskManager(self.risk_config)

        self.num_samples = len(self.df)
        self.feature_dim = self.scaled_features.shape[1]
        self.regime_dim = self.regime_probs.shape[1]
        
        # Portfolio observation state:
        # [cash_ratio, position_ratio, unrealized_pnl_pct, drawdown_pct, volatility_scaled]
        self.portfolio_dim = 5
        self.total_obs_dim = self.feature_dim + self.regime_dim + self.portfolio_dim

        # Action space: 0 = HOLD, 1 = BUY, 2 = SELL
        self.action_space = spaces.Discrete(3)

        # Observation space: continuous bounded array
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(self.total_obs_dim,),
            dtype=np.float32,
        )

        # Simulation State Tracking
        self.current_step = 0
        self.cash = self.risk_config.initial_cash
        self.shares = 0.0
        self.equity = self.risk_config.initial_cash
        self.peak_equity = self.risk_config.initial_cash
        self.entry_price = 0.0
        self.history = []

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self.current_step = 0
        self.cash = self.risk_config.initial_cash
        self.shares = 0.0
        self.equity = self.risk_config.initial_cash
        self.peak_equity = self.risk_config.initial_cash
        self.entry_price = 0.0
        self.history = []
        self.risk_manager = RiskManager(self.risk_config)

        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        row = self.df.iloc[self.current_step]
        current_price = float(row["Close"])
        current_vol = float(row.get("volatility_20", 0.20))
        regime_id = int(self.regime_labels[self.current_step])
        avg_vol = float(row.get("Volume", 1_000_000.0))

        # 1. Pass proposed action to the Risk Management Gatekeeper
        risk_decision = self.risk_manager.validate_action(
            proposed_action=int(action),
            current_price=current_price,
            cash=self.cash,
            shares=self.shares,
            peak_equity=self.peak_equity,
            entry_price=self.entry_price if self.shares > 0 else None,
            current_volatility=current_vol,
            regime_id=regime_id,
            avg_volume=avg_vol,
        )

        executed_action = risk_decision["action"]
        target_shares = risk_decision["target_shares"]
        exec_price = risk_decision["execution_price"]
        fee = risk_decision["fee"]
        slippage = risk_decision["slippage"]
        reason = risk_decision["reason"]

        prev_equity = self.cash + (self.shares * current_price)

        # 2. Execute trade with friction
        trade_occurred = False
        if executed_action == 1 and target_shares > 0:  # BUY
            cost = (target_shares * exec_price) + fee
            if self.cash >= cost:
                # Update weighted entry price
                total_shares = self.shares + target_shares
                if total_shares > 0:
                    self.entry_price = ((self.shares * self.entry_price) + (target_shares * exec_price)) / total_shares
                self.shares = total_shares
                self.cash -= cost
                trade_occurred = True

        elif executed_action == 2 and self.shares > 0:  # SELL
            proceeds = (self.shares * exec_price) - fee
            self.cash += proceeds
            self.shares = 0.0
            self.entry_price = 0.0
            trade_occurred = True

        # 3. Advance clock & update portfolio valuation
        self.current_step += 1
        terminated = self.current_step >= (self.num_samples - 1)
        truncated = False

        next_row = self.df.iloc[self.current_step]
        next_price = float(next_row["Close"])
        new_equity = self.cash + (self.shares * next_price)
        self.equity = new_equity
        if new_equity > self.peak_equity:
            self.peak_equity = new_equity

        # 4. Compute Risk-Adjusted Reward
        # Logarithmic return of portfolio equity
        equity_return = np.log((new_equity + 1e-8) / (prev_equity + 1e-8))
        
        # Drawdown penalty
        current_drawdown = max(0.0, (self.peak_equity - new_equity) / (self.peak_equity + 1e-8))
        dd_penalty = self.env_config.drawdown_penalty_weight * (current_drawdown ** 2)
        
        # Friction penalty (discourages high-frequency churning)
        friction_penalty = (fee + (target_shares * slippage)) / (prev_equity + 1e-8) if trade_occurred else 0.0

        # Holding bonus in bull regimes vs penalty in high-volatility crisis
        regime_penalty = 0.0
        if self.shares > 0 and regime_id == 3:  # Holding long in a crash
            regime_penalty = 0.002
            
        reward = equity_return - dd_penalty - friction_penalty - regime_penalty

        # If bankrupt, terminate early
        if new_equity <= (self.risk_config.initial_cash * 0.40):
            terminated = True
            reward -= 1.0  # Harsh penalty for capital annihilation

        # 5. Log Step Record
        step_record = {
            "step": self.current_step,
            "timestamp": str(row.get("Date", self.df.index[self.current_step - 1])),
            "close": current_price,
            "proposed_action": int(action),
            "executed_action": int(executed_action),
            "shares": self.shares,
            "cash": self.cash,
            "equity": new_equity,
            "drawdown": current_drawdown,
            "reward": float(reward),
            "fee": float(fee),
            "regime": regime_id,
            "risk_reason": reason,
        }
        self.history.append(step_record)

        obs = self._get_observation()
        info = self._get_info()
        return obs, float(reward), terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        step_idx = min(self.current_step, self.num_samples - 1)
        market_feats = self.scaled_features[step_idx]
        regime_dist = self.regime_probs[step_idx]

        curr_price = float(self.df.iloc[step_idx]["Close"])
        curr_vol = float(self.df.iloc[step_idx].get("volatility_20", 0.20))
        equity = self.cash + (self.shares * curr_price)
        
        cash_ratio = np.clip(self.cash / (equity + 1e-8), 0.0, 1.0)
        pos_ratio = np.clip((self.shares * curr_price) / (equity + 1e-8), 0.0, 1.0)
        
        unrealized_pnl = 0.0
        if self.shares > 0 and self.entry_price > 0:
            unrealized_pnl = np.clip((curr_price - self.entry_price) / self.entry_price, -2.0, 2.0)
            
        dd = np.clip((self.peak_equity - equity) / (self.peak_equity + 1e-8), 0.0, 1.0)
        vol_scaled = np.clip(curr_vol, 0.0, 2.0)

        portfolio_feats = np.array([cash_ratio, pos_ratio, unrealized_pnl, dd, vol_scaled], dtype=np.float32)
        full_obs = np.concatenate([market_feats, regime_dist, portfolio_feats]).astype(np.float32)
        return full_obs

    def _get_info(self) -> Dict[str, Any]:
        return {
            "step": self.current_step,
            "equity": self.equity,
            "cash": self.cash,
            "shares": self.shares,
            "peak_equity": self.peak_equity,
            "circuit_breaker": self.risk_manager.circuit_breaker_active,
        }
