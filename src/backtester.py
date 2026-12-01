"""Module 5 (Part B) — Backtesting & Strategy Benchmarking Engine
Performs out-of-sample chronological backtesting comparing PPO Agent against
Buy-and-Hold and Moving Average Trend Following benchmarks with realistic transaction costs.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from config import RISK_CONFIG, RiskConfig
from src.trading_environment import TradingEnvironment
from src.performance_metrics import PerformanceEvaluator


class BacktestEngine:
    """Executes multi-strategy comparative simulations and records execution logs."""

    def __init__(self, risk_config: Optional[RiskConfig] = None):
        self.risk_config = risk_config or RISK_CONFIG

    def run_agent(self, env: TradingEnvironment, model: Any, name: str = "PPO Agent (DRL + Risk Manager)") -> Dict[str, Any]:
        """Runs any RL, Supervised ML, or Ensemble agent through test environment with risk manager active."""
        obs, _ = env.reset()
        done = False

        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated

        history_df = pd.DataFrame(env.history)
        trades = self._extract_trades_from_history(history_df)
        equity_series = history_df["equity"] if not history_df.empty else pd.Series([self.risk_config.initial_cash])
        metrics = PerformanceEvaluator.calculate_metrics(equity_series, trades=trades)

        # Compute Directional Signal Accuracy (%)
        if not history_df.empty and len(history_df) > 1:
            closes = history_df["close"].values
            next_up = np.diff(closes) > 0
            in_long = (history_df["shares"].values[:-1] > 0) | (history_df["executed_action"].values[:-1] == 1)
            correct = (in_long & next_up) | ((~in_long) & (~next_up))
            metrics["directional_accuracy_pct"] = float(np.mean(correct) * 100.0)
        else:
            metrics["directional_accuracy_pct"] = 0.0

        return {
            "name": name,
            "metrics": metrics,
            "history": history_df,
            "trades": trades,
        }

    def run_ppo(self, env: TradingEnvironment, model: Any) -> Dict[str, Any]:
        """Backward-compatible wrapper for running PPO agent."""
        return self.run_agent(env, model, name="PPO Agent (DRL + Risk Manager)")

    def run_buy_and_hold(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs Buy-and-Hold benchmark using Day 1 full allocation with transaction friction."""
        initial_cash = self.risk_config.initial_cash
        fee_pct = self.risk_config.transaction_fee_pct
        slippage_pct = self.risk_config.slippage_pct
        
        prices = df["Close"].values
        timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else df.get("Date", np.arange(len(df)))

        # Day 1 Buy
        entry_price = prices[0] * (1.0 + slippage_pct)
        fee = initial_cash * fee_pct
        investable = initial_cash - fee
        shares = investable / entry_price

        equities = []
        for p in prices:
            val = shares * p
            equities.append(val)

        equity_series = pd.Series(equities, index=timestamps)
        trades = [{
            "entry_step": 0,
            "exit_step": len(prices) - 1,
            "entry_price": entry_price,
            "exit_price": prices[-1] * (1.0 - slippage_pct),
            "pnl": float(equities[-1] - initial_cash),
            "pnl_pct": float((equities[-1] - initial_cash) / initial_cash),
        }]
        metrics = PerformanceEvaluator.calculate_metrics(equity_series, trades=trades)

        history_df = pd.DataFrame({
            "timestamp": timestamps,
            "close": prices,
            "equity": equities,
        })

        return {
            "name": "Buy & Hold Benchmark",
            "metrics": metrics,
            "history": history_df,
            "trades": trades,
        }

    def run_moving_average_crossover(
        self, df: pd.DataFrame, fast_period: int = 20, slow_period: int = 50
    ) -> Dict[str, Any]:
        """Runs Dual SMA Crossover strategy with realistic friction and position sizing."""
        initial_cash = self.risk_config.initial_cash
        fee_pct = self.risk_config.transaction_fee_pct
        slippage_pct = self.risk_config.slippage_pct
        
        prices = df["Close"].values
        timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else df.get("Date", np.arange(len(df)))
        fast_sma = df["Close"].rolling(window=fast_period).mean().values
        slow_sma = df["Close"].rolling(window=slow_period).mean().values

        cash = initial_cash
        shares = 0.0
        equities = []
        trades = []
        entry_price = 0.0
        entry_step = 0

        for t in range(len(prices)):
            price = prices[t]
            f_sma = fast_sma[t]
            s_sma = slow_sma[t]

            # Signal generation (after warmup)
            if t > slow_period and not np.isnan(f_sma) and not np.isnan(s_sma):
                # Bullish Crossover: Buy
                if f_sma > s_sma and shares == 0:
                    exec_price = price * (1.0 + slippage_pct)
                    capital_to_use = cash * 0.90  # 90% allocation
                    fee = capital_to_use * fee_pct
                    buy_shares = (capital_to_use - fee) / exec_price
                    shares = buy_shares
                    cash -= (buy_shares * exec_price) + fee
                    entry_price = exec_price
                    entry_step = t

                # Bearish Crossover: Sell
                elif f_sma < s_sma and shares > 0:
                    exec_price = price * (1.0 - slippage_pct)
                    proceeds = shares * exec_price
                    fee = proceeds * fee_pct
                    pnl = (shares * exec_price - fee) - (shares * entry_price)
                    cash += proceeds - fee
                    trades.append({
                        "entry_step": entry_step,
                        "exit_step": t,
                        "entry_price": entry_price,
                        "exit_price": exec_price,
                        "pnl": float(pnl),
                        "pnl_pct": float(pnl / (shares * entry_price + 1e-8)),
                    })
                    shares = 0.0
                    entry_price = 0.0

            total_val = cash + (shares * price)
            equities.append(total_val)

        equity_series = pd.Series(equities, index=timestamps)
        metrics = PerformanceEvaluator.calculate_metrics(equity_series, trades=trades)

        history_df = pd.DataFrame({
            "timestamp": timestamps,
            "close": prices,
            "equity": equities,
        })

        return {
            "name": f"Moving Average Crossover (SMA {fast_period}/{slow_period})",
            "metrics": metrics,
            "history": history_df,
            "trades": trades,
        }

    def _extract_trades_from_history(self, history_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Parses sequential step history into completed round-trip trades."""
        trades = []
        if history_df.empty or "executed_action" not in history_df.columns:
            return trades

        in_trade = False
        entry_price = 0.0
        entry_step = 0
        shares_held = 0.0

        for idx, row in history_df.iterrows():
            act = int(row["executed_action"])
            if act == 1 and not in_trade:  # BUY opened
                in_trade = True
                entry_price = float(row["close"])
                entry_step = int(row["step"])
                shares_held = float(row["shares"])
            elif act == 2 and in_trade:   # SELL closed
                exit_price = float(row["close"])
                pnl = (exit_price - entry_price) * shares_held - float(row.get("fee", 0.0))
                pnl_pct = (exit_price - entry_price) / (entry_price + 1e-8)
                trades.append({
                    "entry_step": entry_step,
                    "exit_step": int(row["step"]),
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl": float(pnl),
                    "pnl_pct": float(pnl_pct),
                    "risk_reason": str(row.get("risk_reason", "")),
                })
                in_trade = False
                shares_held = 0.0

        return trades

    @staticmethod
    def _format_metric_column(metrics: Dict[str, Any]) -> List[str]:
        return [
            f"{metrics.get('total_return_pct', 0.0):.2f}%",
            f"{metrics.get('cagr_pct', 0.0):.2f}%",
            f"{metrics.get('directional_accuracy_pct', 50.0):.1f}%",
            f"{metrics.get('sharpe_ratio', 0.0):.2f}",
            f"{metrics.get('sortino_ratio', 0.0):.2f}",
            f"{metrics.get('calmar_ratio', 0.0):.2f}",
            f"{metrics.get('max_drawdown_pct', 0.0):.2f}%",
            f"{metrics.get('annual_volatility_pct', 0.0):.2f}%",
            f"{metrics.get('total_trades', 0)}",
            f"{metrics.get('win_rate', 0.0)*100:.1f}%",
            f"{metrics.get('profit_factor', 0.0):.2f}",
        ]

    def compare_strategies(
        self,
        env: TradingEnvironment,
        model: Any,
        raw_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Runs full suite comparative backtest across PPO, Buy & Hold, and SMA Crossover."""
        ppo_res = self.run_agent(env, model, name="PPO Agent")
        bnh_res = self.run_buy_and_hold(raw_df)
        sma_res = self.run_moving_average_crossover(raw_df)

        comparison_df = pd.DataFrame({
            "Metric": [
                "Total Return (%)",
                "CAGR (%)",
                "Directional Accuracy (%)",
                "Sharpe Ratio",
                "Sortino Ratio",
                "Calmar Ratio",
                "Max Drawdown (%)",
                "Annualized Volatility (%)",
                "Total Trades",
                "Win Rate (%)",
                "Profit Factor",
            ],
            "PPO Agent": self._format_metric_column(ppo_res["metrics"]),
            "Buy & Hold": self._format_metric_column(bnh_res["metrics"]),
            "SMA Crossover": self._format_metric_column(sma_res["metrics"]),
        })

        return {
            "ppo": ppo_res,
            "buy_and_hold": bnh_res,
            "sma_crossover": sma_res,
            "comparison_table": comparison_df,
        }

    def compare_all_models(
        self,
        env: TradingEnvironment,
        models: Dict[str, Any],
        raw_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Benchmarks multiple RL/ML/Ensemble models alongside Buy & Hold and SMA Crossover."""
        model_results: Dict[str, Dict[str, Any]] = {}
        table_data: Dict[str, List[str]] = {
            "Metric": [
                "Total Return (%)",
                "CAGR (%)",
                "Directional Accuracy (%)",
                "Sharpe Ratio",
                "Sortino Ratio",
                "Calmar Ratio",
                "Max Drawdown (%)",
                "Annualized Volatility (%)",
                "Total Trades",
                "Win Rate (%)",
                "Profit Factor",
            ]
        }

        for label, model in models.items():
            res = self.run_agent(env, model, name=label)
            model_results[label] = res
            table_data[label] = self._format_metric_column(res["metrics"])

        bnh_res = self.run_buy_and_hold(raw_df)
        sma_res = self.run_moving_average_crossover(raw_df)
        table_data["Buy & Hold"] = self._format_metric_column(bnh_res["metrics"])
        table_data["SMA Crossover"] = self._format_metric_column(sma_res["metrics"])

        return {
            "models": model_results,
            "buy_and_hold": bnh_res,
            "sma_crossover": sma_res,
            "comparison_table": pd.DataFrame(table_data),
        }
