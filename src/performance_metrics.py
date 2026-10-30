"""Module 5 (Part A) — Quantitative Performance & Risk Analytics
Computes institutional performance metrics: Sharpe, Sortino, Calmar, Max Drawdown,
Win Rate, Profit Factor, Value-at-Risk (VaR), and Tail Risk.
"""
from typing import Dict, Any, Union, Optional
import numpy as np
import pandas as pd


class PerformanceEvaluator:
    """Calculates standardized quantitative finance metrics from equity curves and trade histories."""

    @staticmethod
    def calculate_metrics(
        equity_series: Union[pd.Series, np.ndarray],
        trades: Optional[list] = None,
        risk_free_rate: float = 0.02,
        trading_days_per_year: int = 252,
    ) -> Dict[str, Any]:
        """Generates comprehensive risk-adjusted performance scorecard."""
        if isinstance(equity_series, np.ndarray):
            equity = pd.Series(equity_series)
        else:
            equity = equity_series.copy()

        if len(equity) < 2:
            return {}

        initial_val = float(equity.iloc[0])
        final_val = float(equity.iloc[-1])
        total_return = (final_val - initial_val) / initial_val

        # Daily returns
        daily_returns = equity.pct_change().dropna()
        n_days = len(daily_returns)
        years = max(n_days / trading_days_per_year, 1.0 / trading_days_per_year)

        # CAGR calculation guarded against negative or zero valuations
        if initial_val > 0 and final_val > 0:
            cagr = ((final_val / initial_val) ** (1.0 / years)) - 1.0
        else:
            cagr = -1.0

        # Annualized Volatility
        daily_vol = daily_returns.std()
        annual_vol = daily_vol * np.sqrt(trading_days_per_year) if not np.isnan(daily_vol) else 0.0

        # Sharpe Ratio
        rf_daily = (1.0 + risk_free_rate) ** (1.0 / trading_days_per_year) - 1.0
        excess_returns = daily_returns - rf_daily
        sharpe = (excess_returns.mean() / (daily_vol + 1e-8)) * np.sqrt(trading_days_per_year) if daily_vol > 0 else 0.0

        # Sortino Ratio (downside deviation)
        downside_returns = daily_returns[daily_returns < 0.0]
        downside_std = downside_returns.std() * np.sqrt(trading_days_per_year) if len(downside_returns) > 1 else 0.0
        sortino = (excess_returns.mean() / (downside_std + 1e-8)) * np.sqrt(trading_days_per_year) if downside_std > 0 else (sharpe if sharpe > 0 else 0.0)

        # Drawdowns
        running_max = equity.cummax()
        drawdowns = (equity - running_max) / (running_max + 1e-8)
        max_drawdown = float(drawdowns.min()) if not drawdowns.empty else 0.0

        # Calmar Ratio
        calmar = (cagr / (abs(max_drawdown) + 1e-8)) if abs(max_drawdown) > 0.0001 else 0.0

        # Value at Risk (VaR 95%) & Conditional VaR (CVaR 95%)
        var_95 = np.percentile(daily_returns, 5) if len(daily_returns) > 20 else 0.0
        cvar_95 = daily_returns[daily_returns <= var_95].mean() if len(daily_returns) > 20 else var_95

        # Trade Analytics
        trade_metrics = {
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_trade_pnl": 0.0,
        }

        if trades and len(trades) > 0:
            trade_df = pd.DataFrame(trades)
            if "pnl" in trade_df.columns:
                pnls = trade_df["pnl"].values
                total_t = len(pnls)
                wins = pnls[pnls > 0]
                losses = pnls[pnls < 0]
                win_rate = len(wins) / total_t if total_t > 0 else 0.0
                gross_profit = float(wins.sum()) if len(wins) > 0 else 0.0
                gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
                if gross_loss > 1e-5:
                    profit_factor = gross_profit / gross_loss
                else:
                    profit_factor = 1.0 if gross_profit > 0 else 0.0

                trade_metrics = {
                    "total_trades": int(total_t),
                    "win_rate": float(win_rate),
                    "profit_factor": profit_factor,
                    "avg_trade_pnl": float(pnls.mean()) if total_t > 0 else 0.0,
                }

        return {
            "initial_equity": initial_val,
            "final_equity": final_val,
            "total_return_pct": total_return * 100.0,
            "cagr_pct": cagr * 100.0,
            "annual_volatility_pct": annual_vol * 100.0,
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "calmar_ratio": float(calmar),
            "max_drawdown_pct": abs(max_drawdown) * 100.0,
            "var_95_daily_pct": abs(var_95) * 100.0,
            "cvar_95_daily_pct": abs(cvar_95) * 100.0,
            **trade_metrics,
        }
