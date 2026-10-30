"""Module 6 (Part A) — Interactive Visualization Components for Streamlit Dashboard
Provides Plotly candlestick charts, equity comparison curves, regime timelines, and risk breakdowns.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_candlestick_chart(
    df: pd.DataFrame,
    history_df: Optional[pd.DataFrame] = None,
    trades: Optional[List[Dict[str, Any]]] = None,
) -> go.Figure:
    """Renders interactive candlestick chart with SMA overlays, volume bars, and buy/sell execution markers."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25],
        subplot_titles=("Price Action & Trade Executions", "Trading Volume"),
    )

    timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.get("Date", np.arange(len(df))))

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=timestamps,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )

    # Moving Average Overlays if present
    if "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["sma_20"], mode="lines", name="SMA 20", line=dict(color="#f39c12", width=1.5)),
            row=1,
            col=1,
        )
    if "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["sma_50"], mode="lines", name="SMA 50", line=dict(color="#3498db", width=1.5)),
            row=1,
            col=1,
        )
    if "bb_upper" in df.columns and "bb_lower" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["bb_upper"], mode="lines", name="BB Upper", line=dict(color="rgba(180,180,180,0.5)", dash="dot")),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["bb_lower"], mode="lines", name="BB Lower", line=dict(color="rgba(180,180,180,0.5)", dash="dot")),
            row=1,
            col=1,
        )

    # Buy / Sell markers from execution history
    if history_df is not None and not history_df.empty and "executed_action" in history_df.columns:
        buy_steps = history_df[history_df["executed_action"] == 1]
        sell_steps = history_df[history_df["executed_action"] == 2]

        if not buy_steps.empty:
            buy_times = [timestamps[min(int(s), len(timestamps)-1)] for s in buy_steps["step"].values]
            fig.add_trace(
                go.Scatter(
                    x=buy_times,
                    y=buy_steps["close"],
                    mode="markers",
                    name="BUY Execution",
                    marker=dict(symbol="triangle-up", size=11, color="#00e676", line=dict(width=1, color="#000")),
                ),
                row=1,
                col=1,
            )

        if not sell_steps.empty:
            sell_times = [timestamps[min(int(s), len(timestamps)-1)] for s in sell_steps["step"].values]
            fig.add_trace(
                go.Scatter(
                    x=sell_times,
                    y=sell_steps["close"],
                    mode="markers",
                    name="SELL Execution",
                    marker=dict(symbol="triangle-down", size=11, color="#ff1744", line=dict(width=1, color="#000")),
                ),
                row=1,
                col=1,
            )

    # Volume Subplot
    vol_colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(x=timestamps, y=df["Volume"], name="Volume", marker_color=vol_colors, opacity=0.8),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=40, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_equity_curves_chart(
    ppo_hist: pd.DataFrame,
    bnh_hist: pd.DataFrame,
    sma_hist: pd.DataFrame,
) -> go.Figure:
    """Plots comparative cumulative equity curves for PPO Agent vs Benchmarks."""
    fig = go.Figure()

    t_ppo = np.arange(len(ppo_hist))
    t_bnh = np.arange(len(bnh_hist))
    t_sma = np.arange(len(sma_hist))

    if not ppo_hist.empty and "equity" in ppo_hist.columns:
        fig.add_trace(
            go.Scatter(x=t_ppo, y=ppo_hist["equity"], mode="lines", name="PPO Agent (DRL + Risk Manager)", line=dict(color="#00e676", width=2.5))
        )
    if not bnh_hist.empty and "equity" in bnh_hist.columns:
        fig.add_trace(
            go.Scatter(x=t_bnh, y=bnh_hist["equity"], mode="lines", name="Buy & Hold Benchmark", line=dict(color="#29b6f6", width=1.8, dash="dash"))
        )
    if not sma_hist.empty and "equity" in sma_hist.columns:
        fig.add_trace(
            go.Scatter(x=t_sma, y=sma_hist["equity"], mode="lines", name="SMA Crossover Benchmark", line=dict(color="#ffa726", width=1.8, dash="dot"))
        )

    fig.update_layout(
        title="Portfolio Equity Trajectory (Comparative Out-of-Sample)",
        template="plotly_dark",
        height=450,
        xaxis_title="Simulation Steps",
        yaxis_title="Portfolio Valuation ($)",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_drawdown_chart(
    ppo_hist: pd.DataFrame,
    bnh_hist: pd.DataFrame,
    sma_hist: pd.DataFrame,
) -> go.Figure:
    """Plots underwater drawdown curve comparison."""
    fig = go.Figure()

    for name, hist, color in [
        ("PPO Agent", ppo_hist, "#00e676"),
        ("Buy & Hold", bnh_hist, "#29b6f6"),
        ("SMA Crossover", sma_hist, "#ffa726"),
    ]:
        if not hist.empty and "equity" in hist.columns:
            cummax = hist["equity"].cummax()
            dd = (hist["equity"] - cummax) / cummax * 100.0
            fig.add_trace(
                go.Scatter(x=np.arange(len(dd)), y=dd, mode="lines", fill="tozeroy", name=name, line=dict(color=color, width=1.5))
            )

    fig.update_layout(
        title="Underwater Portfolio Drawdown Profile (%)",
        template="plotly_dark",
        height=320,
        xaxis_title="Steps",
        yaxis_title="Drawdown (%)",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_regime_distribution_chart(regime_labels: np.ndarray, regime_names: Dict[int, str]) -> go.Figure:
    """Visualizes distribution of market regimes as an interactive donut chart."""
    labels, counts = np.unique(regime_labels, return_counts=True)
    names = [regime_names.get(int(l), f"Regime {l}") for l in labels]
    
    colors = ["#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=names,
                values=counts,
                hole=0.45,
                marker=dict(colors=colors[:len(labels)]),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="Market Regime Allocation Distribution",
        template="plotly_dark",
        height=340,
        margin=dict(l=30, r=30, t=50, b=30),
    )
    return fig
