"""Module 6 (Part A) — Executive Institutional Dashboard Components
Replicates the visual styling of elite institutional multi-asset fund dashboards:
- Hero NAV banner with alpha/sharpe pills and macro badges
- 4-column executive KPI cards with secondary metrics
- Glowing cumulative performance area chart with callout markers
- Strategic Asset Allocation (SAA) donut chart with drift matrix
- Top Portfolio Holdings & Multi-Asset Performance table
- Factor Risk loading bars & Macro Stress Test matrix
- Detailed Candlestick & Trade Execution Microstructure
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_cumulative_performance_chart(
    ppo_hist: pd.DataFrame,
    bnh_hist: pd.DataFrame,
    sma_hist: Optional[pd.DataFrame] = None,
    portfolio_label: str = "PPO Portfolio",
    benchmark_label: str = "Benchmark (B&H)",
) -> go.Figure:
    """Renders the executive cumulative performance chart matching the user's dashboard image:

    glowing gold portfolio curve with soft gradient fill, cyan benchmark line, and final callout pill.
    """
    fig = go.Figure()

    if not ppo_hist.empty and "equity" in ppo_hist.columns:
        initial_val = float(ppo_hist["equity"].iloc[0])
        ppo_pct = ((ppo_hist["equity"] - initial_val) / initial_val) * 100.0
        x_vals = ppo_hist.get("timestamp", np.arange(len(ppo_hist)))
        if isinstance(x_vals.iloc[0], (int, np.integer)):
            x_axis = np.arange(len(ppo_hist))
        else:
            x_axis = pd.to_datetime(x_vals)

        # Gradient glow fill under portfolio line
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=ppo_pct,
                mode="lines",
                name=f"{portfolio_label} ({ppo_pct.iloc[-1]:+.2f}%)",
                line=dict(color="#f59e0b", width=2.8),
                fill="tozeroy",
                fillcolor="rgba(245, 158, 11, 0.08)",
                hovertemplate="<b>Portfolio</b>: %{y:+.2f}%<extra></extra>",
            )
        )

        # Callout pill at final data point
        last_x = x_axis.iloc[-1] if hasattr(x_axis, "iloc") else x_axis[-1]
        last_y = float(ppo_pct.iloc[-1])
        fig.add_annotation(
            x=last_x,
            y=last_y,
            text=f"<b>{last_y:+.2f}%</b>",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.5,
            arrowcolor="#f59e0b",
            ax=0,
            ay=-28,
            bgcolor="#f59e0b",
            bordercolor="#f59e0b",
            font=dict(color="#090d16", size=11, family="Inter, sans-serif"),
            borderpad=4,
        )

    if not bnh_hist.empty and "equity" in bnh_hist.columns:
        initial_bnh = float(bnh_hist["equity"].iloc[0])
        bnh_pct = ((bnh_hist["equity"] - initial_bnh) / initial_bnh) * 100.0
        x_bnh = bnh_hist.get("timestamp", np.arange(len(bnh_hist)))
        if isinstance(x_bnh.iloc[0], (int, np.integer)):
            x_axis_bnh = np.arange(len(bnh_hist))
        else:
            x_axis_bnh = pd.to_datetime(x_bnh)

        fig.add_trace(
            go.Scatter(
                x=x_axis_bnh,
                y=bnh_pct,
                mode="lines",
                name=f"{benchmark_label} ({bnh_pct.iloc[-1]:+.2f}%)",
                line=dict(color="#38bdf8", width=2.0),
                hovertemplate="<b>Benchmark</b>: %{y:+.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111726",
        plot_bgcolor="#111726",
        height=320,
        margin=dict(l=30, r=40, t=25, b=25),
        xaxis=dict(
            showgrid=True,
            gridcolor="#1b2438",
            gridwidth=0.8,
            zeroline=False,
            tickfont=dict(color="#64748b", size=10),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#1b2438",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#2d3748",
            ticksuffix="%",
            tickfont=dict(color="#64748b", size=10),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#cbd5e1", size=11),
        ),
        hovermode="x unified",
    )
    return fig


def create_asset_allocation_donut(
    allocations: Dict[str, float],
    nav_display: str = "$3.84B",
) -> go.Figure:
    """Renders the institutional asset allocation donut chart with central portfolio valuation."""
    labels = list(allocations.keys())
    values = list(allocations.values())
    
    colors = ["#f59e0b", "#06b6d4", "#3b82f6", "#10b981", "#8b5cf6"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.68,
                marker=dict(colors=colors[:len(labels)], line=dict(color="#111726", width=2)),
                textinfo="none",
                hoverinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Allocation: %{percent}<extra></extra>",
            )
        ]
    )

    fig.add_annotation(
        text=f"<span style='font-size:10px; color:#94a3b8; font-weight:600; letter-spacing:0.5px;'>PORTFOLIO</span><br><b style='font-size:18px; color:#ffffff;'>{nav_display}</b>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(family="Inter, sans-serif"),
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111726",
        plot_bgcolor="#111726",
        height=240,
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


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
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    # Moving Average Overlays
    if "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["sma_20"], mode="lines", name="SMA 20", line=dict(color="#f59e0b", width=1.5)),
            row=1,
            col=1,
        )
    if "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["sma_50"], mode="lines", name="SMA 50", line=dict(color="#38bdf8", width=1.5)),
            row=1,
            col=1,
        )

    # Buy / Sell execution markers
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
                    marker=dict(symbol="triangle-up", size=12, color="#10b981", line=dict(width=1.5, color="#ffffff")),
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
                    marker=dict(symbol="triangle-down", size=12, color="#ef4444", line=dict(width=1.5, color="#ffffff")),
                ),
                row=1,
                col=1,
            )

    # Volume Subplot
    vol_colors = ["#10b981" if c >= o else "#ef4444" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(x=timestamps, y=df["Volume"], name="Volume", marker_color=vol_colors, opacity=0.7),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111726",
        plot_bgcolor="#111726",
        height=520,
        xaxis_rangeslider_visible=False,
        margin=dict(l=30, r=30, t=35, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_drawdown_chart(
    ppo_hist: pd.DataFrame,
    bnh_hist: pd.DataFrame,
    sma_hist: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Plots underwater portfolio drawdown curves."""
    fig = go.Figure()

    series_data = [
        ("PPO Agent", ppo_hist, "#10b981"),
        ("Buy & Hold", bnh_hist, "#38bdf8"),
    ]
    if sma_hist is not None and not sma_hist.empty:
        series_data.append(("SMA Crossover", sma_hist, "#f59e0b"))

    for name, hist, color in series_data:
        if not hist.empty and "equity" in hist.columns:
            cummax = hist["equity"].cummax()
            dd = ((hist["equity"] - cummax) / cummax) * 100.0
            x_axis = hist.get("timestamp", np.arange(len(dd)))
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=dd,
                    mode="lines",
                    fill="tozeroy",
                    name=name,
                    line=dict(color=color, width=1.6),
                )
            )

    fig.update_layout(
        title="Underwater Portfolio Drawdown Profile (%)",
        template="plotly_dark",
        paper_bgcolor="#111726",
        plot_bgcolor="#111726",
        height=280,
        xaxis_title="",
        yaxis_title="Drawdown (%)",
        margin=dict(l=30, r=30, t=45, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_regime_distribution_chart(regime_labels: np.ndarray, regime_names: Dict[int, str]) -> go.Figure:
    """Visualizes distribution of market regimes as an interactive donut chart."""
    labels, counts = np.unique(regime_labels, return_counts=True)
    names = [regime_names.get(int(l), f"Regime {l}") for l in labels]
    colors = ["#10b981", "#ef4444", "#f59e0b", "#8b5cf6"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=names,
                values=counts,
                hole=0.55,
                marker=dict(colors=colors[:len(labels)]),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111726",
        plot_bgcolor="#111726",
        height=260,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    return fig


# Backward compatibility alias
create_equity_curves_chart = create_cumulative_performance_chart

__all__ = [
    "create_cumulative_performance_chart",
    "create_equity_curves_chart",
    "create_asset_allocation_donut",
    "create_candlestick_chart",
    "create_drawdown_chart",
    "create_regime_distribution_chart",
]
