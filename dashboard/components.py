"""Module 6 (Part A) — Neo-Brutalist Quantitative Visualization Components
High-impact, high-contrast industrial financial charts:
- Stark offset shadows, sharp geometric framing, high-contrast palette (#00FF66, #FFB800, #00F0FF, #FF3366)
- Multi-model comparative cumulative performance trajectories
- Tactical Asset Allocation Donut with stark drift indicators
- Interactive Candlestick chart with technical overlays and execution points
- Monte Carlo Stochastic Stress Test Fan Chart
- Dynamic Cross-Asset Correlation Heatmap (India NSE, US Equities, Crypto)
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Bright Fintech Website Theme Constants
NB_BG = "#f8fafc"
NB_CARD_BG = "#ffffff"
NB_BORDER = "#e2e8f0"
NB_LIME = "#059669"      # Emerald Green
NB_YELLOW = "#d97706"    # Warm Amber
NB_CYAN = "#2563eb"      # Royal Blue
NB_RED = "#e11d48"       # Rose Crimson
NB_PURPLE = "#7c3aed"    # Vivid Violet
NB_ORANGE = "#ea580c"    # Tangerine
NB_TEXT = "#f1f5f9"      # Deep Slate Ink
NB_MUTED = "#475569"     # Slate 600


def create_cumulative_performance_chart(
    ppo_hist: pd.DataFrame,
    bnh_hist: pd.DataFrame,
    sma_hist: Optional[pd.DataFrame] = None,
    portfolio_label: str = "ACTIVE AGENT",
    benchmark_label: str = "BUY & HOLD BENCHMARK",
) -> go.Figure:
    """Renders neo-brutalist cumulative performance trajectory with sharp industrial lines."""
    fig = go.Figure()

    if not ppo_hist.empty and "equity" in ppo_hist.columns:
        initial_val = float(ppo_hist["equity"].iloc[0])
        ppo_pct = ((ppo_hist["equity"] - initial_val) / initial_val) * 100.0
        x_vals = ppo_hist.get("timestamp", np.arange(len(ppo_hist)))
        x_axis = pd.to_datetime(x_vals) if not isinstance(x_vals.iloc[0], (int, np.integer)) else np.arange(len(ppo_hist))

        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=ppo_pct,
                mode="lines",
                name=f"{portfolio_label} [{ppo_pct.iloc[-1]:+.2f}%]",
                line=dict(color=NB_LIME, width=3.2),
                fill="tozeroy",
                fillcolor="rgba(0, 255, 102, 0.07)",
                hovertemplate="<b>" + portfolio_label + "</b>: %{y:+.2f}%<extra></extra>",
            )
        )

        last_x = x_axis.iloc[-1] if hasattr(x_axis, "iloc") else x_axis[-1]
        last_y = float(ppo_pct.iloc[-1])
        fig.add_annotation(
            x=last_x,
            y=last_y,
            text=f"<b>{last_y:+.2f}%</b>",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.2,
            arrowcolor=NB_LIME,
            ax=0,
            ay=-30,
            bgcolor=NB_LIME,
            bordercolor="#000000",
            borderwidth=2,
            font=dict(color="#000000", size=11, family="JetBrains Mono, monospace"),
            borderpad=4,
        )

    if not bnh_hist.empty and "equity" in bnh_hist.columns:
        initial_bnh = float(bnh_hist["equity"].iloc[0])
        bnh_pct = ((bnh_hist["equity"] - initial_bnh) / initial_bnh) * 100.0
        x_bnh = bnh_hist.get("timestamp", np.arange(len(bnh_hist)))
        x_axis_bnh = pd.to_datetime(x_bnh) if not isinstance(x_bnh.iloc[0], (int, np.integer)) else np.arange(len(bnh_hist))

        fig.add_trace(
            go.Scatter(
                x=x_axis_bnh,
                y=bnh_pct,
                mode="lines",
                name=f"{benchmark_label} [{bnh_pct.iloc[-1]:+.2f}%]",
                line=dict(color=NB_CYAN, width=2.2, dash="dash"),
                hovertemplate="<b>" + benchmark_label + "</b>: %{y:+.2f}%<extra></extra>",
            )
        )

    if sma_hist is not None and not sma_hist.empty and "equity" in sma_hist.columns:
        initial_sma = float(sma_hist["equity"].iloc[0])
        sma_pct = ((sma_hist["equity"] - initial_sma) / initial_sma) * 100.0
        x_sma = sma_hist.get("timestamp", np.arange(len(sma_hist)))
        x_axis_sma = pd.to_datetime(x_sma) if not isinstance(x_sma.iloc[0], (int, np.integer)) else np.arange(len(sma_hist))

        fig.add_trace(
            go.Scatter(
                x=x_axis_sma,
                y=sma_pct,
                mode="lines",
                name=f"SMA CROSSOVER [{sma_pct.iloc[-1]:+.2f}%]",
                line=dict(color=NB_YELLOW, width=1.8, dash="dot"),
                hovertemplate="<b>SMA Trend</b>: %{y:+.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=340,
        margin=dict(l=35, r=45, t=30, b=30),
        xaxis=dict(
            showgrid=True,
            gridcolor="#e2e8f0",
            gridwidth=1,
            zeroline=False,
            tickfont=dict(color=NB_MUTED, size=10, family="JetBrains Mono, monospace"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#e2e8f0",
            gridwidth=1,
            zeroline=True,
            zerolinecolor="#334155",
            ticksuffix="%",
            tickfont=dict(color=NB_MUTED, size=10, family="JetBrains Mono, monospace"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=NB_TEXT, size=10.5, family="JetBrains Mono, monospace"),
        ),
        hovermode="x unified",
    )
    return fig


def create_multi_model_equity_chart(
    model_results: Dict[str, Dict[str, Any]],
    bnh_hist: pd.DataFrame,
    sma_hist: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Plots all RL + ML + Ensemble equity curves side-by-side against benchmarks."""
    fig = go.Figure()
    palette = {
        "ENSEMBLE": (NB_LIME, 3.4, "solid"),
        "PPO": (NB_YELLOW, 2.2, "solid"),
        "A2C": (NB_PURPLE, 2.0, "solid"),
        "DQN": (NB_ORANGE, 2.0, "solid"),
        "SAC": ("#f472b6", 2.0, "solid"),
        "HIST_GBM": ("#38bdf8", 2.0, "dashdot"),
        "RANDOM_FOREST": ("#a3e635", 2.0, "dashdot"),
    }

    for label, res in model_results.items():
        hist = res.get("history", pd.DataFrame())
        if hist.empty or "equity" not in hist.columns:
            continue
        init_v = float(hist["equity"].iloc[0])
        pct = ((hist["equity"] - init_v) / init_v) * 100.0
        x_vals = hist.get("timestamp", np.arange(len(hist)))
        x_axis = pd.to_datetime(x_vals) if not isinstance(x_vals.iloc[0], (int, np.integer)) else np.arange(len(hist))
        color, width, dash = palette.get(label.upper(), (NB_TEXT, 1.8, "solid"))

        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=pct,
                mode="lines",
                name=f"{label} [{pct.iloc[-1]:+.2f}%]",
                line=dict(color=color, width=width, dash=dash),
            )
        )

    if not bnh_hist.empty and "equity" in bnh_hist.columns:
        init_b = float(bnh_hist["equity"].iloc[0])
        pct_b = ((bnh_hist["equity"] - init_b) / init_b) * 100.0
        x_vals = bnh_hist.get("timestamp", np.arange(len(bnh_hist)))
        x_axis = pd.to_datetime(x_vals) if not isinstance(x_vals.iloc[0], (int, np.integer)) else np.arange(len(bnh_hist))
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=pct_b,
                mode="lines",
                name=f"BUY & HOLD [{pct_b.iloc[-1]:+.2f}%]",
                line=dict(color=NB_CYAN, width=2.0, dash="dash"),
            )
        )

    if sma_hist is not None and not sma_hist.empty and "equity" in sma_hist.columns:
        init_s = float(sma_hist["equity"].iloc[0])
        pct_s = ((sma_hist["equity"] - init_s) / init_s) * 100.0
        x_vals = sma_hist.get("timestamp", np.arange(len(sma_hist)))
        x_axis = pd.to_datetime(x_vals) if not isinstance(x_vals.iloc[0], (int, np.integer)) else np.arange(len(sma_hist))
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=pct_s,
                mode="lines",
                name=f"SMA 20/50 [{pct_s.iloc[-1]:+.2f}%]",
                line=dict(color=NB_MUTED, width=1.6, dash="dot"),
            )
        )

    fig.update_layout(
        title="MULTI-MODEL ARENA: OUT-OF-SAMPLE CUMULATIVE RETURN (%)",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=400,
        margin=dict(l=35, r=35, t=50, b=30),
        xaxis=dict(showgrid=True, gridcolor="#e2e8f0"),
        yaxis=dict(showgrid=True, gridcolor="#e2e8f0", ticksuffix="%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
        hovermode="x unified",
    )
    return fig


def create_asset_allocation_donut(
    allocations: Dict[str, float],
    nav_display: str = "$3.84B",
) -> go.Figure:
    """Renders neo-brutalist asset allocation donut with thick border rings."""
    labels = list(allocations.keys())
    values = list(allocations.values())
    colors = [NB_YELLOW, NB_CYAN, NB_PURPLE, NB_LIME, "#6366f1"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.68,
                marker=dict(colors=colors[:len(labels)], line=dict(color="#000000", width=2.5)),
                textinfo="none",
                hoverinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Allocation: %{percent}<extra></extra>",
            )
        ]
    )

    fig.add_annotation(
        text=f"<span style='font-size:9px; color:{NB_MUTED}; font-weight:700; letter-spacing:1px; font-family:JetBrains Mono,monospace;'>NAV VALUATION</span><br><b style='font-size:17px; color:#0f172a; font-family:JetBrains Mono,monospace;'>{nav_display}</b>",
        x=0.5,
        y=0.5,
        showarrow=False,
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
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
    """Renders interactive candlestick chart with SMA overlays, volume bars, and sharp execution markers."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25],
        subplot_titles=("PRICE ACTION MICROSTRUCTURE & EXECUTIONS", "VOLUME PROFILE"),
    )

    timestamps = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.get("Date", np.arange(len(df))))

    fig.add_trace(
        go.Candlestick(
            x=timestamps,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color=NB_LIME,
            decreasing_line_color=NB_RED,
        ),
        row=1,
        col=1,
    )

    if "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["sma_20"], mode="lines", name="SMA 20", line=dict(color=NB_YELLOW, width=1.6)),
            row=1,
            col=1,
        )
    if "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=timestamps, y=df["sma_50"], mode="lines", name="SMA 50", line=dict(color=NB_CYAN, width=1.6)),
            row=1,
            col=1,
        )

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
                    name="BUY SIGNAL",
                    marker=dict(symbol="triangle-up", size=13, color=NB_LIME, line=dict(width=2, color="#000000")),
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
                    name="SELL SIGNAL",
                    marker=dict(symbol="triangle-down", size=13, color=NB_RED, line=dict(width=2, color="#000000")),
                ),
                row=1,
                col=1,
            )

    vol_colors = [NB_LIME if c >= o else NB_RED for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(x=timestamps, y=df["Volume"], name="Volume", marker_color=vol_colors, opacity=0.8),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=540,
        xaxis_rangeslider_visible=False,
        margin=dict(l=35, r=35, t=35, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


def create_drawdown_chart(
    ppo_hist: pd.DataFrame,
    bnh_hist: pd.DataFrame,
    sma_hist: Optional[pd.DataFrame] = None,
    agent_label: str = "ACTIVE AGENT",
) -> go.Figure:
    """Plots underwater portfolio drawdown curves with neo-brutalist styling."""
    fig = go.Figure()

    series_data = [
        (agent_label, ppo_hist, NB_LIME),
        ("BUY & HOLD", bnh_hist, NB_CYAN),
    ]
    if sma_hist is not None and not sma_hist.empty:
        series_data.append(("SMA CROSSOVER", sma_hist, NB_YELLOW))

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
                    line=dict(color=color, width=1.8),
                )
            )

    fig.update_layout(
        title="UNDERWATER PORTFOLIO DRAWDOWN PROFILE (%)",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=280,
        xaxis_title="",
        yaxis_title="Drawdown (%)",
        margin=dict(l=35, r=35, t=45, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


def create_monte_carlo_stress_chart(
    initial_equity: float = 100_000.0,
    daily_vol: float = 0.012,
    drift: float = 0.0004,
    days: int = 120,
    num_simulations: int = 100,
    currency: str = "$",
) -> go.Figure:
    """Generates an interactive Monte Carlo stochastic stress-testing simulation."""
    np.random.seed(42)
    dt = 1.0
    sim_returns = np.random.normal((drift - 0.5 * daily_vol**2) * dt, daily_vol * np.sqrt(dt), size=(days, num_simulations))
    price_paths = initial_equity * np.exp(np.vstack([np.zeros((1, num_simulations)), np.cumsum(sim_returns, axis=0)]))

    p5 = np.percentile(price_paths, 5, axis=1)
    p25 = np.percentile(price_paths, 25, axis=1)
    p50 = np.percentile(price_paths, 50, axis=1)
    p75 = np.percentile(price_paths, 75, axis=1)
    p95 = np.percentile(price_paths, 95, axis=1)
    t = np.arange(days + 1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=p95, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=p5, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 240, 255, 0.07)", name="90% Confidence Interval"))
    fig.add_trace(go.Scatter(x=t, y=p75, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=p25, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 255, 102, 0.12)", name="50% Confidence Interval"))
    fig.add_trace(go.Scatter(x=t, y=p50, mode="lines", name="Median Trajectory", line=dict(color=NB_LIME, width=2.8)))
    fig.add_trace(go.Scatter(x=t, y=np.min(price_paths, axis=1), mode="lines", name="Worst Case Stress Path", line=dict(color=NB_RED, width=2.0, dash="dot")))

    fig.update_layout(
        title=f"MONTE CARLO STOCHASTIC STRESS TESTING ({num_simulations} PATHS)",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=340,
        xaxis_title="Horizon (Trading Days Ahead)",
        yaxis_title=f"Projected Equity ({currency})",
        margin=dict(l=35, r=35, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


def create_correlation_matrix_chart(corr_df: Optional[pd.DataFrame] = None, title: str = "CROSS-ASSET REGIME CORRELATION MATRIX") -> go.Figure:
    """Renders cross-asset correlation matrix heatmap computed from actual returns or default fallback."""
    if corr_df is not None and not corr_df.empty:
        assets = list(corr_df.columns)
        corr_matrix = corr_df.values
    else:
        assets = ["SPY", "NVDA", "MSFT", "AAPL", "BTC-USD", "ETH-USD"]
        corr_matrix = np.array([
            [1.00, 0.78, 0.82, 0.85, 0.42, 0.45],
            [0.78, 1.00, 0.72, 0.69, 0.48, 0.52],
            [0.82, 0.72, 1.00, 0.79, 0.38, 0.41],
            [0.85, 0.69, 0.79, 1.00, 0.35, 0.39],
            [0.42, 0.48, 0.38, 0.35, 1.00, 0.86],
            [0.45, 0.52, 0.41, 0.39, 0.86, 1.00],
        ])

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix,
            x=assets,
            y=assets,
            colorscale=[[0.0, NB_RED], [0.5, "#e2e8f0"], [1.0, NB_LIME]],
            zmin=-0.5,
            zmax=1.0,
            text=np.round(corr_matrix, 2),
            texttemplate="%{text}",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#ffffff"),
            colorbar=dict(title="Corr", tickfont=dict(color=NB_MUTED, size=9)),
        )
    )

    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=380,
        margin=dict(l=35, r=35, t=45, b=35),
    )
    return fig


def create_regime_distribution_chart(regime_labels: np.ndarray, regime_names: Dict[int, str]) -> go.Figure:
    """Visualizes distribution of market regimes as an interactive donut chart."""
    labels, counts = np.unique(regime_labels, return_counts=True)
    names = [regime_names.get(int(l), f"Regime {l}") for l in labels]
    colors = [NB_LIME, NB_RED, NB_YELLOW, NB_PURPLE]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=names,
                values=counts,
                hole=0.55,
                marker=dict(colors=colors[:len(labels)], line=dict(color="#000000", width=2)),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=260,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    return fig


def create_monthly_returns_heatmap(df: pd.DataFrame, title: str = "MONTHLY & YEARLY RETURN MATRIX HEATMAP (%)") -> go.Figure:
    """Renders an institutional Year × Month return calendar heatmap from OHLCV series."""
    close_series = df["Close"].copy()
    if not isinstance(close_series.index, pd.DatetimeIndex):
        close_series.index = pd.to_datetime(close_series.index)

    monthly_close = close_series.resample("ME").last() if hasattr(close_series, "resample") else close_series
    monthly_ret = monthly_close.pct_change().dropna() * 100.0

    if monthly_ret.empty:
        return go.Figure()

    ret_df = pd.DataFrame({
        "Year": monthly_ret.index.year,
        "Month": monthly_ret.index.month,
        "Ret": monthly_ret.values,
    })
    month_names = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    pivot = ret_df.pivot(index="Year", columns="Month", values="Ret")
    for m in range(1, 13):
        if m not in pivot.columns:
            pivot[m] = np.nan
    pivot = pivot[sorted(pivot.columns)]
    pivot.columns = month_names

    text_vals = [[f"{v:+.1f}%" if not np.isnan(v) else "-" for v in row] for row in pivot.values]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=month_names,
            y=[str(y) for y in pivot.index],
            colorscale=[[0.0, NB_RED], [0.5, "#f1f5f9"], [1.0, NB_LIME]],
            zmid=0.0,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#ffffff"),
            xgap=3,
            ygap=3,
            colorbar=dict(title="%", tickfont=dict(color=NB_MUTED, size=9)),
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=310,
        margin=dict(l=40, r=30, t=45, b=30),
        yaxis=dict(autorange="reversed", tickfont=dict(family="JetBrains Mono, monospace", size=11)),
        xaxis=dict(tickfont=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


def create_orderglow_lob_chart(lob_df: pd.DataFrame, spot_price: float, currency: str = "$") -> go.Figure:
    """Renders OrderGlow Limit Order Book (LOB) glowing Bid/Ask liquidity walls."""
    fig = go.Figure()

    # Bid walls (Acid Lime glow)
    fig.add_trace(
        go.Bar(
            y=lob_df["Bid_Price"].astype(str),
            x=lob_df["Bid_Size"],
            orientation="h",
            name="BID LIQUIDITY WALL",
            marker=dict(color="rgba(0, 255, 102, 0.78)", line=dict(color=NB_LIME, width=1.8)),
            hovertemplate=f"Bid {currency}%{{y}}: %{{x:,}} units<extra></extra>",
        )
    )

    # Ask walls (Crimson glow, plotted negative for mirror depth book)
    fig.add_trace(
        go.Bar(
            y=lob_df["Ask_Price"].astype(str),
            x=-lob_df["Ask_Size"],
            orientation="h",
            name="ASK LIQUIDITY WALL",
            marker=dict(color="rgba(255, 51, 102, 0.78)", line=dict(color=NB_RED, width=1.8)),
            hovertemplate=f"Ask {currency}%{{y}}: %{{x:,}} units<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"ORDERGLOW: LIVE LOB LIQUIDITY DEPTH LADDER (SPOT: {currency}{spot_price:,.2f})",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=390,
        barmode="relative",
        xaxis_title="Ask Density (-)  |  Bid Density (+)",
        yaxis_title=f"Price Level ({currency})",
        margin=dict(l=60, r=30, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


def create_orderflow_cvd_chart(of_df: pd.DataFrame, currency: str = "$") -> go.Figure:
    """Renders Price vs Institutional VWAP Bands and Cumulative Volume Delta (CVD) Orderflow."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.58, 0.42],
        subplot_titles=(f"SPOT PRICE VS VWAP & ±1.5σ LIQUIDITY BANDS ({currency})", "CUMULATIVE VOLUME DELTA (CVD) & BUY/SELL FLOW"),
    )

    tail_df = of_df.tail(150)
    x_idx = tail_df.index

    # VWAP Bands
    fig.add_trace(go.Scatter(x=x_idx, y=tail_df["vwap_upper"], mode="lines", line=dict(width=0), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_idx, y=tail_df["vwap_lower"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 240, 255, 0.08)", name="VWAP ±1.5σ Band"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_idx, y=tail_df["vwap_20"], mode="lines", name="VWAP (20D)", line=dict(color=NB_YELLOW, width=1.8, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_idx, y=tail_df["Close"], mode="lines", name="Close Price", line=dict(color="#ffffff", width=2.2)), row=1, col=1)

    # CVD + Volume Delta Bars
    delta_colors = [NB_LIME if v >= 0 else NB_RED for v in tail_df["volume_delta"]]
    fig.add_trace(go.Bar(x=x_idx, y=tail_df["volume_delta"], name="Bar Delta", marker_color=delta_colors, opacity=0.6), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_idx, y=tail_df["cvd"], mode="lines", name="Cumulative Vol Delta (CVD)", line=dict(color=NB_CYAN, width=2.4)), row=2, col=1)

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=470,
        margin=dict(l=40, r=30, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
        hovermode="x unified",
    )
    return fig


def create_option_greeks_heatmap(surface_df: pd.DataFrame, metric: str = "IV_Pct") -> go.Figure:
    """Renders Strike × Expiry (DTE) Heatmap for IV Surface or Greeks (Delta, Gamma, Theta, Vega)."""
    labels_map = {
        "IV_Pct": ("IMPLIED VOLATILITY SURFACE (%)", [[0.0, "#f1f5f9"], [0.5, NB_CYAN], [1.0, NB_YELLOW]], ".1f"),
        "Call_Delta": ("CALL DELTA (Δ) SURFACE", [[0.0, "#f1f5f9"], [0.5, NB_CYAN], [1.0, NB_LIME]], ".2f"),
        "Put_Delta": ("PUT DELTA (Δ) SURFACE", [[0.0, NB_RED], [0.5, "#e2e8f0"], [1.0, "#f1f5f9"]], ".2f"),
        "Gamma": ("GAMMA (Γ) CONVEXITY HEATMAP", [[0.0, "#f1f5f9"], [0.5, NB_PURPLE], [1.0, NB_LIME]], ".4f"),
        "Theta": ("THETA (Θ) DAILY TIME DECAY", [[0.0, NB_RED], [0.5, "#e2e8f0"], [1.0, "#f1f5f9"]], ".2f"),
        "Vega": ("VEGA (𝒱) VOLATILITY SENSITIVITY", [[0.0, "#f1f5f9"], [0.5, NB_YELLOW], [1.0, NB_LIME]], ".2f"),
    }
    title, cscale, fmt = labels_map.get(metric, (metric, [[0.0, "#f1f5f9"], [1.0, NB_LIME]], ".2f"))

    pivot = surface_df.pivot(index="Strike", columns="DTE", values=metric).sort_index(ascending=False)
    text_vals = [[f"{v:{fmt}}" for v in row] for row in pivot.values]

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[f"{d} DTE" for d in pivot.columns],
            y=[f"{s:,.0f}" for s in pivot.index],
            colorscale=cscale,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#ffffff"),
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=420,
        xaxis_title="Expiration Horizon (Days to Expiry)",
        yaxis_title="Strike Price",
        margin=dict(l=55, r=30, t=45, b=35),
    )
    return fig


def create_gamma_exposure_chart(gex_df: pd.DataFrame, spot_price: float, currency: str = "$") -> go.Figure:
    """Renders Dealer Net Gamma Exposure (GEX) across strike prices."""
    colors = [NB_LIME if v >= 0 else NB_RED for v in gex_df["Net_GEX"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=gex_df["Strike"].astype(str),
                y=gex_df["Net_GEX"],
                marker_color=colors,
                marker_line=dict(color="#000000", width=1.2),
                name="Net Dealer GEX",
            )
        ]
    )
    fig.update_layout(
        title=f"DEALER GAMMA EXPOSURE (GEX) PROFILE (SPOT: {currency}{spot_price:,.2f})",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=310,
        xaxis_title="Strike Price",
        yaxis_title="Gamma Exposure ($/1% Move)",
        margin=dict(l=40, r=30, t=45, b=35),
    )
    return fig


def create_volatility_smile_chart(surface_df: pd.DataFrame, spot_price: float, currency: str = "$") -> go.Figure:
    """Renders Implied Volatility Smile / Skew curves across multiple expirations."""
    fig = go.Figure()
    colors = [NB_RED, NB_YELLOW, NB_LIME, NB_CYAN, NB_PURPLE]
    for i, dte in enumerate(sorted(surface_df["DTE"].unique())):
        sub = surface_df[surface_df["DTE"] == dte].sort_values("Strike")
        fig.add_trace(
            go.Scatter(
                x=sub["Strike"],
                y=sub["IV_Pct"],
                mode="lines+markers",
                name=f"{dte} DTE",
                line=dict(color=colors[i % len(colors)], width=2.2),
                marker=dict(size=6),
            )
        )
    fig.add_vline(x=spot_price, line_dash="dash", line_color="#ffffff", annotation_text=f"SPOT {currency}{spot_price:,.0f}")
    fig.update_layout(
        title="IMPLIED VOLATILITY SKEW / SMILE TERM STRUCTURE",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=310,
        xaxis_title=f"Strike Price ({currency})",
        yaxis_title="Implied Volatility (%)",
        margin=dict(l=40, r=30, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


def create_option_payoff_chart(payoff_data: Dict[str, Any], spot_price: float, currency: str = "$") -> go.Figure:
    """Renders Option Strategy Payoff at Expiration vs T+0 BSM Mark-to-Market curve."""
    fig = go.Figure()
    x = payoff_data["spot_range"]
    fig.add_trace(go.Scatter(x=x, y=payoff_data["expiry_pnl"], mode="lines", name="At Expiration Payoff", line=dict(color=NB_LIME, width=3.0), fill="tozeroy", fillcolor="rgba(0, 255, 102, 0.06)"))
    fig.add_trace(go.Scatter(x=x, y=payoff_data["t0_pnl"], mode="lines", name="T+0 Theoretical BSM Curve", line=dict(color=NB_CYAN, width=2.2, dash="dash")))
    fig.add_hline(y=0, line_color="#475569", line_width=1.5)
    fig.add_vline(x=spot_price, line_dash="dot", line_color=NB_YELLOW, annotation_text=f"SPOT {currency}{spot_price:,.0f}")

    fig.update_layout(
        title=f"OPTION STRATEGY PAYOFF: {payoff_data['strategy'].upper()}",
        template="plotly_white",
        paper_bgcolor=NB_CARD_BG,
        plot_bgcolor=NB_CARD_BG,
        height=340,
        xaxis_title=f"Underlying Price at Expiry ({currency})",
        yaxis_title=f"Strategy P&L ({currency} / contract)",
        margin=dict(l=40, r=30, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="JetBrains Mono, monospace", size=10)),
    )
    return fig


create_equity_curves_chart = create_cumulative_performance_chart

__all__ = [
    "create_cumulative_performance_chart",
    "create_multi_model_equity_chart",
    "create_equity_curves_chart",
    "create_asset_allocation_donut",
    "create_candlestick_chart",
    "create_drawdown_chart",
    "create_monte_carlo_stress_chart",
    "create_correlation_matrix_chart",
    "create_regime_distribution_chart",
    "create_monthly_returns_heatmap",
    "create_orderglow_lob_chart",
    "create_orderflow_cvd_chart",
    "create_option_greeks_heatmap",
    "create_gamma_exposure_chart",
    "create_volatility_smile_chart",
    "create_option_payoff_chart",
]
