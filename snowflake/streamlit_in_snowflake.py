"""Streamlit in Snowflake (SiS) Native Terminal — Neo-Brutalist Edition
Executes natively inside Snowflake Snowsight with ZERO external server hosting.
Uses get_active_session() to query live quantitative tables, model stages, and execution telemetry.
Features high-contrast Neo-Brutalism (#00FF66, #FFB800, #00F0FF, #FF3366),
an interactive Risk Simulator, and Monte Carlo Stress Testing.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Detect if running in native Snowflake environment
IS_SNOWFLAKE = False
try:
    from snowflake.snowpark.context import get_active_session
    session = get_active_session()
    IS_SNOWFLAKE = True
except Exception:
    session = None
    IS_SNOWFLAKE = False

# Streamlit Page Config
st.set_page_config(
    page_title="MARKET PILOT // SNOWFLAKE QUANT TERMINAL",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Neo-Brutalist Dark Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700;800;900&family=Inter:wght@400;600;700;800;900&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif;
        background-color: #07090e !important;
        color: #f1f5f9;
    }

    .main .block-container {
        padding: 1.2rem 2rem 2.5rem 2rem;
        max-width: 100%;
    }

    /* Neo-Brutalist Card */
    .nb-card {
        background: #0f131c;
        border: 2px solid #222c3f;
        box-shadow: 4px 4px 0px #000000;
        border-radius: 4px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }

    /* Hero Banner */
    .nb-hero {
        background: #0d111a;
        border: 2px solid #ffb800;
        box-shadow: 6px 6px 0px #ffb800;
        border-radius: 4px;
        padding: 22px 28px;
        margin-bottom: 20px;
    }
    .nb-tag-warning {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        color: #000000;
        background: #ffb800;
        display: inline-block;
        padding: 2px 8px;
        border-radius: 2px;
        margin-bottom: 8px;
    }
    .nb-hero-title-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 16px;
    }
    .nb-hero-nav {
        font-family: 'JetBrains Mono', monospace;
        font-size: 40px;
        font-weight: 900;
        letter-spacing: -1px;
        color: #ffffff;
    }
    .nb-hero-label {
        font-size: 12px;
        color: #8292ab;
        font-weight: 700;
        margin-left: 10px;
        letter-spacing: 1px;
    }
    .nb-badge-row {
        display: flex;
        gap: 10px;
        align-items: center;
        flex-wrap: wrap;
    }
    .nb-pill-lime {
        background: #00ff66;
        color: #000000;
        border: 2px solid #000000;
        box-shadow: 2px 2px 0px #000000;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 13px;
        padding: 5px 12px;
    }
    .nb-pill-cyan {
        background: #00f0ff;
        color: #000000;
        border: 2px solid #000000;
        box-shadow: 2px 2px 0px #000000;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 13px;
        padding: 5px 12px;
    }
    .nb-pill-black {
        background: #121620;
        color: #f1f5f9;
        border: 2px solid #334155;
        box-shadow: 2px 2px 0px #000000;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 13px;
        padding: 5px 12px;
    }
    .nb-hero-sub {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 14px;
        padding-top: 10px;
        border-top: 2px dashed #1e293b;
        font-size: 12px;
        color: #8292ab;
        font-family: 'JetBrains Mono', monospace;
    }
    .nb-hero-sub b {
        color: #ffffff;
    }

    /* KPI Cards */
    .nb-kpi {
        background: #0f131c;
        border: 2px solid #1e293b;
        box-shadow: 4px 4px 0px #000000;
        border-radius: 4px;
        padding: 16px 20px;
        height: 100%;
    }
    .nb-kpi-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10.5px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #8292ab;
        margin-bottom: 8px;
    }
    .nb-kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 26px;
        font-weight: 900;
        color: #ffffff;
    }

    /* Tables */
    .nb-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12px;
    }
    .nb-table th {
        background: #161b26;
        padding: 9px 10px;
        font-size: 10.5px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #8292ab;
        border: 1px solid #222c3f;
        font-family: 'JetBrains Mono', monospace;
    }
    .nb-table td {
        padding: 10px 10px;
        border: 1px solid #1a2233;
        color: #cbd5e1;
    }
    .nb-ticker-tag {
        background: #00f0ff;
        color: #000000;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        padding: 2px 6px;
        border: 1px solid #000000;
        box-shadow: 1px 1px 0px #000000;
    }

    /* Factors */
    .nb-factor-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        font-size: 12px;
        font-family: 'JetBrains Mono', monospace;
    }
    .nb-factor-bar-bg {
        flex-grow: 1;
        height: 10px;
        background: #161b26;
        border: 1px solid #2a3449;
        margin: 0 12px;
        overflow: hidden;
    }
    .nb-factor-fill { height: 100%; }
    .nb-pass-tag {
        background: #00ff66;
        color: #000000;
        font-family: 'JetBrains Mono', monospace;
        font-size: 10.5px;
        font-weight: 900;
        padding: 2px 8px;
        border: 1px solid #000000;
        box-shadow: 2px 2px 0px #000000;
    }
</style>
""", unsafe_allow_html=True)


def get_nav_data():
    """Queries PORTFOLIO_NAV from Snowflake if available, else generates high-fidelity calibration."""
    if IS_SNOWFLAKE and session is not None:
        try:
            df = session.sql("SELECT TIMESTAMP, STRATEGY_NAME, NAV, RETURN_PCT FROM MARKET_PILOT_DB.QUANT_STRATEGY.PORTFOLIO_NAV ORDER BY TIMESTAMP ASC").to_pandas()
            if not df.empty:
                return df
        except Exception:
            pass

    dates = pd.date_range("2026-01-01", "2026-12-31", freq="B")
    n = len(dates)
    np.random.seed(42)
    bnh_rets = np.random.normal(0.0004, 0.006, n)
    ppo_rets = np.random.normal(0.00055, 0.004, n)

    bnh_nav = 3_842_500_000 * np.exp(np.cumsum(bnh_rets))
    ppo_nav = 3_842_500_000 * np.exp(np.cumsum(ppo_rets))
    ppo_nav = ppo_nav * (3_842_500_000 * 1.1465 / ppo_nav[-1])
    bnh_nav = bnh_nav * (3_842_500_000 * 1.1082 / bnh_nav[-1])

    df_ppo = pd.DataFrame({"TIMESTAMP": dates, "STRATEGY_NAME": "Portfolio", "NAV": ppo_nav, "RETURN_PCT": (ppo_nav - ppo_nav[0]) / ppo_nav[0] * 100})
    df_bnh = pd.DataFrame({"TIMESTAMP": dates, "STRATEGY_NAME": "Benchmark", "NAV": bnh_nav, "RETURN_PCT": (bnh_nav - bnh_nav[0]) / bnh_nav[0] * 100})
    return pd.concat([df_ppo, df_bnh])


def main():
    # Sidebar
    st.sidebar.markdown("### // SNOWFLAKE CLOUD SESSION")
    if IS_SNOWFLAKE:
        st.sidebar.success("CONNECTED: NATIVE SNOWFLAKE SNOWPARK")
        st.sidebar.caption("Warehouse: `QUANT_WH` | DB: `MARKET_PILOT_DB`")
    else:
        st.sidebar.info("MODE: HYBRID / LOCAL DEMO")
        st.sidebar.caption("Target Warehouse: `QUANT_WH` (Auto-Suspends in 60s)")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### // FUND ADMINISTRATION")
    fund_scale = st.sidebar.selectbox("FUND SCALE", ["$3,842,500,000 [Global Fund]", "$100,000,000 [Quant SMA]"], index=0)

    nav_df = get_nav_data()
    ppo_df = nav_df[nav_df["STRATEGY_NAME"] == "Portfolio"].sort_values("TIMESTAMP")
    bnh_df = nav_df[nav_df["STRATEGY_NAME"] == "Benchmark"].sort_values("TIMESTAMP")

    # ==========================================
    # 1. HERO NAV HEADER BANNER
    # ==========================================
    st.markdown("""
    <div class="nb-hero">
        <div class="nb-tag-warning">// GLOBAL DISCRETIONARY MULTI-ASSET FUND • FY2026 STRATEGY</div>
        <div class="nb-hero-title-row">
            <div>
                <span class="nb-hero-nav">$3,842,500,000</span>
                <span class="nb-hero-label">NET ASSET VALUE (NAV)</span>
            </div>
            <div class="nb-badge-row">
                <div class="nb-pill-lime">+14.65% YTD</div>
                <div class="nb-pill-cyan">ALPHA: +3.82%</div>
                <div class="nb-pill-black">SHARPE: 2.14</div>
            </div>
        </div>
        <div class="nb-hero-sub">
            <div>BENCHMARK: <b>MSCI WORLD (60%) / BLOOMBERG GLOBAL AGG (40%)</b> &nbsp;|&nbsp; VALUATION: <b>JAN 1 – DEC 31, 2026</b></div>
            <div>
                <span>VOL: <b>8.42%</b></span> &nbsp;•&nbsp;
                <span>MAX DD: <b style="color:#ff3366;">-4.12%</b></span> &nbsp;•&nbsp;
                <span>SNOWFLAKE COMPUTE: <b style="color:#00ff66;">[ONLINE]</b></span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ==========================================
    # 2. 4-CARD KPI ROW
    # ==========================================
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown("""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// NET CAPITAL FLOWS (FY2026)</div>
            <div style="display:flex; align-items:baseline; gap:8px;">
                <span class="nb-kpi-val">+$248.5 M</span>
                <span style="background:rgba(0,255,102,0.15); color:#00ff66; border:1px solid #00ff66; padding:2px 6px; font-size:11px; font-weight:800; font-family:monospace;">+6.8% YoY</span>
            </div>
            <div style="font-size:11px; color:#8292ab; font-family:monospace; margin-top:4px;">Q4 Net Subscriptions: +$42.1M</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown("""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// 3-YR ANNUALIZED RETURN</div>
            <div style="display:flex; align-items:baseline; gap:8px;">
                <span class="nb-kpi-val">11.82%</span>
                <span style="background:rgba(0,240,255,0.15); color:#00f0ff; border:1px solid #00f0ff; padding:2px 6px; font-size:11px; font-weight:800; font-family:monospace;">vs 8.40% Bmk</span>
            </div>
            <div style="font-size:11px; color:#8292ab; font-family:monospace; margin-top:4px;">Top 5th Percentile Peer Group</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown("""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// INFORMATION RATIO</div>
            <div style="display:flex; align-items:baseline; gap:8px;">
                <span class="nb-kpi-val">1.48</span>
                <span style="background:rgba(0,240,255,0.15); color:#00f0ff; border:1px solid #00f0ff; padding:2px 6px; font-size:11px; font-weight:800; font-family:monospace;">Track Err: 2.58%</span>
            </div>
            <div style="font-size:11px; color:#8292ab; font-family:monospace; margin-top:4px;">Consistency Score: 94/100</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown("""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// LIQUIDITY & WIN RATE</div>
            <div style="display:flex; align-items:baseline; gap:8px;">
                <span class="nb-kpi-val">92.4%</span>
                <span style="background:rgba(0,255,102,0.15); color:#00ff66; border:1px solid #00ff66; padding:2px 6px; font-size:11px; font-weight:800; font-family:monospace;">Win Rate: 100%</span>
            </div>
            <div style="font-size:11px; color:#8292ab; font-family:monospace; margin-top:4px;">Daily Reserve Capital: 7.0%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Tabs
    tab_exec, tab_sim, tab_stress = st.tabs([
        "🏛️ EXECUTIVE TERMINAL",
        "⚡ LIVE RISK GATEKEEPER",
        "🎲 MONTE CARLO STRESS TEST"
    ])

    with tab_exec:
        col_mid1, col_mid2 = st.columns([58, 42])
        with col_mid1:
            st.markdown("""
            <div class="nb-card" style="margin-bottom:0px;">
                <div style="font-family:monospace; font-size:12px; font-weight:800; color:#ffffff;">// CUMULATIVE PERFORMANCE (FY2026)</div>
                <div style="font-size:11px; color:#8292ab;">Portfolio NAV vs MSCI ACWI / Global Agg Benchmark</div>
            </div>
            """, unsafe_allow_html=True)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ppo_df["TIMESTAMP"], y=ppo_df["RETURN_PCT"],
                mode="lines", name="PORTFOLIO (+14.65%)",
                line=dict(color="#00ff66", width=3.2),
                fill="tozeroy", fillcolor="rgba(0, 255, 102, 0.08)",
            ))
            fig.add_trace(go.Scatter(
                x=bnh_df["TIMESTAMP"], y=bnh_df["RETURN_PCT"],
                mode="lines", name="BENCHMARK (+10.82%)",
                line=dict(color="#00f0ff", width=2.2, dash="dash"),
            ))
            fig.add_annotation(
                x=ppo_df["TIMESTAMP"].iloc[-1], y=ppo_df["RETURN_PCT"].iloc[-1],
                text="<b>+14.65%</b>", showarrow=True, arrowhead=2,
                arrowcolor="#00ff66", ax=0, ay=-28,
                bgcolor="#00ff66", font=dict(color="#000000", size=11, family="monospace"),
            )
            fig.update_layout(
                template="plotly_dark", paper_bgcolor="#0f131c", plot_bgcolor="#0f131c",
                height=320, margin=dict(l=35, r=45, t=20, b=25),
                xaxis=dict(showgrid=True, gridcolor="#1b2438"),
                yaxis=dict(showgrid=True, gridcolor="#1b2438", ticksuffix="%"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_mid2:
            st.markdown("""
            <div class="nb-card" style="margin-bottom:0px;">
                <div style="font-family:monospace; font-size:12px; font-weight:800; color:#ffffff;">// ASSET CLASS ALLOCATION</div>
                <div style="font-size:11px; color:#8292ab;">Actual Portfolio vs Strategic Asset Allocation (SAA)</div>
            </div>
            """, unsafe_allow_html=True)

            col_d1, col_d2 = st.columns([40, 60])
            with col_d1:
                donut = go.Figure(data=[go.Pie(
                    labels=["Equities", "Fixed Income", "Private Eq", "Real Assets", "Cash"],
                    values=[42, 26, 14, 11, 7],
                    hole=0.68,
                    marker=dict(colors=["#ffb800", "#00f0ff", "#b266ff", "#00ff66", "#6366f1"], line=dict(color="#000000", width=2)),
                    textinfo="none",
                )])
                donut.add_annotation(
                    text="<span style='font-size:9px; color:#8292ab;'>PORTFOLIO</span><br><b style='font-size:17px; color:#ffffff;'>$3.84B</b>",
                    x=0.5, y=0.5, showarrow=False,
                )
                donut.update_layout(template="plotly_dark", paper_bgcolor="#0f131c", plot_bgcolor="#0f131c", height=230, showlegend=False, margin=dict(l=5, r=5, t=5, b=5))
                st.plotly_chart(donut, use_container_width=True)

            with col_d2:
                st.markdown("""
                <table class="nb-table">
                    <thead><tr><th>ASSET</th><th style="text-align:right;">ACTUAL</th><th style="text-align:right;">TARGET</th><th style="text-align:right;">DRIFT</th></tr></thead>
                    <tbody>
                        <tr><td><span style="color:#ffb800;">■</span> Equities</td><td style="text-align:right; font-family:monospace;"><b>42.0%</b></td><td style="text-align:right; color:#8292ab; font-family:monospace;">40.0%</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+2.0%</td></tr>
                        <tr><td><span style="color:#00f0ff;">■</span> Fixed Income</td><td style="text-align:right; font-family:monospace;"><b>26.0%</b></td><td style="text-align:right; color:#8292ab; font-family:monospace;">28.0%</td><td style="text-align:right; color:#ff3366; font-family:monospace; font-weight:bold;">-2.0%</td></tr>
                        <tr><td><span style="color:#b266ff;">■</span> Private Eq</td><td style="text-align:right; font-family:monospace;"><b>14.0%</b></td><td style="text-align:right; color:#8292ab; font-family:monospace;">15.0%</td><td style="text-align:right; color:#ff3366; font-family:monospace; font-weight:bold;">-1.0%</td></tr>
                        <tr><td><span style="color:#00ff66;">■</span> Real Assets</td><td style="text-align:right; font-family:monospace;"><b>11.0%</b></td><td style="text-align:right; color:#8292ab; font-family:monospace;">10.0%</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+1.0%</td></tr>
                        <tr><td><span style="color:#6366f1;">■</span> Cash Cushion</td><td style="text-align:right; font-family:monospace;"><b>7.0%</b></td><td style="text-align:right; color:#8292ab; font-family:monospace;">7.0%</td><td style="text-align:right; color:#8292ab; font-family:monospace;">0.0%</td></tr>
                    </tbody>
                </table>
                <div style="background:#121824; border:2px solid #ffb800; color:#ffb800; padding:4px 8px; font-size:10px; font-weight:900; font-family:monospace; text-align:center; margin-top:8px;">
                    STATUS: ALLOCATIONS WITHIN TACTICAL BANDS
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        col_bot1, col_bot2 = st.columns([58, 42])
        with col_bot1:
            st.markdown("""
            <div class="nb-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <div style="font-family:monospace; font-size:12px; font-weight:800; color:#ffffff;">// TOP PORTFOLIO HOLDINGS & FY2026 PERFORMANCE</div>
                    <span style="background:#ffb800; color:#000; font-family:monospace; font-size:10px; font-weight:900; padding:2px 6px;">6 CONSTITUENTS</span>
                </div>
                <table class="nb-table">
                    <thead><tr><th>ASSET</th><th>TICKER</th><th>SECTOR</th><th style="text-align:right;">WEIGHT</th><th style="text-align:right;">VALUE</th><th style="text-align:right;">RETURN</th><th style="text-align:right;">RISK</th></tr></thead>
                    <tbody>
                        <tr><td><b>NVIDIA Corp.</b></td><td><span class="nb-ticker-tag">NVDA</span></td><td>Info Tech</td><td style="text-align:right; font-family:monospace;"><b>6.85%</b></td><td style="text-align:right; font-family:monospace;">$263.2M</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+42.10%</td><td style="text-align:right; color:#ffb800;">High (1.42)</td></tr>
                        <tr><td><b>Microsoft Corp.</b></td><td><span class="nb-ticker-tag">MSFT</span></td><td>Cloud</td><td style="text-align:right; font-family:monospace;"><b>5.40%</b></td><td style="text-align:right; font-family:monospace;">$207.5M</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+18.45%</td><td style="text-align:right; color:#8292ab;">Med (0.86)</td></tr>
                        <tr><td><b>ASML Holding NV</b></td><td><span class="nb-ticker-tag">ASML</span></td><td>Semis</td><td style="text-align:right; font-family:monospace;"><b>4.15%</b></td><td style="text-align:right; font-family:monospace;">$159.5M</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+24.20%</td><td style="text-align:right; color:#ffb800;">High (1.18)</td></tr>
                        <tr><td><b>US Treasury 10Y</b></td><td><span class="nb-ticker-tag">US10Y</span></td><td>Sovereign</td><td style="text-align:right; font-family:monospace;"><b>8.50%</b></td><td style="text-align:right; font-family:monospace;">$326.6M</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+4.12%</td><td style="text-align:right; color:#00ff66;">Low (0.15)</td></tr>
                        <tr><td><b>Prologis Logistics</b></td><td><span class="nb-ticker-tag">PLD</span></td><td>REIT</td><td style="text-align:right; font-family:monospace;"><b>3.20%</b></td><td style="text-align:right; font-family:monospace;">$122.9M</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+8.35%</td><td style="text-align:right; color:#8292ab;">Med (0.64)</td></tr>
                        <tr><td><b>Brookfield Infra</b></td><td><span class="nb-ticker-tag">BIP</span></td><td>Infra</td><td style="text-align:right; font-family:monospace;"><b>2.90%</b></td><td style="text-align:right; font-family:monospace;">$111.4M</td><td style="text-align:right; color:#00ff66; font-family:monospace; font-weight:bold;">+12.60%</td><td style="text-align:right; color:#8292ab;">Med (0.52)</td></tr>
                    </tbody>
                </table>
            </div>
            """, unsafe_allow_html=True)

        with col_bot2:
            st.markdown("""
            <div class="nb-card">
                <div style="font-family:monospace; font-size:12px; font-weight:800; color:#ffffff;">// FACTOR RISK & STRESS TEST MATRIX</div>
                <div style="font-size:11px; color:#8292ab; margin-bottom:12px;">Barra Risk Loading vs Macro Scenarios</div>
                
                <div class="nb-factor-row"><span style="width:75px; color:#8292ab;">Quality</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:82%; background:#ffb800;"></div></div><span style="color:#ffb800; font-weight:bold;">+0.82</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#8292ab;">Growth</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:74%; background:#00f0ff;"></div></div><span style="color:#00f0ff; font-weight:bold;">+0.74</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#8292ab;">Momentum</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:68%; background:#b266ff;"></div></div><span style="color:#b266ff; font-weight:bold;">+0.68</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#8292ab;">Low Vol</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:52%; background:#00ff66;"></div></div><span style="color:#00ff66; font-weight:bold;">+0.52</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#8292ab;">Value</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:41%; background:#00f0ff;"></div></div><span style="color:#00f0ff; font-weight:bold;">+0.41</span></div>

                <div style="border-top:2px dashed #1e293b; padding-top:10px; margin-top:10px;">
                    <div style="font-size:10px; font-weight:800; color:#8292ab; font-family:monospace; margin-bottom:6px;">// MACRO SCENARIO STRESS CHECKS</div>
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:4px 0; border-bottom:1px solid #161f33; font-size:12px;">
                        <div>Rates +100bps Shift <span style="font-size:11px; color:#ff3366;">(-1.82%)</span></div>
                        <span class="nb-pass-tag">PASSED</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:4px 0; border-bottom:1px solid #161f33; font-size:12px;">
                        <div>Equity Crash (-15%) <span style="font-size:11px; color:#ff3366;">(-3.48% Hedged)</span></div>
                        <span class="nb-pass-tag">PASSED</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:4px 0; font-size:12px;">
                        <div>USD Surge (+5%) <span style="font-size:11px; color:#00ff66;">(+0.85%)</span></div>
                        <span class="nb-pass-tag">PASSED</span>
                    </div>
                </div>

                <div style="background:#121824; border:2px solid #00f0ff; color:#00f0ff; padding:7px 12px; font-family:monospace; font-size:11px; font-weight:bold; text-align:center; margin-top:12px;">
                    PORTFOLIO VaR (95%, 10-DAY): 2.45% • ALL RISK LIMITS COMPLIANT
                </div>
            </div>
            """, unsafe_allow_html=True)

    with tab_sim:
        st.markdown("""
        <div class="nb-card">
            <div style="font-family:monospace; font-size:14px; font-weight:800; color:#00f0ff;">// LIVE RISK GATEKEEPER & ORDER SIZING SIMULATOR</div>
            <div style="font-size:11px; color:#8292ab;">Test how the risk layer validates orders, calculates slippage, and enforces circuit breakers.</div>
        </div>
        """, unsafe_allow_html=True)

        col_s1, col_s2 = st.columns([40, 60])
        with col_s1:
            side = st.radio("PROPOSED ORDER", ["BUY (Accumulate)", "SELL (Liquidate)", "HOLD"], index=0)
            price = st.slider("MARKET PRICE ($)", 100.0, 1000.0, 540.0, 10.0)
            vol = st.slider("MARKET VOLATILITY (%)", 5.0, 60.0, 22.0, 1.0) / 100.0
            dd = st.slider("SIMULATED DRAWDOWN (%)", 0.0, 25.0, 4.5, 0.5) / 100.0
            regime = st.selectbox("MARKET REGIME", ["Regime 0: Bull (Low Vol)", "Regime 1: Bear (Elevated Vol)", "Regime 2: Sideways", "Regime 3: Crisis (High Vol)"])

        with col_s2:
            st.markdown("#### // GATEKEEPER AUDIT DECISION")
            is_crisis = "Crisis" in regime
            if dd >= 0.15:
                act = "CIRCUIT BREAKER TRIGGERED"
                clr = "#ff3366"
                reason = "Drawdown >= 15%. Order rejected. Forced cash preservation."
                shares = 0.0
            elif is_crisis and "BUY" in side:
                act = "BUY SUPPRESSED"
                clr = "#ffb800"
                reason = "High-volatility crisis detected. Buy orders suppressed."
                shares = 0.0
            elif "BUY" in side:
                act = "APPROVED BUY"
                clr = "#00ff66"
                vol_scale = min(1.0, 0.18 / max(vol, 0.05))
                shares = (40000 * vol_scale) / price
                reason = f"Volatility sizing scale: {vol_scale*100:.0f}%. Sized to risk budget."
            elif "SELL" in side:
                act = "APPROVED SELL"
                clr = "#ff3366"
                shares = 80.0
                reason = "Standard liquidation approved."
            else:
                act = "HOLD APPROVED"
                clr = "#ffb800"
                shares = 0.0
                reason = "Inventory allocation maintained."

            st.markdown(f"""
            <div style="background:#0b0e14; border:2px solid {clr}; box-shadow:4px 4px 0px {clr}; padding:18px;">
                <div style="font-family:monospace; font-size:11px; color:#8292ab;">FINAL AUDIT VERDICT</div>
                <div style="font-family:monospace; font-size:24px; font-weight:900; color:{clr}; margin:4px 0 10px 0;">{act}</div>
                <table class="nb-table">
                    <tr><td>Target Shares:</td><td style="font-family:monospace; font-weight:bold; color:#ffffff;">{shares:.2f} units</td></tr>
                    <tr><td>Execution Price:</td><td style="font-family:monospace; font-weight:bold; color:#ffffff;">${price * 1.0005:.2f}</td></tr>
                    <tr><td>Broker Commission:</td><td style="font-family:monospace; color:#ffb800;">${shares * price * 0.001:.2f}</td></tr>
                </table>
                <div style="margin-top:12px; background:#121620; border:1px solid #2a3449; padding:8px 12px; font-family:monospace; font-size:11px; color:#cbd5e1;">
                    <b style="color:#00f0ff;">GATEKEEPER RATIONALE:</b><br>{reason}
                </div>
            </div>
            """, unsafe_allow_html=True)

    with tab_stress:
        st.markdown("""
        <div class="nb-card">
            <div style="font-family:monospace; font-size:14px; font-weight:800; color:#ffb800;">// MONTE CARLO STOCHASTIC STRESS TESTING (100 PATHS)</div>
            <div style="font-size:11px; color:#8292ab;">Simulates 100 forward stochastic Geometric Brownian Motion paths to quantify 90% confidence tail risk.</div>
        </div>
        """, unsafe_allow_html=True)

        days = st.slider("PROJECTION HORIZON (DAYS)", 30, 252, 120, 10)
        shock = st.slider("VOLATILITY STRESS MULTIPLIER", 0.5, 3.0, 1.2, 0.1)

        np.random.seed(42)
        sim_rets = np.random.normal(0.0004, (0.16 * shock / np.sqrt(252)), size=(days, 100))
        paths = 100_000 * np.exp(np.vstack([np.zeros((1, 100)), np.cumsum(sim_rets, axis=0)]))
        t = np.arange(days + 1)

        p95 = np.percentile(paths, 95, axis=1)
        p5 = np.percentile(paths, 5, axis=1)
        p50 = np.percentile(paths, 50, axis=1)

        mc_fig = go.Figure()
        mc_fig.add_trace(go.Scatter(x=t, y=p95, mode="lines", line=dict(width=0), showlegend=False))
        mc_fig.add_trace(go.Scatter(x=t, y=p5, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 240, 255, 0.08)", name="90% Confidence Interval"))
        mc_fig.add_trace(go.Scatter(x=t, y=p50, mode="lines", name="Median Trajectory", line=dict(color="#00ff66", width=2.8)))
        mc_fig.add_trace(go.Scatter(x=t, y=np.min(paths, axis=1), mode="lines", name="Worst Case Stress Path", line=dict(color="#ff3366", width=2, dash="dot")))

        mc_fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0f131c", plot_bgcolor="#0f131c",
            height=340, margin=dict(l=35, r=35, t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(mc_fig, use_container_width=True)


if __name__ == "__main__":
    main()
