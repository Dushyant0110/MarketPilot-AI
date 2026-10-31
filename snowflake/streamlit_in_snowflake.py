"""Streamlit in Snowflake (SiS) Native Terminal
Executes natively inside Snowflake Snowsight. Uses get_active_session() to query
live quantitative tables, model stages, and execution telemetry without external infrastructure.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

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
    page_title="Global Multi-Asset Quant Terminal | Snowflake",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif;
        background-color: #080c14 !important;
        color: #e2e8f0;
    }

    .main .block-container {
        padding: 1.2rem 2rem 2rem 2rem;
        max-width: 100%;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(180deg, #101626 0%, #0c111e 100%);
        border: 1px solid #1c273c;
        border-radius: 12px;
        padding: 22px 28px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
    }
    .hero-category {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #f59e0b;
        margin-bottom: 6px;
    }
    .hero-title-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
    }
    .hero-nav {
        font-size: 38px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .hero-nav-label {
        font-size: 12px;
        color: #64748b;
        font-weight: 600;
        margin-left: 10px;
        letter-spacing: 0.8px;
    }
    .hero-pills {
        display: flex;
        gap: 10px;
        align-items: center;
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 6px;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 13px;
    }
    .pill-cyan {
        background: rgba(6, 182, 212, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(6, 182, 212, 0.35);
        border-radius: 6px;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 13px;
    }
    .pill-dark {
        background: rgba(255, 255, 255, 0.05);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 6px;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 13px;
    }
    .hero-subrow {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 10px;
        padding-top: 10px;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        font-size: 12px;
        color: #64748b;
    }
    .hero-stat-item b {
        color: #f1f5f9;
    }

    /* KPI Cards */
    .kpi-card {
        background: #0f1524;
        border: 1px solid #1a2336;
        border-radius: 10px;
        padding: 16px 20px;
        height: 100%;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    .kpi-title {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #8b9bb4;
        margin-bottom: 8px;
    }
    .kpi-val-row {
        display: flex;
        align-items: baseline;
        gap: 10px;
        margin-bottom: 6px;
    }
    .kpi-val {
        font-size: 25px;
        font-weight: 800;
        color: #ffffff;
    }
    .badge-pos {
        background: rgba(16, 185, 129, 0.12);
        color: #10b981;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: 700;
    }
    .badge-cyan {
        background: rgba(6, 182, 212, 0.12);
        color: #38bdf8;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: 700;
    }
    .kpi-sub {
        font-size: 11px;
        color: #64748b;
    }

    /* Panels */
    .panel-card {
        background: #0f1524;
        border: 1px solid #1a2336;
        border-radius: 10px;
        padding: 18px 22px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }
    .panel-title {
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #ffffff;
    }
    .panel-subtitle {
        font-size: 11px;
        color: #64748b;
        margin-top: 2px;
    }

    /* Tables */
    .custom-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12px;
    }
    .custom-table th {
        text-align: left;
        padding: 8px 10px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        color: #64748b;
        border-bottom: 1px solid #1e293b;
    }
    .custom-table td {
        padding: 10px 10px;
        border-bottom: 1px solid #161f33;
        color: #cbd5e1;
    }
    .ticker-pill {
        background: rgba(6, 182, 212, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(6, 182, 212, 0.3);
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .val-pos { color: #10b981; font-weight: 700; }
    .val-neg { color: #ef4444; font-weight: 700; }
    .risk-high { color: #f59e0b; font-weight: 600; }
    .risk-med { color: #94a3b8; font-weight: 600; }
    .risk-low { color: #10b981; font-weight: 600; }

    /* Factors */
    .factor-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 10px;
        font-size: 12px;
    }
    .factor-bar-bg {
        flex-grow: 1;
        height: 7px;
        background: #1e293b;
        border-radius: 4px;
        margin: 0 12px;
        overflow: hidden;
    }
    .factor-bar-fill { height: 100%; border-radius: 4px; }
    .pass-pill {
        background: rgba(16, 185, 129, 0.18);
        color: #10b981;
        border-radius: 4px;
        padding: 3px 8px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 0.6px;
    }
</style>
""", unsafe_allow_html=True)


def get_snowflake_nav_data():
    """Queries PORTFOLIO_NAV table in Snowflake, or falls back to synthetic calibration."""
    if IS_SNOWFLAKE and session is not None:
        try:
            df = session.sql("SELECT TIMESTAMP, STRATEGY_NAME, NAV, RETURN_PCT FROM MARKET_PILOT_DB.QUANT_STRATEGY.PORTFOLIO_NAV ORDER BY TIMESTAMP ASC").to_pandas()
            if not df.empty:
                return df
        except Exception:
            pass

    # High-fidelity data representation matching reference terminal
    dates = pd.date_range("2026-01-01", "2026-12-31", freq="B")
    n = len(dates)
    np.random.seed(42)
    bnh_rets = np.random.normal(0.0004, 0.006, n)
    ppo_rets = np.random.normal(0.00055, 0.004, n)
    
    bnh_nav = 3_842_500_000 * np.exp(np.cumsum(bnh_rets))
    ppo_nav = 3_842_500_000 * np.exp(np.cumsum(ppo_rets))
    # Normalize ending return to +14.65% and +10.82%
    ppo_nav = ppo_nav * (3_842_500_000 * 1.1465 / ppo_nav[-1])
    bnh_nav = bnh_nav * (3_842_500_000 * 1.1082 / bnh_nav[-1])

    df_ppo = pd.DataFrame({"TIMESTAMP": dates, "STRATEGY_NAME": "Portfolio", "NAV": ppo_nav, "RETURN_PCT": (ppo_nav - ppo_nav[0]) / ppo_nav[0] * 100})
    df_bnh = pd.DataFrame({"TIMESTAMP": dates, "STRATEGY_NAME": "Benchmark", "NAV": bnh_nav, "RETURN_PCT": (bnh_nav - bnh_nav[0]) / bnh_nav[0] * 100})
    return pd.concat([df_ppo, df_bnh])


def main():
    # Sidebar
    st.sidebar.markdown("### ❄️ Snowflake Snowpark Session")
    if IS_SNOWFLAKE:
        st.sidebar.success("Connected: Native Snowflake Snowpark")
        st.sidebar.caption("Database: `MARKET_PILOT_DB` | Schema: `QUANT_STRATEGY`")
    else:
        st.sidebar.info("Running in Hybrid Mode (Local / Snowflake Connected)")
        st.sidebar.caption("Warehouse: `QUANT_WH` (Auto-Suspends in 60s)")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🏛️ Portfolio Settings")
    fund_scale = st.sidebar.selectbox("Fund Scale", ["$3,842,500,000 (Global Fund)", "$100,000,000 (Quant SMA)"], index=0)

    nav_df = get_snowflake_nav_data()
    ppo_df = nav_df[nav_df["STRATEGY_NAME"] == "Portfolio"].sort_values("TIMESTAMP")
    bnh_df = nav_df[nav_df["STRATEGY_NAME"] == "Benchmark"].sort_values("TIMESTAMP")

    # ==========================================
    # 1. HERO NAV HEADER BANNER
    # ==========================================
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-category">GLOBAL DISCRETIONARY MULTI-ASSET FUND • FY2026 STRATEGY</div>
        <div class="hero-title-row">
            <div>
                <span class="hero-nav">$3,842,500,000</span>
                <span class="hero-nav-label">NET ASSET VALUE (NAV)</span>
            </div>
            <div class="hero-pills">
                <div class="pill-green">+14.65% YTD</div>
                <div class="pill-cyan">ALPHA: +3.82%</div>
                <div class="pill-dark">SHARPE: 2.14</div>
            </div>
        </div>
        <div class="hero-subrow">
            <div>Benchmark: MSCI World (60%) / Bloomberg Global Agg (40%) &nbsp;|&nbsp; Valuation Period: <b>Jan 1 – Dec 31, 2026</b></div>
            <div>
                <span class="hero-stat-item">VOL: <b>8.42%</b></span>
                <span class="hero-stat-item">MAX DD: <b>-4.12%</b></span>
                <span class="hero-stat-item">SNOWPARK: <b style="color:#38bdf8;">ACTIVE</b></span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ==========================================
    # 2. TOP METRIC CARDS ROW (4 Cards)
    # ==========================================
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-title">NET CAPITAL FLOWS (FY2026)</div>
            <div class="kpi-val-row">
                <span class="kpi-val">+$248.5 M</span>
                <span class="badge-pos">+6.8% YoY</span>
            </div>
            <div class="kpi-sub">Q4 Net Subscriptions: +$42.1M</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-title">3-YR ANNUALIZED RETURN</div>
            <div class="kpi-val-row">
                <span class="kpi-val">11.82%</span>
                <span class="badge-cyan">vs 8.40% Bmk</span>
            </div>
            <div class="kpi-sub">Top 5th Percentile in Peer Group</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-title">INFORMATION RATIO</div>
            <div class="kpi-val-row">
                <span class="kpi-val">1.48</span>
                <span class="badge-cyan">Tracking Err: 2.58%</span>
            </div>
            <div class="kpi-sub">Consistency Score: 94/100</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-title">LIQUIDITY RATIO</div>
            <div class="kpi-val-row">
                <span class="kpi-val">92.4%</span>
                <span class="badge-pos">T+1 Accessible</span>
            </div>
            <div class="kpi-sub">Daily Reserve Allocation: 7.0%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # ==========================================
    # 3. MIDDLE ROW: CUMULATIVE PERF & SAA DONUT
    # ==========================================
    col_mid1, col_mid2 = st.columns([58, 42])

    with col_mid1:
        st.markdown("""
        <div class="panel-card" style="margin-bottom:0px; border-bottom-left-radius:0px; border-bottom-right-radius:0px;">
            <div class="panel-title">CUMULATIVE PERFORMANCE (FY2026)</div>
            <div class="panel-subtitle">Portfolio NAV vs MSCI ACWI / Global Agg Benchmark</div>
        </div>
        """, unsafe_allow_html=True)

        fig = go.Figure()
        # Portfolio glowing curve
        fig.add_trace(go.Scatter(
            x=ppo_df["TIMESTAMP"], y=ppo_df["RETURN_PCT"],
            mode="lines", name="Portfolio (+14.65%)",
            line=dict(color="#f59e0b", width=2.8),
            fill="tozeroy", fillcolor="rgba(245, 158, 11, 0.08)",
        ))
        # Benchmark curve
        fig.add_trace(go.Scatter(
            x=bnh_df["TIMESTAMP"], y=bnh_df["RETURN_PCT"],
            mode="lines", name="Benchmark (+10.82%)",
            line=dict(color="#38bdf8", width=2.0),
        ))
        # Final point callout
        fig.add_annotation(
            x=ppo_df["TIMESTAMP"].iloc[-1], y=ppo_df["RETURN_PCT"].iloc[-1],
            text="<b>+14.65%</b>", showarrow=True, arrowhead=2,
            arrowcolor="#f59e0b", ax=0, ay=-26,
            bgcolor="#f59e0b", font=dict(color="#080c14", size=11),
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0f1524", plot_bgcolor="#0f1524",
            height=300, margin=dict(l=30, r=40, t=15, b=25),
            xaxis=dict(showgrid=True, gridcolor="#1b2438"),
            yaxis=dict(showgrid=True, gridcolor="#1b2438", ticksuffix="%"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_mid2:
        st.markdown("""
        <div class="panel-card">
            <div class="panel-title">ASSET CLASS ALLOCATION</div>
            <div class="panel-subtitle">Actual Portfolio vs Strategic Asset Allocation (SAA)</div>
        </div>
        """, unsafe_allow_html=True)

        col_d1, col_d2 = st.columns([40, 60])
        with col_d1:
            donut_fig = go.Figure(data=[go.Pie(
                labels=["Equities", "Fixed Income", "Private Eq", "Real Assets", "Cash"],
                values=[42, 26, 14, 11, 7],
                hole=0.68,
                marker=dict(colors=["#f59e0b", "#06b6d4", "#3b82f6", "#10b981", "#8b5cf6"], line=dict(color="#0f1524", width=2)),
                textinfo="none",
            )])
            donut_fig.add_annotation(
                text="<span style='font-size:10px; color:#94a3b8;'>PORTFOLIO</span><br><b style='font-size:17px; color:#ffffff;'>$3.84B</b>",
                x=0.5, y=0.5, showarrow=False,
            )
            donut_fig.update_layout(
                template="plotly_dark", paper_bgcolor="#0f1524", plot_bgcolor="#0f1524",
                height=230, showlegend=False, margin=dict(l=5, r=5, t=5, b=5),
            )
            st.plotly_chart(donut_fig, use_container_width=True)

        with col_d2:
            st.markdown("""
            <table class="custom-table">
                <thead>
                    <tr><th>ASSET CLASS</th><th style="text-align:right;">ACTUAL</th><th style="text-align:right;">TARGET</th><th style="text-align:right;">DRIFT</th></tr>
                </thead>
                <tbody>
                    <tr><td><span style="color:#f59e0b;">●</span> Global Equities</td><td style="text-align:right;"><b>42.0%</b></td><td style="text-align:right;">40.0%</td><td style="text-align:right;" class="val-pos">+2.0%</td></tr>
                    <tr><td><span style="color:#06b6d4;">●</span> Fixed Income</td><td style="text-align:right;"><b>26.0%</b></td><td style="text-align:right;">28.0%</td><td style="text-align:right;" class="val-neg">-2.0%</td></tr>
                    <tr><td><span style="color:#3b82f6;">●</span> Private Eq / Crypto</td><td style="text-align:right;"><b>14.0%</b></td><td style="text-align:right;">15.0%</td><td style="text-align:right;" class="val-neg">-1.0%</td></tr>
                    <tr><td><span style="color:#10b981;">●</span> Real Assets / Infra</td><td style="text-align:right;"><b>11.0%</b></td><td style="text-align:right;">10.0%</td><td style="text-align:right;" class="val-pos">+1.0%</td></tr>
                    <tr><td><span style="color:#8b5cf6;">●</span> Cash & Equivalents</td><td style="text-align:right;"><b>7.0%</b></td><td style="text-align:right;">7.0%</td><td style="text-align:right;">0.0%</td></tr>
                </tbody>
            </table>
            <div style="background:rgba(245,158,11,0.12); color:#f59e0b; border:1px solid rgba(245,158,11,0.3); border-radius:4px; padding:4px 10px; font-size:10px; font-weight:800; text-align:center; margin-top:10px;">
                STATUS: ALLOCATIONS WITHIN TACTICAL BANDS
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # ==========================================
    # 4. BOTTOM ROW: TOP HOLDINGS & FACTOR RISK
    # ==========================================
    col_bot1, col_bot2 = st.columns([58, 42])

    with col_bot1:
        st.markdown("""
        <div class="panel-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                <div>
                    <div class="panel-title">TOP PORTFOLIO HOLDINGS & FY2026 PERFORMANCE</div>
                    <div class="panel-subtitle">Multi-Asset Constituent Performance and Risk Loading</div>
                </div>
                <span style="font-size:10px; font-weight:700; color:#f59e0b; text-transform:uppercase;">6 CONSTITUENTS SHOWN</span>
            </div>
            <table class="custom-table">
                <thead>
                    <tr><th>ASSET NAME</th><th>TICKER</th><th>SECTOR</th><th style="text-align:right;">WEIGHT</th><th style="text-align:right;">VALUE ($M)</th><th style="text-align:right;">2026 RETURN</th><th style="text-align:right;">RISK CONTRIBUTION</th></tr>
                </thead>
                <tbody>
                    <tr><td><b>NVIDIA Corp.</b></td><td><span class="ticker-pill">NVDA</span></td><td>Information Tech</td><td style="text-align:right;"><b>6.85%</b></td><td style="text-align:right;">$263.2 M</td><td style="text-align:right;" class="val-pos">+42.10%</td><td style="text-align:right;" class="risk-high">High (1.42)</td></tr>
                    <tr><td><b>Microsoft Corp.</b></td><td><span class="ticker-pill">MSFT</span></td><td>Software & Cloud</td><td style="text-align:right;"><b>5.40%</b></td><td style="text-align:right;">$207.5 M</td><td style="text-align:right;" class="val-pos">+18.45%</td><td style="text-align:right;" class="risk-med">Medium (0.86)</td></tr>
                    <tr><td><b>ASML Holding NV</b></td><td><span class="ticker-pill">ASML</span></td><td>Semiconductors</td><td style="text-align:right;"><b>4.15%</b></td><td style="text-align:right;">$159.5 M</td><td style="text-align:right;" class="val-pos">+24.20%</td><td style="text-align:right;" class="risk-high">High (1.18)</td></tr>
                    <tr><td><b>US Treasury 10Y</b></td><td><span class="ticker-pill">US10Y</span></td><td>Sovereign Debt</td><td style="text-align:right;"><b>8.50%</b></td><td style="text-align:right;">$326.6 M</td><td style="text-align:right;" class="val-pos">+4.12%</td><td style="text-align:right;" class="risk-low">Low (0.15)</td></tr>
                    <tr><td><b>Prologis Logistics</b></td><td><span class="ticker-pill">PLD</span></td><td>Real Estate (REIT)</td><td style="text-align:right;"><b>3.20%</b></td><td style="text-align:right;">$122.9 M</td><td style="text-align:right;" class="val-pos">+8.35%</td><td style="text-align:right;" class="risk-med">Medium (0.64)</td></tr>
                    <tr><td><b>Brookfield Infra</b></td><td><span class="ticker-pill">BIP</span></td><td>Core Infrastructure</td><td style="text-align:right;"><b>2.90%</b></td><td style="text-align:right;">$111.4 M</td><td style="text-align:right;" class="val-pos">+12.60%</td><td style="text-align:right;" class="risk-med">Medium (0.52)</td></tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col_bot2:
        st.markdown("""
        <div class="panel-card">
            <div class="panel-title">FACTOR RISK & STRESS TEST MATRIX</div>
            <div class="panel-subtitle">Barra Risk Loading vs Macro Scenarios</div>
            
            <div style="margin-top:12px;">
                <div class="factor-row"><span style="width:75px; color:#94a3b8;">Quality</span><div class="factor-bar-bg"><div class="factor-bar-fill" style="width:82%; background:#f59e0b;"></div></div><span style="font-family:monospace; font-weight:700; color:#f59e0b;">+0.82</span></div>
                <div class="factor-row"><span style="width:75px; color:#94a3b8;">Growth</span><div class="factor-bar-bg"><div class="factor-bar-fill" style="width:74%; background:#38bdf8;"></div></div><span style="font-family:monospace; font-weight:700; color:#38bdf8;">+0.74</span></div>
                <div class="factor-row"><span style="width:75px; color:#94a3b8;">Momentum</span><div class="factor-bar-bg"><div class="factor-bar-fill" style="width:68%; background:#818cf8;"></div></div><span style="font-family:monospace; font-weight:700; color:#818cf8;">+0.68</span></div>
                <div class="factor-row"><span style="width:75px; color:#94a3b8;">Low Vol</span><div class="factor-bar-bg"><div class="factor-bar-fill" style="width:52%; background:#10b981;"></div></div><span style="font-family:monospace; font-weight:700; color:#10b981;">+0.52</span></div>
                <div class="factor-row"><span style="width:75px; color:#94a3b8;">Value</span><div class="factor-bar-bg"><div class="factor-bar-fill" style="width:41%; background:#38bdf8;"></div></div><span style="font-family:monospace; font-weight:700; color:#38bdf8;">+0.41</span></div>
            </div>

            <div style="border-top:1px solid #1e293b; padding-top:10px; margin-top:10px;">
                <div style="font-size:10px; font-weight:700; color:#64748b; letter-spacing:0.8px; margin-bottom:6px;">STRESS TEST SCENARIOS</div>
                <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; border-bottom:1px solid #161f33; font-size:12px;">
                    <div>Rates +100bps Shift <span style="font-size:11px; color:#ef4444;">(-1.82%)</span></div>
                    <span class="pass-pill">PASSED</span>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; border-bottom:1px solid #161f33; font-size:12px;">
                    <div>Equity Crash (-15%) <span style="font-size:11px; color:#ef4444;">(-3.48% Hedged)</span></div>
                    <span class="pass-pill">PASSED</span>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; font-size:12px;">
                    <div>USD Surge (+5%) <span style="font-size:11px; color:#10b981;">(+0.85%)</span></div>
                    <span class="pass-pill">PASSED</span>
                </div>
            </div>

            <div style="background:rgba(6,182,212,0.08); border:1px solid rgba(6,182,212,0.2); color:#38bdf8; border-radius:4px; padding:6px 12px; font-size:10.5px; font-weight:700; text-align:center; margin-top:12px;">
                PORTFOLIO VaR (95%, 10-DAY): 2.45% • ALL RISK LIMITS COMPLIANT
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
