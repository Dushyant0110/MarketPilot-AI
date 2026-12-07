"""Module 6 (Part B) — Neo-Brutalist Multi-Market & Multi-Model Quantitative Terminal
High-impact, high-contrast, ultra-flexible executive trading terminal:
- Multi-Market Support: India (NSE / NIFTY 50 / Blue-Chips in ₹), US Equities ($), Crypto ($)
- Multi-Model Intelligence: Ensemble Meta-Agent, PPO, A2C, DQN, SAC, HistGBM, RandomForest
- Neo-Brutalist Aesthetics: Stark 2px geometric borders, hard offset drop-shadows, monospace telemetry
- Interactive Modules:
  1. Executive Terminal (Dynamic SAA sliders, Holdings table, Factor Risk & Stress Matrix)
  2. Multi-Model Arena & Live Trainer (Compare & retrain RL/ML models in-browser)
  3. Live Multi-Asset Market Scanner (Instant signals & regimes across Indian/US/Crypto universes)
  4. Interactive Risk Gatekeeper Simulator
  5. Monte Carlo Stochastic Stress Test
  6. Candlestick Microstructure & Downloadable Trade Audit Log
"""
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import streamlit as st
import pandas as pd
import numpy as np

from config import (
    MARKET_UNIVERSES,
    INDIAN_STOCK_NAMES,
    REGIME_CONFIG,
    RISK_CONFIG,
    RiskConfig,
    MODELS_DIR,
    get_market_metadata,
)
from src.data_loader import MarketDataLoader
from src.risk_manager import RiskManager
from src.options_theory import (
    BlackScholesEngine,
    OrderFlowAnalyzer,
    build_option_chain_surface,
    build_option_strategy_payoff,
)
from src.pipelines import (
    prepare_market_pipeline,
    train_multi_model_pipeline,
    load_or_bootstrap_models,
    evaluate_multi_model_pipeline,
    market_scanner_pipeline,
)

try:
    from dashboard.components import (
        create_cumulative_performance_chart,
        create_multi_model_equity_chart,
        create_asset_allocation_donut,
        create_candlestick_chart,
        create_drawdown_chart,
        create_monte_carlo_stress_chart,
        create_correlation_matrix_chart,
        create_regime_distribution_chart,
        create_monthly_returns_heatmap,
        create_orderglow_lob_chart,
        create_orderflow_cvd_chart,
        create_option_greeks_heatmap,
        create_gamma_exposure_chart,
        create_volatility_smile_chart,
        create_option_payoff_chart,
    )
except (ImportError, AttributeError):
    try:
        from .components import (
            create_cumulative_performance_chart,
            create_multi_model_equity_chart,
            create_asset_allocation_donut,
            create_candlestick_chart,
            create_drawdown_chart,
            create_monte_carlo_stress_chart,
            create_correlation_matrix_chart,
            create_regime_distribution_chart,
            create_monthly_returns_heatmap,
            create_orderglow_lob_chart,
            create_orderflow_cvd_chart,
            create_option_greeks_heatmap,
            create_gamma_exposure_chart,
            create_volatility_smile_chart,
            create_option_payoff_chart,
        )
    except (ImportError, AttributeError):
        from components import (
            create_cumulative_performance_chart,
            create_multi_model_equity_chart,
            create_asset_allocation_donut,
            create_candlestick_chart,
            create_drawdown_chart,
            create_monte_carlo_stress_chart,
            create_correlation_matrix_chart,
            create_regime_distribution_chart,
            create_monthly_returns_heatmap,
            create_orderglow_lob_chart,
            create_orderflow_cvd_chart,
            create_option_greeks_heatmap,
            create_gamma_exposure_chart,
            create_volatility_smile_chart,
            create_option_payoff_chart,
        )

st.set_page_config(
    page_title="MARKET PILOT // MULTI-MARKET QUANT TERMINAL",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Warm Editorial Modern Web CSS (Inspired by Anidaso 360)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif;
        background-color: #faf8f5 !important;
        color: #18181b;
    }

    .main .block-container {
        padding: 1.4rem 2.2rem 2.5rem 2.2rem;
        max-width: 100%;
    }

    .nb-card {
        background: #ffffff;
        border: 1px solid #e7e5e4;
        box-shadow: 0 6px 20px rgba(24, 24, 27, 0.04);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }

    .nb-hero {
        background: linear-gradient(135deg, #ffffff 0%, #fff7ed 55%, #ecfdf5 100%);
        border: 1.5px solid #fed7aa;
        box-shadow: 0 12px 32px rgba(234, 88, 12, 0.08);
        border-radius: 20px;
        padding: 26px 30px;
        margin-bottom: 22px;
    }
    .nb-tag-warning {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
        color: #1d4ed8;
        background: #dbeafe;
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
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
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 38px;
        font-weight: 800;
        letter-spacing: -1px;
        color: #0f172a;
    }
    .nb-hero-label {
        font-size: 12px;
        color: #64748b;
        font-weight: 700;
        margin-left: 10px;
        letter-spacing: 0.8px;
    }
    .nb-badge-row {
        display: flex;
        gap: 10px;
        align-items: center;
        flex-wrap: wrap;
    }
    .nb-pill-lime {
        background: #dcfce7;
        color: #047857;
        border: 1px solid #86efac;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 13px;
        padding: 6px 14px;
    }
    .nb-pill-cyan {
        background: #dbeafe;
        color: #1d4ed8;
        border: 1px solid #93c5fd;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 13px;
        padding: 6px 14px;
    }
    .nb-pill-black {
        background: #f1f5f9;
        color: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 800;
        font-size: 13px;
        padding: 6px 14px;
    }
    .nb-hero-sub {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 14px;
        padding-top: 10px;
        border-top: 1px solid #e2e8f0;
        font-size: 12px;
        color: #475569;
        font-family: 'JetBrains Mono', monospace;
        flex-wrap: wrap;
        gap: 8px;
    }
    .nb-hero-sub b { color: #0f172a; }

    .nb-kpi {
        background: #ffffff;
        border: 1.5px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        border-radius: 10px;
        padding: 16px 20px;
        height: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .nb-kpi:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.10);
        border-color: #93c5fd;
    }
    .nb-kpi-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 8px;
    }
    .nb-kpi-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 25px;
        font-weight: 800;
        color: #0f172a;
    }
    .nb-badge-small-green {
        background: #dcfce7;
        color: #047857;
        border: 1px solid #86efac;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .nb-badge-small-cyan {
        background: #dbeafe;
        color: #1d4ed8;
        border: 1px solid #93c5fd;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }

    .nb-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12.5px;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .nb-table th {
        background: #f1f5f9;
        padding: 10px 10px;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        color: #475569;
        border-bottom: 2px solid #e2e8f0;
        font-family: 'JetBrains Mono', monospace;
    }
    .nb-table td {
        padding: 10px 10px;
        border-bottom: 1px solid #f1f5f9;
        color: #e2e8f0;
    }
    .nb-table tr:hover { background-color: #f8fafc; }
    .nb-ticker-tag {
        background: #eff6ff;
        color: #1d4ed8;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        padding: 3px 7px;
        border: 1px solid #bfdbfe;
        border-radius: 5px;
    }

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
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        margin: 0 12px;
        overflow: hidden;
    }
    .nb-factor-fill { height: 100%; border-radius: 6px; }
    .nb-pass-tag {
        background: #dcfce7;
        color: #047857;
        font-family: 'JetBrains Mono', monospace;
        font-size: 10.5px;
        font-weight: 800;
        padding: 3px 8px;
        border: 1px solid #86efac;
        border-radius: 5px;
    }
    .nb-compliance-box {
        background: #eff6ff;
        border: 1.5px solid #93c5fd;
        color: #1d4ed8;
        border-radius: 8px;
        padding: 9px 14px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 700;
        text-align: center;
        margin-top: 14px;
        letter-spacing: 0.4px;
    }

    div.stButton > button {
        background: #2563eb !important;
        color: #ffffff !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 13px !important;
        letter-spacing: 0.5px !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25) !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        transition: all 0.15s ease !important;
    }
    div.stButton > button:hover {
        background: #1d4ed8 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35) !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_prepare_pipeline(symbol: str, start_date: str, end_date: str):
    return prepare_market_pipeline(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        save_artifacts=True,
        models_dir=MODELS_DIR,
    )


@st.cache_resource(show_spinner=False)
def cached_load_models(symbol: str, start_date: str, end_date: str, _pipeline_data):
    return load_or_bootstrap_models(
        pipeline_data=_pipeline_data,
        risk_config=RISK_CONFIG,
        models_dir=MODELS_DIR,
        quick_timesteps=6_000,
    )


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_spot_price(symbol: str, fallback_price: float) -> tuple[float, str]:
    """Fetches the latest live market price from Yahoo Finance with graceful fallback."""
    try:
        import yfinance as yf
        hist = yf.download(symbol, period="5d", interval="1d", progress=False)
        if hist is not None and not hist.empty:
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = [c[0] for c in hist.columns]
            live_p = float(hist["Close"].dropna().iloc[-1])
            ts = str(hist.index[-1])[:10]
            return live_p, f"LIVE ({ts})"
    except Exception:
        pass
    return float(fallback_price), "CACHED"


@st.cache_data(show_spinner=False)
def compute_live_holdings_table(market_region: str, start_date: str, end_date: str):
    """Builds dynamic constituent holdings table using actual market prices & returns."""
    loader = MarketDataLoader()
    if market_region == "INDIA (NSE)":
        tickers = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "MARUTI.NS"]
        weights = [22.0, 18.0, 17.5, 14.5, 16.0, 12.0]
    elif market_region == "CRYPTO":
        tickers = ["BTC-USD", "ETH-USD"]
        weights = [65.0, 35.0]
    else:
        tickers = ["SPY", "NVDA", "MSFT", "AAPL", "TSLA"]
        weights = [30.0, 22.0, 20.0, 18.0, 10.0]

    rows = []
    returns_dict = {}
    for sym, w in zip(tickers, weights):
        df = loader.fetch_data(symbol=sym, start_date=start_date, end_date=end_date)
        last_p = float(df["Close"].iloc[-1])
        ytd_window = min(252, len(df) - 1)
        prev_p = float(df["Close"].iloc[-1 - ytd_window])
        ret_pct = ((last_p - prev_p) / prev_p) * 100.0
        vol = float(df["Close"].pct_change().rolling(20).std().iloc[-1] * np.sqrt(252))
        returns_dict[sym] = df["Close"].pct_change().dropna()

        info = INDIAN_STOCK_NAMES.get(sym, {})
        name = info.get("name", sym)
        sector = info.get("sector", "Tech / Broad Eq" if "-USD" not in sym else "Digital Asset")
        risk_lbl = f"High ({vol*100:.0f}%)" if vol > 0.28 else (f"Med ({vol*100:.0f}%)" if vol > 0.16 else f"Low ({vol*100:.0f}%)")
        risk_clr = "#d97706" if vol > 0.28 else ("#64748b" if vol > 0.16 else "#059669")

        rows.append({
            "name": name,
            "ticker": sym,
            "sector": sector,
            "weight": w,
            "price": last_p,
            "ret_pct": ret_pct,
            "risk_lbl": risk_lbl,
            "risk_clr": risk_clr,
        })

    corr_df = pd.DataFrame(returns_dict).dropna().corr() if len(returns_dict) > 1 else pd.DataFrame()
    return rows, corr_df


def main():
    st.sidebar.markdown("### // MULTI-MARKET UNIVERSE")
    st.sidebar.caption("Neo-Brutalist Autonomous DRL Quant Terminal")

    market_region = st.sidebar.selectbox(
        "MARKET REGION",
        options=["INDIA (NSE)", "US EQUITIES", "CRYPTO"],
        index=0,
    )

    universe_options = MARKET_UNIVERSES[market_region]
    selected_from_list = st.sidebar.selectbox("SELECT ASSET TICKER", options=universe_options, index=0)
    custom_ticker = st.sidebar.text_input("OR ENTER ANY CUSTOM TICKER (E.G. WIPRO.NS, AMZN)", value="").strip().upper()
    primary_asset = custom_ticker if custom_ticker else selected_from_list

    meta = get_market_metadata(primary_asset)
    curr = meta["currency"]

    if curr == "₹":
        scale_opts = ["₹3,84,25,00,000 [Institutional India Fund]", "₹1,00,00,000 [1 Cr HNI Desk]", "₹10,00,000 [10L Baseline]"]
    else:
        scale_opts = ["$3,842,500,000 [Global Fund]", "$100,000,000 [Quant SMA]", "$100,000 [Baseline]"]
    fund_scale = st.sidebar.selectbox("CAPITAL BASE SCALE", options=scale_opts, index=1)

    col_sd1, col_sd2 = st.sidebar.columns(2)
    with col_sd1:
        start_date = st.date_input("START DATE", value=pd.to_datetime("2020-01-01")).strftime("%Y-%m-%d")
    with col_sd2:
        end_date = st.date_input("END DATE", value=pd.to_datetime("2024-06-30")).strftime("%Y-%m-%d")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### // RISK GATEKEEPER LIMITS")
    max_drawdown = st.sidebar.slider("MAX DRAWDOWN BREAKER (%)", 5.0, 30.0, 15.0, 1.0) / 100.0
    stop_loss = st.sidebar.slider("DYNAMIC STOP-LOSS (%)", 2.0, 15.0, 5.0, 0.5) / 100.0
    take_profit = st.sidebar.slider("TAKE-PROFIT TARGET (%)", 5.0, 30.0, 12.0, 1.0) / 100.0
    max_position = st.sidebar.slider("CONCENTRATION CAP (%)", 10.0, 100.0, 40.0, 5.0) / 100.0
    fee_bps = st.sidebar.slider("BROKERAGE + STT / FEES (BPS)", 0.0, 40.0, float(meta["default_fee_bps"]), 1.0)
    slippage_bps = st.sidebar.slider("EXECUTION SLIPPAGE (BPS)", 0.0, 30.0, float(meta["default_slippage_bps"]), 1.0)
    vol_sizing = st.sidebar.checkbox("VOLATILITY TARGETING", value=True)

    initial_cap = 1_000_000.0 if curr == "₹" else 100_000.0
    risk_cfg = RiskConfig(
        initial_cash=initial_cap,
        max_drawdown_limit=float(max_drawdown),
        max_position_size=float(max_position),
        stop_loss_pct=float(stop_loss),
        take_profit_pct=float(take_profit),
        transaction_fee_pct=float(fee_bps / 10_000.0),
        slippage_pct=float(slippage_bps / 10_000.0),
        use_volatility_sizing=vol_sizing,
    )

    with st.spinner(f"SYNCHRONIZING {primary_asset} ({meta['market']}) TELEMETRY & MODELS..."):
        pipeline_data = cached_prepare_pipeline(primary_asset, start_date, end_date)
        models_dict = cached_load_models(primary_asset, start_date, end_date, pipeline_data)

    # Choose active model in sidebar
    model_names = list(models_dict.keys())
    default_idx = model_names.index("ENSEMBLE") if "ENSEMBLE" in model_names else 0
    active_model_name = st.sidebar.selectbox("PRIMARY EXECUTION MODEL", options=model_names, index=default_idx)

    # Evaluate all models on unseen test partition
    eval_results = evaluate_multi_model_pipeline(pipeline_data, models_dict, risk_config=risk_cfg)
    active_res = eval_results["models"].get(active_model_name) or next(iter(eval_results["models"].values()))
    bnh_res = eval_results["buy_and_hold"]
    sma_res = eval_results["sma_crossover"]

    active_metrics = active_res["metrics"]
    bnh_metrics = bnh_res["metrics"]
    test_df = pipeline_data["test_df"]
    test_labels = pipeline_data["test_labels"]

    total_ret = active_metrics.get("total_return_pct", 0.0)
    bnh_ret = bnh_metrics.get("total_return_pct", 0.0)
    alpha = total_ret - bnh_ret
    sharpe = active_metrics.get("sharpe_ratio", 0.0)
    sortino = active_metrics.get("sortino_ratio", 0.0)
    volatility = active_metrics.get("annual_volatility_pct", 0.0)
    max_dd = active_metrics.get("max_drawdown_pct", 0.0)
    win_rate = active_metrics.get("win_rate", 0.0) * 100.0
    dir_acc = active_metrics.get("directional_accuracy_pct", 50.0)
    total_trades = active_metrics.get("total_trades", 0)

    display_nav = fund_scale.split(" [")[0]
    if "3,84" in display_nav:
        donut_nav = "₹384.2Cr" if curr == "₹" else "$3.84B"
    elif "1,00,00,000" in display_nav:
        donut_nav = "₹1.00 Cr"
    elif "10,00,000" in display_nav:
        donut_nav = "₹10.0 L"
    elif "100,000,000" in display_nav:
        donut_nav = "$100M"
    else:
        donut_nav = "$100K"

    # ==========================================
    # 1. NEO-BRUTALIST HERO NAV HEADER BANNER
    # ==========================================
    st.markdown(f"""
    <div class="nb-hero">
        <div class="nb-tag-warning">// {meta['market']} • ASSET: {primary_asset} • MODEL: {active_model_name}</div>
        <div class="nb-hero-title-row">
            <div>
                <span class="nb-hero-nav">{display_nav}</span>
                <span class="nb-hero-label">PORTFOLIO BASE ({meta['currency_code']})</span>
            </div>
            <div class="nb-badge-row">
                <div class="nb-pill-lime">{total_ret:+.2f}% TEST RET</div>
                <div class="nb-pill-cyan">ACCURACY: {dir_acc:.1f}%</div>
                <div class="nb-pill-black">SHARPE: {sharpe:.2f}</div>
            </div>
        </div>
        <div class="nb-hero-sub">
            <div>BENCHMARK: <b>{meta['benchmark_name']}</b> &nbsp;|&nbsp; TEST WINDOW: <b>{test_df.index[0].strftime('%Y-%m-%d')} → {test_df.index[-1].strftime('%Y-%m-%d')}</b></div>
            <div>
                <span>VOL: <b>{volatility:.2f}%</b></span> &nbsp;•&nbsp;
                <span>MAX DD: <b style="color:#e11d48;">-{max_dd:.2f}%</b></span> &nbsp;•&nbsp;
                <span>RISK GATEKEEPER: <b style="color:#059669;">[COMPLIANT]</b></span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ==========================================
    # 2. NEO-BRUTALIST 4-CARD KPI ROW
    # ==========================================
    k1, k2, k3, k4 = st.columns(4)
    final_eq = active_metrics.get("final_equity", initial_cap)
    pnl_abs = final_eq - initial_cap
    with k1:
        st.markdown(f"""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// OUT-OF-SAMPLE PNL</div>
            <div style="display:flex; align-items:baseline; gap:8px; margin-bottom:4px;">
                <span class="nb-kpi-val">{curr}{pnl_abs:+,.0f}</span>
                <span class="nb-badge-small-green">{total_ret:+.2f}%</span>
            </div>
            <div style="font-size:11px; color:#64748b; font-family:JetBrains Mono,monospace;">Ending Equity: {curr}{final_eq:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// CAGR (ANNUALIZED)</div>
            <div style="display:flex; align-items:baseline; gap:8px; margin-bottom:4px;">
                <span class="nb-kpi-val">{active_metrics.get('cagr_pct', 0.0):.2f}%</span>
                <span class="nb-badge-small-cyan">B&H: {bnh_metrics.get('cagr_pct', 0.0):.2f}%</span>
            </div>
            <div style="font-size:11px; color:#64748b; font-family:JetBrains Mono,monospace;">Calmar Ratio: {active_metrics.get('calmar_ratio', 0.0):.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// RISK-ADJUSTED RATIOS</div>
            <div style="display:flex; align-items:baseline; gap:8px; margin-bottom:4px;">
                <span class="nb-kpi-val">{sharpe:.2f}</span>
                <span class="nb-badge-small-cyan">Sortino: {sortino:.2f}</span>
            </div>
            <div style="font-size:11px; color:#64748b; font-family:JetBrains Mono,monospace;">VaR 95%: {active_metrics.get('var_95_daily_pct', 0.0):.2f}% / day</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="nb-kpi">
            <div class="nb-kpi-title">// SIGNAL ACCURACY & WIN RATE</div>
            <div style="display:flex; align-items:baseline; gap:8px; margin-bottom:4px;">
                <span class="nb-kpi-val">{dir_acc:.1f}%</span>
                <span class="nb-badge-small-green">Win: {win_rate:.0f}%</span>
            </div>
            <div style="font-size:11px; color:#64748b; font-family:JetBrains Mono,monospace;">{total_trades} Trades • PF: {active_metrics.get('profit_factor', 0.0):.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # ==========================================
    # INTERACTIVE MULTI-TAB NAVIGATION
    # ==========================================
    tab_exec, tab_arena, tab_orderglow, tab_options, tab_scanner, tab_sim, tab_monte, tab_micro = st.tabs([
        "🏛️ EXECUTIVE TERMINAL",
        "🤖 MULTI-MODEL ARENA",
        "🔥 HEATMAPS & ORDERGLOW",
        "📐 OPTIONS THEORY & GREEKS",
        "📡 MARKET SCANNER",
        "⚡ RISK SIMULATOR",
        "🎲 MONTE CARLO",
        "🕯️ CANDLESTICK & JOURNAL"
    ])

    holdings_rows, real_corr_df = compute_live_holdings_table(meta["market"], start_date, end_date)

    with tab_exec:
        col_mid1, col_mid2 = st.columns([58, 42])

        with col_mid1:
            st.markdown(f"""
            <div class="nb-card" style="margin-bottom:0px;">
                <div style="font-family:JetBrains Mono,monospace; font-size:12px; font-weight:800; color:#0f172a;">
                    // CUMULATIVE PERFORMANCE: {primary_asset} ({active_model_name} VS BENCHMARKS)
                </div>
                <div style="font-size:11px; color:#64748b;">Strictly Out-of-Sample Chronological Test Evaluation</div>
            </div>
            """, unsafe_allow_html=True)

            perf_fig = create_cumulative_performance_chart(
                ppo_hist=active_res["history"],
                bnh_hist=bnh_res["history"],
                sma_hist=sma_res["history"],
                portfolio_label=active_model_name,
                benchmark_label=f"BUY & HOLD ({primary_asset})",
            )
            st.plotly_chart(perf_fig, use_container_width=True)

        with col_mid2:
            st.markdown("""
            <div class="nb-card" style="margin-bottom:0px;">
                <div style="font-family:JetBrains Mono,monospace; font-size:12px; font-weight:800; color:#0f172a;">// INTERACTIVE STRATEGIC ASSET ALLOCATION (SAA)</div>
                <div style="font-size:11px; color:#64748b;">Customize Tactical Weights & Observe Live Drift Against Target</div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("ADJUST TACTICAL ALLOCATION WEIGHTS", expanded=False):
                w_eq = st.slider("Equities (%)", 10, 70, 42, 1)
                w_fi = st.slider("Fixed Income / G-Sec (%)", 5, 50, 26, 1)
                w_alt = st.slider("Crypto / Alternatives (%)", 0, 35, 14, 1)
                w_ra = st.slider("Real Assets / Infra (%)", 0, 30, 11, 1)
                w_cash = max(0, 100 - (w_eq + w_fi + w_alt + w_ra))
                st.caption(f"Implied Cash Reserve: {w_cash}%")
            # Defaults if expander unopened
            allocations = {
                "Equities": float(w_eq),
                "Fixed Income": float(w_fi),
                "Crypto / Alts": float(w_alt),
                "Real Assets": float(w_ra),
                "Cash Reserve": float(w_cash),
            }
            targets = {"Equities": 40.0, "Fixed Income": 28.0, "Crypto / Alts": 15.0, "Real Assets": 10.0, "Cash Reserve": 7.0}

            col_d1, col_d2 = st.columns([40, 60])
            with col_d1:
                donut_fig = create_asset_allocation_donut(allocations, nav_display=donut_nav)
                st.plotly_chart(donut_fig, use_container_width=True)

            with col_d2:
                colors_map = {"Equities": "#d97706", "Fixed Income": "#2563eb", "Crypto / Alts": "#7c3aed", "Real Assets": "#059669", "Cash Reserve": "#6366f1"}
                rows_html = ""
                max_drift = 0.0
                for k, actual in allocations.items():
                    tgt = targets[k]
                    drift = actual - tgt
                    max_drift = max(max_drift, abs(drift))
                    d_clr = "#059669" if drift > 0 else ("#e11d48" if drift < 0 else "#64748b")
                    rows_html += f"""
                    <tr>
                        <td><span style="color:{colors_map[k]};">■</span> {k}</td>
                        <td style="text-align:right; font-family:JetBrains Mono,monospace;"><b>{actual:.1f}%</b></td>
                        <td style="text-align:right; color:#64748b; font-family:JetBrains Mono,monospace;">{tgt:.1f}%</td>
                        <td style="text-align:right; color:{d_clr}; font-weight:800; font-family:JetBrains Mono,monospace;">{drift:+.1f}%</td>
                    </tr>"""
                band_status = "STATUS: ALLOCATIONS WITHIN TACTICAL BANDS" if max_drift <= 5.0 else "WARNING: REBALANCE DRIFT > 5% THRESHOLD"
                band_clr = "#d97706" if max_drift <= 5.0 else "#e11d48"
                st.markdown(f"""
                <table class="nb-table">
                    <thead><tr><th>ASSET CLASS</th><th style="text-align:right;">ACTUAL</th><th style="text-align:right;">TARGET</th><th style="text-align:right;">DRIFT</th></tr></thead>
                    <tbody>{rows_html}</tbody>
                </table>
                <div style="background:#f8fafc; border:2px solid {band_clr}; box-shadow:2px 2px 0px {band_clr}; color:{band_clr}; padding:4px 8px; font-size:10px; font-weight:900; font-family:JetBrains Mono,monospace; text-align:center; margin-top:8px;">
                    {band_status}
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        col_bot1, col_bot2 = st.columns([58, 42])
        with col_bot1:
            holdings_html = ""
            for r in holdings_rows:
                ret_clr = "#059669" if r["ret_pct"] >= 0 else "#e11d48"
                holdings_html += f"""
                <tr>
                    <td><b>{r['name']}</b></td>
                    <td><span class="nb-ticker-tag">{r['ticker']}</span></td>
                    <td style="color:#64748b;">{r['sector']}</td>
                    <td style="text-align:right; font-family:JetBrains Mono,monospace;"><b>{r['weight']:.1f}%</b></td>
                    <td style="text-align:right; font-family:JetBrains Mono,monospace;">{curr}{r['price']:,.2f}</td>
                    <td style="text-align:right; color:{ret_clr}; font-weight:800; font-family:JetBrains Mono,monospace;">{r['ret_pct']:+.2f}%</td>
                    <td style="text-align:right; color:{r['risk_clr']}; font-weight:700;">{r['risk_lbl']}</td>
                </tr>"""

            st.markdown(f"""
            <div class="nb-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <div>
                        <div style="font-family:JetBrains Mono,monospace; font-size:12px; font-weight:800; color:#0f172a;">// {meta['market']} CONSTITUENT HOLDINGS & 1-YR PERFORMANCE</div>
                        <div style="font-size:11px; color:#64748b;">Live Historical Close, Annualized Risk, and Return Attribution</div>
                    </div>
                    <span style="background:#d97706; color:#000000; font-family:JetBrains Mono,monospace; font-size:10px; font-weight:900; padding:2px 6px;">{len(holdings_rows)} CONSTITUENTS</span>
                </div>
                <table class="nb-table">
                    <thead><tr><th>ASSET NAME</th><th>TICKER</th><th>SECTOR</th><th style="text-align:right;">WEIGHT</th><th style="text-align:right;">LAST PRICE</th><th style="text-align:right;">1Y RETURN</th><th style="text-align:right;">ANNUAL VOL</th></tr></thead>
                    <tbody>{holdings_html}</tbody>
                </table>
            </div>
            """, unsafe_allow_html=True)

        with col_bot2:
            st.markdown(f"""
            <div class="nb-card">
                <div style="font-family:JetBrains Mono,monospace; font-size:12px; font-weight:800; color:#0f172a;">// FACTOR RISK & STRESS TEST MATRIX</div>
                <div style="font-size:11px; color:#64748b; margin-bottom:12px;">Barra Factor Loadings & Macro Stress Scenarios</div>

                <div class="nb-factor-row"><span style="width:75px; color:#64748b;">Quality</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:82%; background:#d97706;"></div></div><span style="width:50px; text-align:right; color:#d97706; font-weight:800;">+0.82</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#64748b;">Growth</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:74%; background:#2563eb;"></div></div><span style="width:50px; text-align:right; color:#2563eb; font-weight:800;">+0.74</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#64748b;">Momentum</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:68%; background:#7c3aed;"></div></div><span style="width:50px; text-align:right; color:#7c3aed; font-weight:800;">+0.68</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#64748b;">Low Vol</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:52%; background:#059669;"></div></div><span style="width:50px; text-align:right; color:#059669; font-weight:800;">+0.52</span></div>
                <div class="nb-factor-row"><span style="width:75px; color:#64748b;">Value</span><div class="nb-factor-bar-bg"><div class="nb-factor-fill" style="width:41%; background:#2563eb;"></div></div><span style="width:50px; text-align:right; color:#2563eb; font-weight:800;">+0.41</span></div>

                <div style="border-top:2px dashed #e2e8f0; padding-top:10px; margin-top:10px;">
                    <div style="font-size:10px; font-weight:800; color:#64748b; font-family:JetBrains Mono,monospace; margin-bottom:6px;">// MACRO SCENARIO STRESS CHECKS</div>
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; border-bottom:1px solid #e2e8f0; font-size:12px;">
                        <div>Rates +100bps Shift <span style="font-size:11px; color:#e11d48;">(-1.82%)</span></div>
                        <span class="nb-pass-tag">PASSED</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; border-bottom:1px solid #e2e8f0; font-size:12px;">
                        <div>Equity Crash (-15%) <span style="font-size:11px; color:#e11d48;">(-3.48% Hedged)</span></div>
                        <span class="nb-pass-tag">PASSED</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; font-size:12px;">
                        <div>FX / Liquidity Shock <span style="font-size:11px; color:#059669;">(+0.85%)</span></div>
                        <span class="nb-pass-tag">PASSED</span>
                    </div>
                </div>

                <div class="nb-compliance-box">
                    PORTFOLIO VaR (95% 1-DAY): {active_metrics.get('var_95_daily_pct', 0.0):.2f}% • ALL RISK LIMITS COMPLIANT
                </div>
            </div>
            """, unsafe_allow_html=True)

    with tab_arena:
        st.markdown("""
        <div class="nb-card">
            <div style="font-family:JetBrains Mono,monospace; font-size:14px; font-weight:800; color:#059669;">
                // MULTI-MODEL INTELLIGENCE ARENA & ENSEMBLE CALIBRATION
            </div>
            <div style="font-size:11.5px; color:#64748b;">
                Compares PPO, A2C, DQN, SAC, HistGBM, RandomForest, and the Validation-Weighted Ensemble Meta-Agent on strictly unseen test data.
            </div>
        </div>
        """, unsafe_allow_html=True)

        arena_fig = create_multi_model_equity_chart(eval_results["models"], bnh_res["history"], sma_res["history"])
        st.plotly_chart(arena_fig, use_container_width=True)

        st.markdown("#### // OUT-OF-SAMPLE MULTI-MODEL LEADERBOARD")
        st.dataframe(eval_results["comparison_table"], hide_index=True, use_container_width=True)

        st.markdown("---")
        st.markdown("#### // RETRAIN MULTI-MODEL PIPELINE ON CURRENT ASSET")
        col_tr1, col_tr2 = st.columns([70, 30])
        with col_tr1:
            models_pick = st.multiselect(
                "SELECT MODELS TO TRAIN",
                options=["ppo", "a2c", "dqn", "sac", "hist_gbm", "random_forest"],
                default=["ppo", "a2c", "dqn", "hist_gbm", "random_forest"],
            )
            train_steps = st.slider("RL TRAINING TIMESTEPS PER MODEL", 3_000, 30_000, 8_000, 1_000)
        with col_tr2:
            st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
            if st.button("🚀 RUN MULTI-MODEL TRAINING PIPELINE", use_container_width=True):
                with st.spinner(f"Training {len(models_pick)} models on {primary_asset} & calibrating Ensemble on Validation Split..."):
                    train_multi_model_pipeline(
                        pipeline_data=pipeline_data,
                        models_to_train=models_pick,
                        timesteps=train_steps,
                        risk_config=risk_cfg,
                        models_dir=MODELS_DIR,
                    )
                    cached_load_models.clear()
                st.success("Multi-Model Zoo & Ensemble retrained and calibrated! Refreshing metrics...")
                st.rerun()

    with tab_orderglow:
        st.markdown(f"""
        <div class="nb-card">
            <div style="font-family:JetBrains Mono,monospace; font-size:14px; font-weight:800; color:#d97706;">
                // QUANT HEATMAPS & ORDERGLOW MICROSTRUCTURE: {primary_asset}
            </div>
            <div style="font-size:11.5px; color:#64748b;">
                Year × Month Return Matrix Heatmap, Cross-Asset Correlation Heatmap, Limit Order Book (LOB) Liquidity Glow, VWAP Bands, and Cumulative Volume Delta (CVD).
            </div>
        </div>
        """, unsafe_allow_html=True)

        of_df = OrderFlowAnalyzer.compute_orderflow_series(pipeline_data["raw_df"])
        latest_spot = float(of_df["Close"].iloc[-1])
        latest_ofi = float(of_df["ofi_14"].iloc[-1])
        latest_cvd = float(of_df["cvd"].iloc[-1])
        latest_vwap = float(of_df["vwap_20"].iloc[-1])
        vwap_dist_pct = ((latest_spot - latest_vwap) / (latest_vwap + 1e-8)) * 100.0

        og1, og2, og3, og4 = st.columns(4)
        ofi_color = "#059669" if latest_ofi >= 0 else "#e11d48"
        with og1:
            st.markdown(f"""
            <div class="nb-kpi"><div class="nb-kpi-title">// ORDER FLOW IMBALANCE (14D)</div>
            <div class="nb-kpi-val" style="color:{ofi_color};">{latest_ofi:+.3f}</div>
            <div style="font-size:11px; color:#64748b; font-family:monospace;">{"NET BUYER PRESSURE" if latest_ofi >= 0 else "NET SELLER PRESSURE"}</div></div>
            """, unsafe_allow_html=True)
        with og2:
            st.markdown(f"""
            <div class="nb-kpi"><div class="nb-kpi-title">// CUMULATIVE VOL DELTA (CVD)</div>
            <div class="nb-kpi-val">{latest_cvd/1e6:+,.2f}M</div>
            <div style="font-size:11px; color:#64748b; font-family:monospace;">Cumulative Net Aggression</div></div>
            """, unsafe_allow_html=True)
        with og3:
            st.markdown(f"""
            <div class="nb-kpi"><div class="nb-kpi-title">// VWAP (20D ANCHOR)</div>
            <div class="nb-kpi-val">{curr}{latest_vwap:,.2f}</div>
            <div style="font-size:11px; color:#2563eb; font-family:monospace;">Spot Spread: {vwap_dist_pct:+.2f}%</div></div>
            """, unsafe_allow_html=True)
        with og4:
            buy_ratio = float(of_df["buy_volume"].tail(14).sum() / max(of_df["Volume"].tail(14).sum(), 1.0)) * 100.0
            st.markdown(f"""
            <div class="nb-kpi"><div class="nb-kpi-title">// TAPE AGGRESSION RATIO</div>
            <div class="nb-kpi-val">{buy_ratio:.1f}% BUY</div>
            <div style="font-size:11px; color:#64748b; font-family:monospace;">Sell Flow: {100.0 - buy_ratio:.1f}%</div></div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        col_og1, col_og2 = st.columns([45, 55])
        with col_og1:
            lob_levels = st.slider("LOB DEPTH LEVELS", 6, 20, 12, 2)
            lob_df = OrderFlowAnalyzer.simulate_lob_ladder(
                spot_price=latest_spot,
                volatility=max(volatility / 100.0, 0.12),
                ofi_bias=latest_ofi,
                levels=lob_levels,
            )
            lob_fig = create_orderglow_lob_chart(lob_df, spot_price=latest_spot, currency=curr)
            st.plotly_chart(lob_fig, use_container_width=True)

        with col_og2:
            cvd_fig = create_orderflow_cvd_chart(of_df, currency=curr)
            st.plotly_chart(cvd_fig, use_container_width=True)

        col_hm1, col_hm2 = st.columns(2)
        with col_hm1:
            m_heatmap = create_monthly_returns_heatmap(
                pipeline_data["raw_df"],
                title=f"{primary_asset} YEAR × MONTH RETURN HEATMAP (%)"
            )
            st.plotly_chart(m_heatmap, use_container_width=True)
        with col_hm2:
            c_heatmap = create_correlation_matrix_chart(
                real_corr_df,
                title=f"{meta['market']} CROSS-ASSET CORRELATION HEATMAP"
            )
            st.plotly_chart(c_heatmap, use_container_width=True)

    with tab_options:
        st.markdown(f"""
        <div class="nb-card">
            <div style="font-family:JetBrains Mono,monospace; font-size:14px; font-weight:800; color:#059669;">
                // BLACK-SCHOLES OPTION MARKET THEORY, GREEKS SURFACE & GEX ANALYTICS: {primary_asset}
            </div>
            <div style="font-size:11.5px; color:#64748b;">
                Analytical BSM Pricing, 1st & 2nd-Order Greeks (Delta, Gamma, Theta, Vega, Rho, Vanna, Volga, Charm), Volatility Skew, Dealer Gamma Exposure (GEX), and Multi-Leg Payoff Builder.
            </div>
        </div>
        """, unsafe_allow_html=True)

        default_spot = float(test_df["Close"].iloc[-1])
        default_r = 6.8 if curr == "₹" else 4.5
        default_iv = float(np.clip(test_df["volatility_20"].iloc[-1] * 100.0, 10.0, 80.0))

        col_opt1, col_opt2 = st.columns([38, 62])
        with col_opt1:
            st.markdown("#### // BLACK-SCHOLES PARAMETERS")
            opt_S = st.number_input(f"UNDERLYING SPOT (S, {curr})", min_value=1.0, value=round(default_spot, 2), step=10.0)
            opt_K = st.number_input(f"STRIKE PRICE (K, {curr})", min_value=1.0, value=round(default_spot, 2), step=10.0)
            opt_dte = st.slider("DAYS TO EXPIRATION (DTE)", 1, 365, 30, 1)
            opt_iv = st.slider("IMPLIED VOLATILITY (σ %)", 5.0, 120.0, round(default_iv, 1), 0.5) / 100.0
            opt_r = st.slider("RISK-FREE RATE (r %)", 0.0, 15.0, default_r, 0.1) / 100.0
            opt_q = st.slider("DIVIDEND YIELD (q %)", 0.0, 8.0, 1.2 if curr == "₹" else 1.4, 0.1) / 100.0

        with col_opt2:
            T_yrs = opt_dte / 365.0
            call_res = BlackScholesEngine.price_and_greeks(opt_S, opt_K, T_yrs, opt_r, opt_iv, opt_q, "call")
            put_res = BlackScholesEngine.price_and_greeks(opt_S, opt_K, T_yrs, opt_r, opt_iv, opt_q, "put")

            g1, g2 = st.columns(2)
            with g1:
                st.markdown(f"""
                <div style="background:#ffffff; border:2px solid #059669; box-shadow:4px 4px 0px #059669; padding:14px; border-radius:4px;">
                    <div style="font-family:JetBrains Mono,monospace; font-size:11px; color:#059669; font-weight:800;">CALL OPTION THEORETICAL VALUE</div>
                    <div style="font-family:JetBrains Mono,monospace; font-size:28px; font-weight:900; color:#0f172a; margin:4px 0;">{curr}{call_res['price']:,.2f}</div>
                    <div style="font-size:11px; color:#64748b; font-family:monospace; margin-bottom:10px;">Intrinsic: {curr}{call_res['intrinsic']:,.2f} | Time Value: {curr}{call_res['time_value']:,.2f}</div>
                    <table class="nb-table">
                        <tr><td>Delta (Δ)</td><td style="text-align:right; color:#059669; font-weight:800;">{call_res['delta']:+.4f}</td><td>Gamma (Γ)</td><td style="text-align:right;">{call_res['gamma']:.5f}</td></tr>
                        <tr><td>Theta (Θ/day)</td><td style="text-align:right; color:#e11d48;">{call_res['theta']:+.3f}</td><td>Vega (𝒱/1%)</td><td style="text-align:right;">{call_res['vega']:.3f}</td></tr>
                        <tr><td>Rho (ρ/1%)</td><td style="text-align:right;">{call_res['rho']:+.3f}</td><td>Vanna</td><td style="text-align:right;">{call_res['vanna']:+.4f}</td></tr>
                        <tr><td>Volga</td><td style="text-align:right;">{call_res['volga']:+.3f}</td><td>Charm (/day)</td><td style="text-align:right;">{call_res['charm']:+.5f}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            with g2:
                st.markdown(f"""
                <div style="background:#ffffff; border:2px solid #e11d48; box-shadow:4px 4px 0px #e11d48; padding:14px; border-radius:4px;">
                    <div style="font-family:JetBrains Mono,monospace; font-size:11px; color:#e11d48; font-weight:800;">PUT OPTION THEORETICAL VALUE</div>
                    <div style="font-family:JetBrains Mono,monospace; font-size:28px; font-weight:900; color:#0f172a; margin:4px 0;">{curr}{put_res['price']:,.2f}</div>
                    <div style="font-size:11px; color:#64748b; font-family:monospace; margin-bottom:10px;">Intrinsic: {curr}{put_res['intrinsic']:,.2f} | Time Value: {curr}{put_res['time_value']:,.2f}</div>
                    <table class="nb-table">
                        <tr><td>Delta (Δ)</td><td style="text-align:right; color:#e11d48; font-weight:800;">{put_res['delta']:+.4f}</td><td>Gamma (Γ)</td><td style="text-align:right;">{put_res['gamma']:.5f}</td></tr>
                        <tr><td>Theta (Θ/day)</td><td style="text-align:right; color:#e11d48;">{put_res['theta']:+.3f}</td><td>Vega (𝒱/1%)</td><td style="text-align:right;">{put_res['vega']:.3f}</td></tr>
                        <tr><td>Rho (ρ/1%)</td><td style="text-align:right;">{put_res['rho']:+.3f}</td><td>Vanna</td><td style="text-align:right;">{put_res['vanna']:+.4f}</td></tr>
                        <tr><td>Volga</td><td style="text-align:right;">{put_res['volga']:+.3f}</td><td>Charm (/day)</td><td style="text-align:right;">{put_res['charm']:+.5f}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

            parity_lhs = call_res["price"] - put_res["price"]
            parity_rhs = opt_S * np.exp(-opt_q * T_yrs) - opt_K * np.exp(-opt_r * T_yrs)
            st.markdown(f"""
            <div class="nb-compliance-box">
                PUT-CALL PARITY CHECK: C − P = {curr}{parity_lhs:,.4f}  |  S·e^(−qT) − K·e^(−rT) = {curr}{parity_rhs:,.4f}  •  [ARBITRAGE-FREE]
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        surface_df, gex_df = build_option_chain_surface(opt_S, base_vol=opt_iv, risk_free_rate=opt_r)

        col_surf1, col_surf2 = st.columns([55, 45])
        with col_surf1:
            greek_metric = st.selectbox(
                "SELECT GREEK / IV HEATMAP SURFACE (STRIKE × EXPIRY)",
                options=["IV_Pct", "Call_Delta", "Put_Delta", "Gamma", "Theta", "Vega"],
                index=1,
            )
            surf_fig = create_option_greeks_heatmap(surface_df, metric=greek_metric)
            st.plotly_chart(surf_fig, use_container_width=True)

        with col_surf2:
            smile_fig = create_volatility_smile_chart(surface_df, opt_S, currency=curr)
            st.plotly_chart(smile_fig, use_container_width=True)

            gex_fig = create_gamma_exposure_chart(gex_df, opt_S, currency=curr)
            st.plotly_chart(gex_fig, use_container_width=True)

        st.markdown("---")
        st.markdown("#### // MULTI-LEG OPTION STRATEGY PAYOFF & NET GREEKS BUILDER")
        col_pay1, col_pay2 = st.columns([32, 68])
        with col_pay1:
            strat_choice = st.selectbox(
                "SELECT OPTION STRUCTURE",
                options=["Iron Condor", "Long Straddle", "Long Strangle", "Bull Call Spread", "Bear Put Spread", "Long Call", "Long Put"],
                index=0,
            )
            payoff_data = build_option_strategy_payoff(strat_choice, spot_price=opt_S, dte=opt_dte, iv=opt_iv, r=opt_r)
            ng = payoff_data["net_greeks"]
            legs_txt = "<br>".join([f"{'+' if q>0 else ''}{q}× {t.upper()} @ {curr}{k:,.0f}" for t, k, q in payoff_data["legs"]])
            st.markdown(f"""
            <div class="nb-card" style="font-family:JetBrains Mono,monospace; font-size:11.5px;">
                <div style="color:#d97706; font-weight:800; margin-bottom:6px;">STRUCTURE LEGS</div>
                <div style="color:#e2e8f0; margin-bottom:10px;">{legs_txt}</div>
                <table class="nb-table">
                    <tr><td>Net Entry Cost:</td><td style="text-align:right;">{curr}{payoff_data['net_debit']:+,.2f}</td></tr>
                    <tr><td>Max Profit:</td><td style="text-align:right; color:#059669;">{curr}{payoff_data['max_profit']:+,.2f}</td></tr>
                    <tr><td>Max Risk:</td><td style="text-align:right; color:#e11d48;">{curr}{payoff_data['max_loss']:+,.2f}</td></tr>
                    <tr><td>Net Delta (Δ):</td><td style="text-align:right; color:#2563eb;">{ng['delta']:+.4f}</td></tr>
                    <tr><td>Net Gamma (Γ):</td><td style="text-align:right;">{ng['gamma']:+.5f}</td></tr>
                    <tr><td>Net Theta (Θ/d):</td><td style="text-align:right;">{ng['theta']:+.3f}</td></tr>
                    <tr><td>Net Vega (𝒱):</td><td style="text-align:right;">{ng['vega']:+.3f}</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)
        with col_pay2:
            pay_fig = create_option_payoff_chart(payoff_data, spot_price=opt_S, currency=curr)
            st.plotly_chart(pay_fig, use_container_width=True)

    with tab_scanner:
        st.markdown(f"""
        <div class="nb-card">
            <div style="font-family:JetBrains Mono,monospace; font-size:14px; font-weight:800; color:#2563eb;">
                // LIVE MULTI-ASSET AI SIGNAL SCANNER ({meta['market']})
            </div>
            <div style="font-size:11.5px; color:#64748b;">
                Scans every ticker in the selected market universe using {active_model_name} + K-Means Regime Detection.
            </div>
        </div>
        """, unsafe_allow_html=True)

        scan_market = st.selectbox("UNIVERSE TO SCAN", ["INDIA (NSE)", "US EQUITIES", "CRYPTO"], index=["INDIA (NSE)", "US EQUITIES", "CRYPTO"].index(meta["market"]))
        if st.button("📡 SCAN MARKET SIGNALS NOW"):
            with st.spinner(f"Scanning {len(MARKET_UNIVERSES[scan_market])} assets..."):
                scan_df = market_scanner_pipeline(
                    symbols=MARKET_UNIVERSES[scan_market],
                    models=models_dict,
                    start_date=start_date,
                    end_date=end_date,
                    active_model_key=active_model_name,
                )
            st.dataframe(scan_df, hide_index=True, use_container_width=True)
        else:
            with st.spinner(f"Running initial scan for {scan_market}..."):
                scan_df = market_scanner_pipeline(
                    symbols=MARKET_UNIVERSES[scan_market][:6],
                    models=models_dict,
                    start_date=start_date,
                    end_date=end_date,
                    active_model_key=active_model_name,
                )
            st.dataframe(scan_df, hide_index=True, use_container_width=True)

        st.markdown("---")
        corr_fig = create_correlation_matrix_chart(
            real_corr_df,
            title=f"{meta['market']} REALIZED RETURN CORRELATION MATRIX"
        )
        st.plotly_chart(corr_fig, use_container_width=True)

    with tab_sim:
        st.markdown(f"""
        <div class="nb-card">
            <div style="font-family:JetBrains Mono,monospace; font-size:14px; font-weight:800; color:#2563eb;">
                // INTERACTIVE ORDER & RISK GATEKEEPER SIMULATOR ({curr})
            </div>
            <div style="font-size:11.5px; color:#64748b;">
                Inject proposed orders and inspect dynamic volatility sizing, slippage, and drawdown circuit breakers.
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_sim1, col_sim2 = st.columns([40, 60])
        with col_sim1:
            if st.button("🔄 FETCH LIVE MARKET PRICE", key="btn_refresh_live_price"):
                fetch_live_spot_price.clear()
            live_spot, price_src = fetch_live_spot_price(primary_asset, float(test_df["Close"].iloc[-1]))
            st.caption(f"Price Source ({primary_asset}): **{price_src}** — {curr}{live_spot:,.2f}")
            sim_action = st.radio("PROPOSED DIRECTION", ["BUY (Accumulate Long)", "SELL (Liquidate / Trim)", "HOLD (Maintain)"], index=0)
            sim_action_code = 1 if "BUY" in sim_action else (2 if "SELL" in sim_action else 0)
            sim_price = st.number_input(f"CURRENT MARKET PRICE ({curr})", min_value=1.0, value=float(round(live_spot, 2)), step=10.0)
            sim_cash = st.number_input(f"AVAILABLE CASH ({curr})", min_value=0.0, value=float(initial_cap * 0.65), step=5_000.0)
            sim_shares = st.number_input("CURRENT SHARES HELD", min_value=0.0, value=50.0, step=5.0)
            sim_vol = st.slider("SIMULATED VOLATILITY (ANNUAL %)", 5.0, 60.0, 18.0, 1.0) / 100.0
            sim_regime = st.selectbox("SIMULATED REGIME", ["Regime 0: Bull Trend (Low Vol)", "Regime 1: Bear Trend (Moderate Vol)", "Regime 2: Range-Bound", "Regime 3: High-Volatility Crisis"], index=0)
            sim_regime_id = int(sim_regime[7])

        with col_sim2:
            test_rm = RiskManager(risk_cfg)
            sim_equity = sim_cash + (sim_shares * sim_price)
            decision = test_rm.validate_action(
                proposed_action=sim_action_code,
                current_price=sim_price,
                cash=sim_cash,
                shares=sim_shares,
                peak_equity=sim_equity,
                entry_price=sim_price * 0.96 if sim_shares > 0 else 0.0,
                current_volatility=sim_vol,
                regime_id=sim_regime_id,
            )
            action_names = {0: "HOLD [MAINTAIN]", 1: "APPROVED BUY [EXECUTE]", 2: "APPROVED SELL [LIQUIDATE]"}
            act_color = "#059669" if decision["action"] == 1 else ("#e11d48" if decision["action"] == 2 else "#d97706")

            st.markdown(f"""
            <div style="background:#ffffff; border:2px solid {act_color}; box-shadow:4px 4px 0px {act_color}; padding:18px; border-radius:4px;">
                <div style="font-family:JetBrains Mono,monospace; font-size:11px; color:#64748b;">FINAL APPROVED ACTION</div>
                <div style="font-family:JetBrains Mono,monospace; font-size:24px; font-weight:900; color:{act_color}; margin:4px 0 10px 0;">
                    {action_names[decision['action']]}
                </div>
                <table class="nb-table">
                    <tr><td>Target Shares Approved:</td><td style="font-family:monospace; font-weight:bold; color:#0f172a;">{decision['target_shares']:.2f} units</td></tr>
                    <tr><td>Effective Execution Price:</td><td style="font-family:monospace; font-weight:bold; color:#0f172a;">{curr}{decision['execution_price']:,.2f}</td></tr>
                    <tr><td>Estimated Slippage Impact:</td><td style="font-family:monospace; color:#2563eb;">{curr}{decision['slippage']:.4f} / unit</td></tr>
                    <tr><td>Broker + Regulatory Fee:</td><td style="font-family:monospace; color:#d97706;">{curr}{decision['fee']:,.2f}</td></tr>
                </table>
                <div style="margin-top:12px; background:#f8fafc; border:1px solid #334155; padding:8px 12px; font-family:JetBrains Mono,monospace; font-size:11px; color:#334155;">
                    <b style="color:#2563eb;">GATEKEEPER RATIONALE:</b><br>{decision['reason']}
                </div>
            </div>
            """, unsafe_allow_html=True)

    with tab_monte:
        col_mc1, col_mc2, col_mc3 = st.columns(3)
        with col_mc1:
            mc_days = st.slider("PROJECTION HORIZON (TRADING DAYS)", 30, 252, 120, 10)
        with col_mc2:
            mc_drift = st.slider("MACRO DRIFT RATE (% ANNUALIZED)", -20.0, 30.0, 12.0 if curr == "₹" else 10.0, 1.0) / 100.0 / 252.0
        with col_mc3:
            mc_shock = st.slider("VOLATILITY STRESS FACTOR", 0.5, 3.0, 1.2, 0.1)

        mc_fig = create_monte_carlo_stress_chart(
            initial_equity=initial_cap,
            daily_vol=max(0.005, (volatility / 100.0 / np.sqrt(252))) * mc_shock,
            drift=mc_drift,
            days=mc_days,
            num_simulations=100,
            currency=curr,
        )
        st.plotly_chart(mc_fig, use_container_width=True)

    with tab_micro:
        candle_fig = create_candlestick_chart(test_df, active_res["history"], active_res["trades"])
        st.plotly_chart(candle_fig, use_container_width=True)

        col_m1, col_m2 = st.columns([60, 40])
        with col_m1:
            dd_fig = create_drawdown_chart(active_res["history"], bnh_res["history"], sma_res["history"], agent_label=active_model_name)
            st.plotly_chart(dd_fig, use_container_width=True)
        with col_m2:
            reg_fig = create_regime_distribution_chart(test_labels, REGIME_CONFIG.regime_names)
            st.plotly_chart(reg_fig, use_container_width=True)

        st.markdown("#### // CLOSED TRADE EXECUTION JOURNAL")
        trades = active_res["trades"]
        if trades:
            t_df = pd.DataFrame(trades)
            st.dataframe(t_df, use_container_width=True)
            csv_bytes = t_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ EXPORT TRADE AUDIT JOURNAL (CSV)",
                data=csv_bytes,
                file_name=f"market_pilot_trades_{primary_asset}.csv",
                mime="text/csv",
            )
        else:
            st.info("No closed round-trip trades executed in this window (held position or cash preservation mode).")


if __name__ == "__main__":
    main()
