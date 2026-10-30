"""Module 6 (Part B) — Main Streamlit Quantitative Trading Dashboard
Provides end-to-end interactive exploration, backtesting, strategy benchmarking,
market regime intelligence, and risk governance diagnostics.
"""
import sys
from pathlib import Path

# Ensure root workspace directory is in python path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import streamlit as st
import pandas as pd
import numpy as np

from config import (
    DATA_CONFIG, FEATURE_CONFIG, REGIME_CONFIG, RISK_CONFIG,
    MarketDataConfig, RiskConfig, MODELS_DIR
)
from src.data_loader import MarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.regime_detection import MarketRegimeDetector
from src.trading_environment import TradingEnvironment
from src.ppo_trainer import PPOTrainer
from src.backtester import BacktestEngine
from dashboard.components import (
    create_candlestick_chart,
    create_equity_curves_chart,
    create_drawdown_chart,
    create_regime_distribution_chart,
)

# Page configuration
st.set_page_config(
    page_title="Market Pilot — Institutional AI Quant Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e222d;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #2a2e39;
        margin-bottom: 12px;
    }
    .metric-title {
        font-size: 13px;
        color: #787b86;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-delta-pos {
        color: #00e676;
        font-size: 14px;
    }
    .metric-delta-neg {
        color: #ff5252;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_and_preprocess_pipeline(symbol: str, start_date: str, end_date: str):
    """Loads market data, fits features, regimes, and prepares train/val/test splits."""
    loader = MarketDataLoader()
    raw_df = loader.fetch_data(symbol=symbol, start_date=start_date, end_date=end_date)
    
    # Feature engineering
    fe = FeatureEngineer()
    featured_df = fe.compute_features(raw_df)
    
    # Split
    train_df, val_df, test_df = loader.train_val_test_split(featured_df)
    
    # Fit scaler strictly on train set to prevent leakage
    fe.fit_scaler(train_df)
    
    # Fit regime detector strictly on train set
    regime_detector = MarketRegimeDetector()
    regime_detector.fit(train_df)
    
    # Transform test set (out-of-sample)
    test_scaled = fe.transform_features(test_df)
    test_labels, test_probs = regime_detector.predict(test_df)
    
    # Transform train set
    train_scaled = fe.transform_features(train_df)
    train_labels, train_probs = regime_detector.predict(train_df)
    
    return {
        "raw_df": raw_df,
        "featured_df": featured_df,
        "train_df": train_df,
        "test_df": test_df,
        "train_scaled": train_scaled,
        "train_labels": train_labels,
        "train_probs": train_probs,
        "test_scaled": test_scaled,
        "test_labels": test_labels,
        "test_probs": test_probs,
        "feature_engineer": fe,
        "regime_detector": regime_detector,
    }


def main():
    st.sidebar.title("⚡ Market Pilot AI")
    st.sidebar.caption("Autonomous Quantitative DRL Trading Engine")

    # Asset Universe
    asset_options = ["SPY", "AAPL", "MSFT", "NVDA", "TSLA", "BTC-USD", "ETH-USD"]
    selected_asset = st.sidebar.selectbox("Asset Universe", options=asset_options, index=0)

    # Date Range
    col_d1, col_d2 = st.sidebar.columns(2)
    with col_d1:
        start_date = st.date_input("Start Date", value=pd.to_datetime("2020-01-01")).strftime("%Y-%m-%d")
    with col_d2:
        end_date = st.date_input("End Date", value=pd.to_datetime("2024-06-30")).strftime("%Y-%m-%d")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🛡️ Risk Governance Parameters")

    initial_cash = st.sidebar.number_input("Initial Capital ($)", min_value=1_000.0, max_value=10_000_000.0, value=100_000.0, step=10_000.0)
    max_drawdown = st.sidebar.slider("Max Drawdown Circuit Breaker (%)", min_value=5.0, max_value=35.0, value=15.0, step=1.0) / 100.0
    stop_loss = st.sidebar.slider("Stop-Loss Limit (%)", min_value=2.0, max_value=20.0, value=5.0, step=0.5) / 100.0
    take_profit = st.sidebar.slider("Take-Profit Target (%)", min_value=5.0, max_value=30.0, value=12.0, step=1.0) / 100.0
    max_position = st.sidebar.slider("Max Position Allocation (%)", min_value=10.0, max_value=100.0, value=40.0, step=5.0) / 100.0
    fee_bps = st.sidebar.slider("Broker Commission (bps)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)
    slippage_bps = st.sidebar.slider("Execution Slippage (bps)", min_value=0.0, max_value=30.0, value=5.0, step=1.0)
    vol_sizing = st.sidebar.checkbox("Volatility-Targeted Sizing", value=True)

    risk_cfg = RiskConfig(
        initial_cash=float(initial_cash),
        max_drawdown_limit=float(max_drawdown),
        max_position_size=float(max_position),
        stop_loss_pct=float(stop_loss),
        take_profit_pct=float(take_profit),
        transaction_fee_pct=float(fee_bps / 10_000.0),
        slippage_pct=float(slippage_bps / 10_000.0),
        use_volatility_sizing=vol_sizing,
    )

    st.sidebar.markdown("---")
    retrain_clicked = st.sidebar.button("🚀 Train / Re-train PPO Policy", use_container_width=True)

    # Process Market Data Pipeline
    with st.spinner("Processing market telemetry and regimes..."):
        pipeline = load_and_preprocess_pipeline(selected_asset, start_date, end_date)

    test_df = pipeline["test_df"]
    test_scaled = pipeline["test_scaled"]
    test_labels = pipeline["test_labels"]
    test_probs = pipeline["test_probs"]

    # Initialize Environment
    test_env = TradingEnvironment(
        df=test_df,
        scaled_features=test_scaled,
        regime_labels=test_labels,
        regime_probs=test_probs,
        risk_config=risk_cfg,
    )

    # Agent loading or training
    ppo_trainer = PPOTrainer()
    model_path = MODELS_DIR / "ppo_agent.zip"

    if retrain_clicked or not model_path.exists():
        with st.spinner("Training Deep Reinforcement Learning Agent on chronological train partition..."):
            train_env = TradingEnvironment(
                df=pipeline["train_df"],
                scaled_features=pipeline["train_scaled"],
                regime_labels=pipeline["train_labels"],
                regime_probs=pipeline["train_probs"],
                risk_config=risk_cfg,
            )
            ppo_trainer.create_model(train_env)
            ppo_trainer.train(train_env, total_timesteps=15_000, save_path=model_path)
            st.sidebar.success("Model trained successfully!")

    # Load agent
    agent_model = ppo_trainer.load(model_path=model_path, env=test_env)

    # Run comparative backtesting
    backtester = BacktestEngine(risk_config=risk_cfg)
    results = backtester.compare_strategies(test_env, agent_model, test_df)

    ppo_res = results["ppo"]
    bnh_res = results["buy_and_hold"]
    sma_res = results["sma_crossover"]
    ppo_metrics = ppo_res["metrics"]
    bnh_metrics = bnh_res["metrics"]

    # Header
    st.title(f"📊 Quantitative Intelligence: {selected_asset}")
    st.markdown(
        f"**Evaluation Period (Out-of-Sample Test Set):** `{test_df.index[0].strftime('%Y-%m-%d')}` to `{test_df.index[-1].strftime('%Y-%m-%d')}` | "
        f"**Observations:** `{len(test_df)} bars` | "
        f"**Data Integrity:** Scalers & Regimes fit strictly on historical training partition (Zero Data Leakage)."
    )

    # KPI Top Metrics Cards
    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)

    def render_kpi(col, title, val_str, delta_str, is_pos=True):
        delta_class = "metric-delta-pos" if is_pos else "metric-delta-neg"
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{val_str}</div>
            <div class="{delta_class}">{delta_str}</div>
        </div>
        """, unsafe_allow_html=True)

    ppo_ret = ppo_metrics.get("total_return_pct", 0.0)
    bnh_ret = bnh_metrics.get("total_return_pct", 0.0)
    ret_diff = ppo_ret - bnh_ret

    render_kpi(kpi1, "PPO Total Return", f"{ppo_ret:+.2f}%", f"{ret_diff:+.2f}% vs B&H", is_pos=(ret_diff >= 0))
    render_kpi(kpi2, "Sharpe Ratio", f"{ppo_metrics.get('sharpe_ratio', 0.0):.2f}", f"B&H: {bnh_metrics.get('sharpe_ratio', 0.0):.2f}", is_pos=ppo_metrics.get('sharpe_ratio', 0.0) >= bnh_metrics.get('sharpe_ratio', 0.0))
    render_kpi(kpi3, "Sortino Ratio", f"{ppo_metrics.get('sortino_ratio', 0.0):.2f}", f"B&H: {bnh_metrics.get('sortino_ratio', 0.0):.2f}", is_pos=ppo_metrics.get('sortino_ratio', 0.0) >= bnh_metrics.get('sortino_ratio', 0.0))
    render_kpi(kpi4, "Max Drawdown", f"{ppo_metrics.get('max_drawdown_pct', 0.0):.2f}%", f"B&H: {bnh_metrics.get('max_drawdown_pct', 0.0):.2f}%", is_pos=ppo_metrics.get('max_drawdown_pct', 0.0) <= bnh_metrics.get('max_drawdown_pct', 0.0))
    render_kpi(kpi5, "Win Rate", f"{ppo_metrics.get('win_rate', 0.0)*100:.1f}%", f"{ppo_metrics.get('total_trades', 0)} closed trades", is_pos=True)
    render_kpi(kpi6, "Calmar Ratio", f"{ppo_metrics.get('calmar_ratio', 0.0):.2f}", f"B&H: {bnh_metrics.get('calmar_ratio', 0.0):.2f}", is_pos=ppo_metrics.get('calmar_ratio', 0.0) >= bnh_metrics.get('calmar_ratio', 0.0))

    # Main Tabs
    tab_overview, tab_market, tab_risk, tab_architecture = st.tabs([
        "📈 Portfolio & Performance",
        "🕯️ Market Action & Regimes",
        "🛡️ Risk Governance & Trades",
        "🧠 Model & System Architecture"
    ])

    with tab_overview:
        col_main1, col_main2 = st.columns([7, 3])
        with col_main1:
            equity_fig = create_equity_curves_chart(ppo_res["history"], bnh_res["history"], sma_res["history"])
            st.plotly_chart(equity_fig, use_container_width=True)

            dd_fig = create_drawdown_chart(ppo_res["history"], bnh_res["history"], sma_res["history"])
            st.plotly_chart(dd_fig, use_container_width=True)

        with col_main2:
            st.subheader("Strategy Scorecard")
            st.dataframe(results["comparison_table"], hide_index=True, use_container_width=True)

            regime_donut = create_regime_distribution_chart(test_labels, REGIME_CONFIG.regime_names)
            st.plotly_chart(regime_donut, use_container_width=True)

    with tab_market:
        st.subheader("Interactive Price Microstructure & Execution Points")
        candle_fig = create_candlestick_chart(test_df, ppo_res["history"], ppo_res["trades"])
        st.plotly_chart(candle_fig, use_container_width=True)

        # Regimes & Indicators summary
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("#### Market Regime Breakdown (Test Horizon)")
            regime_counts = pd.Series(test_labels).map(REGIME_CONFIG.regime_names).value_counts().reset_index()
            regime_counts.columns = ["Regime", "Bar Count"]
            st.dataframe(regime_counts, hide_index=True, use_container_width=True)

        with col_m2:
            st.markdown("#### Feature Stationarity & Volatility Estimator")
            st.line_chart(test_df[["volatility_20", "parkinson_vol"]].rename(
                columns={"volatility_20": "Rolling 20D Annualized Vol", "parkinson_vol": "Parkinson Extreme Vol"}
            ), height=250)

    with tab_risk:
        st.subheader("Trade Execution Journal & Risk Interventions")
        trades = ppo_res["trades"]
        if trades:
            trade_df = pd.DataFrame(trades)
            # Format trade dataframe
            trade_display = trade_df.copy()
            if "pnl_pct" in trade_display.columns:
                trade_display["pnl_pct"] = (trade_display["pnl_pct"] * 100).map("{:+.2f}%".format)
            if "pnl" in trade_display.columns:
                trade_display["pnl"] = trade_display["pnl"].map("${:+.2f}".format)
            if "entry_price" in trade_display.columns:
                trade_display["entry_price"] = trade_display["entry_price"].map("${:.2f}".format)
            if "exit_price" in trade_display.columns:
                trade_display["exit_price"] = trade_display["exit_price"].map("${:.2f}".format)

            st.dataframe(trade_display, use_container_width=True)
        else:
            st.info("No round-trip trades completed during this evaluation slice.")

        st.subheader("Risk Policy Invariants")
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("Circuit Breaker Limit", f"{risk_cfg.max_drawdown_limit * 100:.1f}%")
        col_r2.metric("Stop-Loss Threshold", f"-{risk_cfg.stop_loss_pct * 100:.1f}%")
        col_r3.metric("Take-Profit Threshold", f"+{risk_cfg.take_profit_pct * 100:.1f}%")

    with tab_architecture:
        st.subheader("Autonomous Quant Architecture Specification")
        st.markdown(r"""
### High-Dimensional State Space Formulation ($S_t \in \mathbb{R}^{30}$)
1. **Market Signals ($\mathbb{R}^{21}$):**
   - Displacements from trend: $\frac{P_t - \text{SMA}_k}{\text{SMA}_k}$ ($k \in \{10, 20, 50, 200\}$), $\text{EMA}_{12}$, $\text{EMA}_{26}$
   - Oscillators: $\text{RSI}_{14}$, $\text{MACD}_{\text{diff}}$, Bollinger $\%B$, Bandwidth
   - Microstructure & Volatility: Normalized ATR ratio, Parkinson Extreme-Value Volatility, 20D Rolling Volatility
   - Momentum & Volume: $\text{ROC}_5$, $\text{ROC}_{10}$, $\text{ROC}_{20}$, Volume-to-SMA ratio, On-Balance Volume change
2. **Market Regime Probabilities ($\mathbb{R}^4$):**
   - Soft probability distribution $[p_{\text{Bull}}, p_{\text{Bear}}, p_{\text{Sideways}}, p_{\text{Crisis}}]$ derived via unsupervised K-Means clustering.
3. **Portfolio Context ($\mathbb{R}^5$):**
   - $\frac{\text{Cash}}{\text{Equity}}$, $\frac{\text{Position Value}}{\text{Equity}}$, $\text{Unrealized PnL} (\%)$, $\text{Current Drawdown} (\%)$, $\sigma_{\text{current}}$.

---

### Risk-Adjusted Reward Architecture
$$R_t = \ln\left(\frac{W_t}{W_{t-1}}\right) - \lambda_{\text{dd}} \cdot \text{Drawdown}_t^2 - \frac{\text{Fee}_t + \text{Slippage}_t}{W_{t-1}} - \mathbb{I}_{[\text{Crisis } \wedge \text{ Long}]} \cdot \gamma_{\text{penalty}}$$
- **Capital Preservation First:** Heavy quadratic penalty on portfolio drawdown discourages high-variance reckless bets.
- **Microstructure Friction Aware:** Directly penalizes execution turnover and bid-ask slippage.
- **Regime Responsive:** Punishes maintaining long inventory during detected high-volatility liquidity shocks.

---

### Execution & Decoupled Risk Engine
- **Decoupled Governance:** PPO proposes directional actions ($\text{Action} \in \{\text{HOLD, BUY, SELL}\}$); the independent `RiskManager` layer calculates volatility-adjusted sizing, inspects trailing stop-loss, and enforces circuit-breaker caps before executing at realistic bid/ask prices with friction.
        """)


if __name__ == "__main__":
    main()
