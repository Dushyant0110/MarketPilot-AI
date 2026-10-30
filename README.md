# Market Pilot: Institutional AI Quant Trading Platform

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.0+-green.svg)](https://github.com/DLR-RM/stable-baselines3)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.0+-brightgreen.svg)](https://gymnasium.farama.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-ff4b4b.svg)](https://streamlit.io/)

An autonomous, institutional-grade quantitative trading platform powered by **Deep Reinforcement Learning (PPO)**, **Unsupervised Market Regime Detection (K-Means)**, and an **Independent Risk Management Engine**.

Designed to replace emotional psychological biases and brittle static rules with self-optimizing mathematical policy networks that preserve capital during high-volatility liquidity shocks while capturing upside trends.

---

## 🏛️ Platform Architecture

```
                                  [ Historical / Live Market Data ]
                                       (Equities & Cryptocurrencies)
                                                    │
                                                    ▼
                                      [ Module 1: Data Engine ]
                                  (Cleaning, Missing Values, Outliers)
                                                    │
                                                    ▼
                                  [ Module 2: Market Intelligence ]
                         ┌──────────────────────────┴──────────────────────────┐
                         ▼                                                     ▼
              [ Feature Engineering ]                               [ Regime Detection ]
        (20+ Technical & Volatility Features)                     (K-Means: Bull/Bear/Sideways/Crisis)
                         └──────────────────────────┬──────────────────────────┘
                                                    │
                                                    ▼
                                        [ High-Dimensional State ]
                                          (St ∈ ℝ³⁰ Observation)
                                                    │
                                                    ▼
                                       [ Module 3: PPO Agent ]
                                      (Policy Network: MLP π, V)
                                                    │ Proposes Action
                                                    ▼
                                    [ Module 4: Risk Manager Layer ]
                                   (Independent Protection Gatekeeper)
                                    ├── Max Drawdown Circuit Breaker
                                    ├── Volatility-Targeted Position Sizing
                                    ├── Trailing Stop-Loss & Take-Profit
                                    └── Broker Fees & Slippage Friction
                                                    │
                                                    ▼ Validated Execution
                                    [ Trading Simulator / Execution ]
                                                    │
                                                    ▼
                                       [ Risk-Adjusted Reward ]
                                                    │
                                                    ▼
                                      [ Module 5: Backtester ]
                                  (PPO vs Buy & Hold vs SMA Crossover)
                                                    │
                                                    ▼
                                     [ Module 6: Trading Dashboard ]
                                    (Interactive Visual Analytics)
```

---

## 📦 Key Modules

### Module 1 — Market Data Engine (`src/data_loader.py`)
- **Multi-Asset Universe:** Historical and live ingestion for US Equities (`SPY`, `AAPL`, `MSFT`, `NVDA`, `TSLA`) and Cryptocurrencies (`BTC-USD`, `ETH-USD`).
- **Resilient Fallback:** Mathematically calibrated stochastic volatility jump-diffusion generator if offline or rate-limited.
- **Zero Data Leakage:** Strict chronological chronological partitioning (70% Train, 15% Validation, 15% Test). Scalers and regime models are fitted strictly on historical training data.

### Module 2 — Market Intelligence (`src/feature_engineering.py` & `src/regime_detection.py`)
- **20+ Stationarity Indicators:**
  - Trend: SMA Normalized Displacements (`10`, `20`, `50`, `200`), EMA (`12`, `26`).
  - Momentum: RSI (`14`), MACD Line, Signal & Histogram, ROC (`5`, `10`, `20`).
  - Volatility: Bollinger Bands, %B, Bandwidth, Normalized ATR ratio, 20-day Rolling Volatility, and Parkinson Extreme-Value Volatility:
    $$\sigma_{\text{Parkinson}} = \sqrt{\frac{1}{4 \ln 2 \cdot N} \sum_{i=1}^N \left(\ln \frac{\text{High}_i}{\text{Low}_i}\right)^2} \times \sqrt{252}$$
  - Volume Microstructure: Volume-to-SMA ratio, On-Balance Volume (OBV) velocity.
- **Unsupervised Regime Discovery:** K-Means clustering classifies real-time states into:
  - `0`: Bull Trend (Low Volatility)
  - `1`: Bear Trend (Elevated Volatility)
  - `2`: Range-Bound / Sideways
  - `3`: High-Volatility Liquidity Crisis

### Module 3 — PPO Trading Agent (`src/trading_environment.py` & `src/ppo_trainer.py`)
- **Gymnasium Environment:** Observes high-dimensional state space $S_t \in \mathbb{R}^{30}$ comprising 21 normalized technical features, 4 regime soft probabilities, and 5 dynamic portfolio variables (Cash ratio, Position ratio, Unrealized PnL %, Drawdown %, Volatility).
- **Action Space:** Discrete actions (`0`: HOLD, `1`: BUY, `2`: SELL).
- **Risk-Adjusted Reward:**
  $$R_t = \ln\left(\frac{W_t}{W_{t-1}}\right) - \lambda_{\text{dd}} \cdot (\text{Drawdown}_t)^2 - \frac{\text{Fee}_t + \text{Slippage}_t}{W_{t-1}} - \mathbb{I}_{[\text{Crisis } \wedge \text{ Long}]} \cdot \gamma$$

### Module 4 — Independent Risk Management Engine (`src/risk_manager.py`)
- **Decoupled Governance:** The PPO agent suggests directional actions; the `RiskManager` strictly validates and modifies orders before execution.
- **Circuit Breaker:** Automatic liquidation or buy halt when drawdown reaches the `15%` threshold.
- **Volatility Sizing:** Dynamically scales exposure inversely with market volatility:
  $$\text{Allocation}_{\text{target}} = \text{Allocation}_{\text{base}} \times \min\left(1.0, \frac{\sigma_{\text{target}}}{\max(\sigma_{\text{current}}, 0.05)}\right)$$
- **Stop-Loss / Take-Profit:** Hard boundaries (e.g. -5% stop, +12% take-profit).
- **Execution Friction:** Realistic brokerage commissions (10 bps) and volatility-adjusted slippage.

### Module 5 — Backtesting & Benchmarking Engine (`src/backtester.py` & `src/performance_metrics.py`)
- Comparative triple-strategy evaluation on unseen test data:
  1. **PPO Agent** (DRL + Risk Manager)
  2. **Buy & Hold** (Day 1 full deployment benchmark)
  3. **Moving Average Crossover** (Dual SMA 20/50 trend-following)
- Computes Sharpe Ratio, Sortino Ratio, Calmar Ratio, Maximum Drawdown, Value at Risk (VaR 95%), Win Rate, Profit Factor, and trade analytics.

### Module 6 — Interactive Trading Dashboard (`dashboard/app.py` & `dashboard/components.py`)
- **Streamlit & Plotly Visualizations:**
  - Interactive Candlestick charts with trade entry/exit markers.
  - Multi-strategy equity curves and underwater drawdown comparisons.
  - Market regime allocation donut chart and volatility timelines.
  - Completed trade execution journals and risk audit event viewers.
  - Real-time parameter sliders (Circuit breaker, stop-loss, position sizing, broker commissions).

---

## 📁 Repository Structure

```
Market_pilot/
│
├── data/
│   ├── raw/                       # Cached raw OHLCV datasets
│   └── processed/                 # Preprocessed stationary feature sets
│
├── models/
│   ├── ppo_agent.zip              # Trained PPO neural network weights
│   ├── scaler.pkl                 # RobustScaler fitted on training partition
│   └── regime_model.pkl           # K-Means regime model fitted on training partition
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Ingestion, cleaning, offline generator, train/val/test
│   ├── feature_engineering.py     # 20+ Stationarity indicators & RobustScaler
│   ├── regime_detection.py        # Unsupervised K-Means clustering
│   ├── trading_environment.py     # Custom Gymnasium environment with 30D state space
│   ├── ppo_trainer.py             # PPO agent orchestration with Stable-Baselines3
│   ├── risk_manager.py            # Decoupled risk gatekeeper & execution friction
│   ├── backtester.py              # Comparative triple-strategy backtest runner
│   └── performance_metrics.py     # Sharpe, Sortino, Calmar, Drawdown, VaR, CVaR
│
├── dashboard/
│   ├── __init__.py
│   ├── app.py                     # Streamlit multi-tab quantitative dashboard
│   └── components.py              # Reusable Plotly charting components
│
├── notebooks/
│   └── experimentation.ipynb      # Strategy research & exploratory analysis notebook
│
├── tests/
│   ├── __init__.py
│   ├── test_environment.py        # Gymnasium environment unit tests
│   └── test_risk_manager.py       # Risk management & circuit breaker tests
│
├── artifacts/                     # Evaluation markdown reports & logs
├── requirements.txt               # Locked dependencies
├── config.py                      # Global hyperparameters & settings
├── train.py                       # CLI training pipeline script
├── evaluate.py                    # CLI out-of-sample evaluation script
├── README.md                      # Documentation
└── .gitignore
```

---

## 🚀 Quickstart Guide

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/Market_pilot.git
cd Market_pilot
pip install -r requirements.txt
```

### 2. Run Automated Unit Tests
```bash
pytest tests/
```

### 3. Train the PPO Policy Network
Train the agent on historical data with leakage-free feature scaling and regime detection:
```bash
python train.py --symbol SPY --timesteps 20000
```
*(Options: `--symbol AAPL`, `--symbol BTC-USD`, `--timesteps 50000`)*

### 4. Evaluate Out-of-Sample Performance
Run backtesting on strictly unseen test data against benchmarks:
```bash
python evaluate.py --symbol SPY
```

### 5. Launch Interactive Trading Dashboard
Start the Streamlit application:
```bash
streamlit run dashboard/app.py
```
Open your browser at `http://localhost:8501` to interact with:
- Asset universe selection (`SPY`, `AAPL`, `MSFT`, `NVDA`, `BTC-USD`, `ETH-USD`)
- Risk parameters and circuit breaker threshold adjustments
- Visual candlestick charting with trade markers
- Comparative equity and drawdown curves

---

## 🛡️ Risk Policy Guarantee

The system strictly enforces the principle of **capital preservation first**:
1. **Never bypasses risk constraints:** If an agent attempts to buy during a high-volatility crash or after breaching drawdown limits, the `RiskManager` intercepts the request and forces cash preservation.
2. **Prevents lookahead bias:** Feature scalers and regime clusters are fitted **strictly** on the training set. The test horizon remains completely unseen until evaluation.
