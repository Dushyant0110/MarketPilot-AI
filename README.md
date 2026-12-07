# Market Pilot: Multi-Market AI Quant Trading Platform

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.0+-green.svg)](https://github.com/DLR-RM/stable-baselines3)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.0+-brightgreen.svg)](https://gymnasium.farama.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-ff4b4b.svg)](https://streamlit.io/)

An autonomous, multi-market quantitative trading platform powered by a **Multi-Model RL + ML Ensemble (`PPO`, `A2C`, `DQN`, `SAC`, `HistGBM`, `RandomForest`)**, **Unsupervised Market Regime Detection (`K-Means`)**, and an **Independent Risk Management Gatekeeper**.

### 🌐 Live Deployments
- **Streamlit Quant Terminal (8 Tabs, Candlesticks, Heatmaps, OrderGlow, Options)**: [https://maarketpilot.streamlit.app](https://maarketpilot.streamlit.app)
- **Standalone FastAPI Web App (Live Signals, Scanner, Arena, Options API)**: [https://marketpilot-ai-4c37.onrender.com](https://marketpilot-ai-4c37.onrender.com)

Supports **Indian Equities (NSE: NIFTY 50, Reliance, TCS, HDFC Bank, Infosys, ICICI Bank, Maruti, SBI)** in `₹ INR`, **US Equities (`SPY`, `AAPL`, `MSFT`, `NVDA`, `TSLA`)** in `$ USD`, and **Crypto (`BTC-USD`, `ETH-USD`)**.

---

## 🏛️ Platform Architecture & Multi-Pipelines

```
               [ Multi-Market Ingestion Pipeline (India NSE ₹ / US $ / Crypto $) ]
                                               │
                                               ▼
               [ Feature & Regime Pipeline (21 Stationary Indicators + K-Means) ]
                   (Strictly fitted on Train split — Zero Data Leakage)
                                               │
                                               ▼
                        [ High-Dimensional State Space: St ∈ ℝ³⁰ ]
                                               │
                 ┌─────────────────────────────┴─────────────────────────────┐
                 ▼                                                           ▼
    [ Deep RL Agents Zoo ]                                     [ Supervised ML Alpha ]
    ├── PPO (Actor-Critic)                                     ├── HistGradientBoosting
    ├── A2C (Advantage Actor-Critic)                           └── RandomForest Classifier
    ├── DQN (Deep Q-Network)
    └── SAC (Soft Actor-Critic via Continuous Wrapper)
                 └─────────────────────────────┬─────────────────────────────┘
                                               ▼
                  [ Validation-Calibrated Ensemble Meta-Agent (Val Split) ]
                                               │ Proposes Action
                                               ▼
                       [ Decoupled Risk Management Gatekeeper ]
                  ├── 15% Max Drawdown Circuit Breaker
                  ├── Volatility-Targeted Position Sizing
                  ├── Trailing Stop-Loss (-5%) & Take-Profit (+12%)
                  └── Regulatory Fees (STT/Brokerage) & Volatility Slippage
                                               │
                                               ▼
                  [ Out-of-Sample Backtester & Neo-Brutalist Dashboard ]
```

---

## 📦 Core Modules

1. **Market Data Engine ([`src/data_loader.py`](src/data_loader.py))**:
   - Multi-market ingestion (`INDIA (NSE)`, `US EQUITIES`, `CRYPTO`) with disk caching and calibrated Heston jump-diffusion fallback.
   - Chronological 70% Train / 15% Validation / 15% Test splitting.
2. **Market Intelligence ([`src/feature_engineering.py`](src/feature_engineering.py) & [`src/regime_detection.py`](src/regime_detection.py))**:
   - 21 stationary indicators (SMA/EMA displacements, RSI-14, MACD, Bollinger %B & Bandwidth, ATR ratio, 20D Vol, Parkinson Extreme-Value Volatility, OBV velocity).
   - Unsupervised K-Means regime clustering (`Bull`, `Bear`, `Sideways`, `High-Volatility Crisis`).
3. **Multi-Model RL & ML Zoo ([`src/model_zoo.py`](src/model_zoo.py))**:
   - **RL Agents**: `PPO`, `A2C`, `DQN`, and `SAC` (via `ContinuousActionWrapper`).
   - **Supervised ML Alpha**: `HistGradientBoostingClassifier` & `RandomForestClassifier`.
   - **Ensemble Meta-Agent**: Validation-calibrated weighted voting combining all RL and ML signals.
4. **Multi-Pipeline Orchestrator ([`src/pipelines.py`](src/pipelines.py))**:
   - Leakage-free preprocessing, multi-model training, validation calibration, multi-model backtesting, and live multi-asset signal scanner.
5. **Decoupled Risk Management ([`src/risk_manager.py`](src/risk_manager.py))**:
   - Independent protective gatekeeper enforcing drawdown circuit breakers, stop-losses, crisis-regime buy suppression, and realistic fee/slippage models.
6. **Neo-Brutalist Interactive Terminal ([`dashboard/app.py`](dashboard/app.py) & [`dashboard/components.py`](dashboard/components.py))**:
   - Multi-market switcher (`🇮🇳 INDIA (NSE)`, `🇺🇸 US EQUITIES`, `₿ CRYPTO`) + custom ticker support.
   - 6 interactive tabs: Executive Terminal (dynamic SAA weights), Multi-Model Arena & Live Trainer, Live Market Scanner, Risk Gatekeeper Simulator, Monte Carlo Stress Test, and Candlestick Microstructure with CSV trade export.
7. **Snowflake Data Cloud Integration ([`snowflake/`](snowflake/README_SNOWFLAKE.md))**:
   - DDL schema setup, bulk connector, Snowpark window pipelines, and native Streamlit in Snowflake terminal.

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest tests/ -v
```

### 3. Train Multi-Model Pipeline (Indian Market or US/Crypto)
```bash
# Train PPO, A2C, DQN, SAC, HistGBM, RandomForest + Ensemble on Indian NIFTY 50:
python train.py --symbol ^NSEI --timesteps 10000

# Or on Reliance Industries / US SPY:
python train.py --symbol RELIANCE.NS --timesteps 10000
python train.py --symbol SPY --timesteps 10000
```

### 4. Evaluate All Models Out-of-Sample
```bash
python evaluate.py --symbol ^NSEI
```

### 5. Launch Neo-Brutalist Interactive Web Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 🌐 Free Internet Deployment (Zero Cost)

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for complete step-by-step guides to deploy live on the internet for free via:
- **Streamlit Community Cloud** (Free public URL from GitHub in ~2 minutes)
- **Hugging Face Spaces** (Free 16 GB RAM Docker deployment via [`Dockerfile`](Dockerfile))
- **Snowflake Free Trial** (30-day \$400 free credit native Snowsight hosting)
- maarketpilot.streamlit.app
- 
