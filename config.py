"""Configuration settings for AI Quant Trading Platform.
Centralizes multi-market universes (US, India NSE/BSE, Crypto), multi-model RL/ML
hyperparameters, risk parameters, and file paths.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any

# Base Directory Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DASHBOARD_DIR = BASE_DIR / "dashboard"

# Ensure runtime directories exist
for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, ARTIFACTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)


# Multi-Market Asset Universes
MARKET_UNIVERSES: Dict[str, List[str]] = {
    "INDIA (NSE)": [
        "^NSEI",           # NIFTY 50 Index
        "^NSEBANK",        # NIFTY Bank Index
        "RELIANCE.NS",     # Reliance Industries
        "TCS.NS",          # Tata Consultancy Services
        "HDFCBANK.NS",     # HDFC Bank
        "INFY.NS",         # Infosys
        "ICICIBANK.NS",    # ICICI Bank
        "SBIN.NS",         # State Bank of India
        "MARUTI.NS",       # Maruti Suzuki India
        "BHARTIARTL.NS",   # Bharti Airtel
        "ITC.NS",          # ITC Ltd
        "LT.NS",           # Larsen & Toubro
        "SUNPHARMA.NS",    # Sun Pharmaceutical
    ],
    "US EQUITIES": [
        "SPY",
        "AAPL",
        "MSFT",
        "NVDA",
        "TSLA",
    ],
    "CRYPTO": [
        "BTC-USD",
        "ETH-USD",
    ],
}

INDIAN_STOCK_NAMES: Dict[str, Dict[str, str]] = {
    "^NSEI": {"name": "NIFTY 50 Index", "sector": "Broad Benchmark"},
    "^NSEBANK": {"name": "NIFTY Bank Index", "sector": "Banking & Finance"},
    "RELIANCE.NS": {"name": "Reliance Industries", "sector": "Energy & Telecom"},
    "TCS.NS": {"name": "Tata Consultancy", "sector": "IT Services"},
    "HDFCBANK.NS": {"name": "HDFC Bank Ltd", "sector": "Private Banking"},
    "INFY.NS": {"name": "Infosys Ltd", "sector": "IT Services"},
    "ICICIBANK.NS": {"name": "ICICI Bank Ltd", "sector": "Private Banking"},
    "SBIN.NS": {"name": "State Bank of India", "sector": "PSU Banking"},
    "MARUTI.NS": {"name": "Maruti Suzuki India", "sector": "Automobiles"},
    "BHARTIARTL.NS": {"name": "Bharti Airtel Ltd", "sector": "Telecom"},
    "ITC.NS": {"name": "ITC Limited", "sector": "FMCG & Diversified"},
    "LT.NS": {"name": "Larsen & Toubro", "sector": "Infrastructure"},
    "SUNPHARMA.NS": {"name": "Sun Pharma Ind.", "sector": "Pharmaceuticals"},
}


def get_market_metadata(symbol: str) -> Dict[str, Any]:
    """Returns market region, currency symbol, regulatory friction preset, and benchmark for a ticker."""
    sym_upper = symbol.upper()
    if sym_upper.endswith(".NS") or sym_upper.endswith(".BO") or sym_upper.startswith("^NSE") or sym_upper.startswith("^BSESN"):
        return {
            "market": "INDIA (NSE)",
            "currency": "₹",
            "currency_code": "INR",
            "benchmark": "^NSEI",
            "benchmark_name": "NIFTY 50 / India 10Y G-Sec",
            "default_fee_bps": 12.0,     # Brokerage + STT + SEBI + Exchange + Stamp Duty
            "default_slippage_bps": 6.0,
            "initial_cash": 1_000_000.0, # ₹10 Lakhs default institutional/HNI baseline
        }
    if "-USD" in sym_upper:
        return {
            "market": "CRYPTO",
            "currency": "$",
            "currency_code": "USD",
            "benchmark": "BTC-USD",
            "benchmark_name": "BTC / Global Crypto Basket",
            "default_fee_bps": 10.0,
            "default_slippage_bps": 8.0,
            "initial_cash": 100_000.0,
        }
    return {
        "market": "US EQUITIES",
        "currency": "$",
        "currency_code": "USD",
        "benchmark": "SPY",
        "benchmark_name": "S&P 500 (60%) / Bloomberg Agg (40%)",
        "default_fee_bps": 10.0,
        "default_slippage_bps": 5.0,
        "initial_cash": 100_000.0,
    }


@dataclass
class MarketDataConfig:
    default_symbols: List[str] = field(default_factory=lambda: [
        "SPY", "AAPL", "MSFT", "NVDA", "TSLA",
        "^NSEI", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "MARUTI.NS",
        "BTC-USD", "ETH-USD",
    ])
    default_asset: str = "SPY"
    start_date: str = "2019-01-01"
    end_date: str = "2024-06-30"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    synthetic_samples: int = 1500


@dataclass
class FeatureConfig:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    sma_periods: List[int] = field(default_factory=lambda: [10, 20, 50, 200])
    ema_periods: List[int] = field(default_factory=lambda: [12, 26])
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    atr_period: int = 14
    volatility_window: int = 20
    momentum_periods: List[int] = field(default_factory=lambda: [5, 10, 20])


@dataclass
class RegimeConfig:
    n_regimes: int = 4
    random_state: int = 42
    regime_names: Dict[int, str] = field(default_factory=lambda: {
        0: "Bull Trend (Low Vol)",
        1: "Bear Trend (Moderate Vol)",
        2: "Range-Bound / Sideways",
        3: "High-Volatility Crisis"
    })
    feature_columns: List[str] = field(default_factory=lambda: [
        "returns", "volatility_20", "rsi_14", "macd_diff", "atr_ratio"
    ])


@dataclass
class RiskConfig:
    initial_cash: float = 100_000.0
    max_drawdown_limit: float = 0.15      # 15% Max Drawdown Circuit Breaker
    max_position_size: float = 0.40       # Max 40% capital per trade
    max_portfolio_exposure: float = 0.90  # Keep 10% cash reserve minimum
    stop_loss_pct: float = 0.05           # 5% Trailing / Dynamic stop-loss
    take_profit_pct: float = 0.12         # 12% Optional take profit target
    transaction_fee_pct: float = 0.0010   # 0.10% (10 bps) broker fee
    slippage_pct: float = 0.0005          # 0.05% (5 bps) base execution slippage
    use_volatility_sizing: bool = True    # Downsize position when market volatility spikes


@dataclass
class EnvironmentConfig:
    window_size: int = 10
    step_penalty: float = 0.0001
    drawdown_penalty_weight: float = 2.0
    sharpe_reward_weight: float = 1.0
    action_space_type: str = "discrete"   # 0: HOLD, 1: BUY, 2: SELL


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    total_timesteps: int = 20_000
    seed: int = 42


@dataclass
class MultiModelConfig:
    """Hyperparameters for A2C, DQN, SAC, and Supervised ML Alpha Predictors."""
    a2c_learning_rate: float = 5e-4
    a2c_n_steps: int = 5
    dqn_learning_rate: float = 1e-4
    dqn_buffer_size: int = 25_000
    dqn_exploration_fraction: float = 0.25
    sac_learning_rate: float = 3e-4
    sac_buffer_size: int = 25_000
    ml_target_horizon: int = 5
    ml_buy_threshold: float = 0.0060      # +60 bps 5-day swing return threshold
    ml_sell_threshold: float = -0.0060    # -60 bps 5-day swing return threshold
    seed: int = 42


# Default Global Config Instances
DATA_CONFIG = MarketDataConfig()
FEATURE_CONFIG = FeatureConfig()
REGIME_CONFIG = RegimeConfig()
RISK_CONFIG = RiskConfig()
ENV_CONFIG = EnvironmentConfig()
PPO_CONFIG = PPOConfig()
MULTI_MODEL_CONFIG = MultiModelConfig()
