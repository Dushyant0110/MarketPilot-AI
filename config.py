"""Configuration settings for AI Quant Trading Platform.
Centralizes hyperparameters, asset universe, risk parameters, and file paths.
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

@dataclass
class MarketDataConfig:
    default_symbols: List[str] = field(default_factory=lambda: [
        "SPY", "AAPL", "MSFT", "NVDA", "BTC-USD", "ETH-USD"
    ])
    default_asset: str = "SPY"
    start_date: str = "2019-01-01"
    end_date: str = "2024-06-30"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    synthetic_samples: int = 1500  # Fallback realistic generator if offline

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
    window_size: int = 10                 # Observation historical window
    step_penalty: float = 0.0001          # Slight penalty for idle capital / inactivity
    drawdown_penalty_weight: float = 2.0  # Penalty multiplier on portfolio drawdown
    sharpe_reward_weight: float = 1.0     # Multiplier for differential risk-adjusted return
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
    total_timesteps: int = 50_000
    seed: int = 42

# Default Global Config Instances
DATA_CONFIG = MarketDataConfig()
FEATURE_CONFIG = FeatureConfig()
REGIME_CONFIG = RegimeConfig()
RISK_CONFIG = RiskConfig()
ENV_CONFIG = EnvironmentConfig()
PPO_CONFIG = PPOConfig()
