"""CLI Training Orchestrator
Executes data ingestion, leakage-free feature fitting, regime discovery,
and PPO policy optimization across historical market state transitions.
"""
import sys
import argparse
from pathlib import Path
import pandas as pd

# Guarantee UTF-8 console output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import (
    DATA_CONFIG, FEATURE_CONFIG, REGIME_CONFIG, RISK_CONFIG,
    PPO_CONFIG, MODELS_DIR, ARTIFACTS_DIR
)
from src.data_loader import MarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.regime_detection import MarketRegimeDetector
from src.trading_environment import TradingEnvironment
from src.ppo_trainer import PPOTrainer


def run_training_pipeline(
    symbol: str = "SPY",
    timesteps: int = 30_000,
    start_date: str = "2019-01-01",
    end_date: str = "2024-06-30",
):
    print("=" * 65)
    print(f"[START] INITIATING AI QUANT TRADING TRAINING PIPELINE: {symbol}")
    print("=" * 65)

    # 1. Ingest Data
    print(f"\n[1/5] Ingesting Market Data for {symbol} ({start_date} to {end_date})...")
    loader = MarketDataLoader()
    raw_df = loader.fetch_data(symbol=symbol, start_date=start_date, end_date=end_date)
    print(f"      Loaded {len(raw_df)} bars.")

    # 2. Feature Engineering
    print("\n[2/5] Calculating 20+ Microstructure & Technical Indicators...")
    fe = FeatureEngineer()
    featured_df = fe.compute_features(raw_df)
    print(f"      Calculated indicators across {len(featured_df)} clean timestamps.")

    # 3. Chronological Train / Val / Test Partitioning
    print("\n[3/5] Partitioning Chronological Sets (70% Train, 15% Val, 15% Test)...")
    train_df, val_df, test_df = loader.train_val_test_split(featured_df)
    print(f"      Train Set: {len(train_df)} bars ({train_df.index[0].strftime('%Y-%m-%d')} to {train_df.index[-1].strftime('%Y-%m-%d')})")
    print(f"      Val Set:   {len(val_df)} bars ({val_df.index[0].strftime('%Y-%m-%d')} to {val_df.index[-1].strftime('%Y-%m-%d')})")
    print(f"      Test Set:  {len(test_df)} bars ({test_df.index[0].strftime('%Y-%m-%d')} to {test_df.index[-1].strftime('%Y-%m-%d')})")

    # Guard Against Data Leakage: Fit Scaler strictly on train_df
    print("      Fitting RobustScaler strictly on train data to prevent data leakage...")
    fe.fit_scaler(train_df)

    # 4. Market Regime Detection via Unsupervised Clustering
    print("\n[4/5] Discovering Market Regimes (Bull, Bear, Sideways, Crisis) via K-Means...")
    regime_detector = MarketRegimeDetector()
    regime_detector.fit(train_df)
    
    train_scaled = fe.transform_features(train_df)
    train_labels, train_probs = regime_detector.predict(train_df)
    
    val_scaled = fe.transform_features(val_df)
    val_labels, val_probs = regime_detector.predict(val_df)

    # 5. Gymnasium Environment & PPO Agent Training
    print(f"\n[5/5] Training PPO Policy Network ({timesteps} timesteps)...")
    train_env = TradingEnvironment(
        df=train_df,
        scaled_features=train_scaled,
        regime_labels=train_labels,
        regime_probs=train_probs,
        risk_config=RISK_CONFIG,
    )

    ppo_trainer = PPOTrainer()
    ppo_trainer.create_model(train_env)
    ppo_trainer.train(train_env, total_timesteps=timesteps)

    print("\n" + "=" * 65)
    print(f"[SUCCESS] TRAINING COMPLETE. Model and state artifacts saved in {MODELS_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AI Quant Trading PPO Agent")
    parser.add_argument("--symbol", type=str, default="SPY", help="Ticker symbol (e.g. SPY, AAPL, BTC-USD)")
    parser.add_argument("--timesteps", type=int, default=30_000, help="Training timesteps")
    parser.add_argument("--start", type=str, default="2019-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-06-30", help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    run_training_pipeline(symbol=args.symbol, timesteps=args.timesteps, start_date=args.start, end_date=args.end)
