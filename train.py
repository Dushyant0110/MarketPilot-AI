"""CLI Multi-Model & Multi-Market Training Orchestrator
Executes leakage-free ingestion, feature scaling, K-Means regime clustering,
multi-model training (PPO, A2C, DQN, SAC, HistGBM, RandomForest), and validation-set
ensemble calibration across US, Indian (NSE/NIFTY), and Crypto markets.
"""
import sys
import argparse
from typing import List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import MARKET_UNIVERSES, RISK_CONFIG, MODELS_DIR, get_market_metadata
from src.pipelines import prepare_market_pipeline, train_multi_model_pipeline


def run_training_pipeline(
    symbol: str = "SPY",
    models: List[str] = None,
    timesteps: int = 12_000,
    start_date: str = "2019-01-01",
    end_date: str = "2024-06-30",
):
    selected_models = models or ["ppo", "a2c", "dqn", "sac", "hist_gbm", "random_forest"]
    meta = get_market_metadata(symbol)

    print("=" * 70)
    print(f"[START] MARKET PILOT MULTI-MODEL PIPELINE | {symbol} ({meta['market']})")
    print(f"        Models: {', '.join(m.upper() for m in selected_models)} + ENSEMBLE")
    print("=" * 70)

    print(f"\n[1/3] Ingesting & engineering features (Zero Data Leakage)...")
    pipeline_data = prepare_market_pipeline(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        save_artifacts=True,
        models_dir=MODELS_DIR,
    )
    print(f"      Train: {len(pipeline_data['train_df'])} | Val: {len(pipeline_data['val_df'])} | Test: {len(pipeline_data['test_df'])} bars")

    print(f"\n[2/3] Training {len(selected_models)} RL & Supervised ML models...")
    risk_cfg = RISK_CONFIG
    risk_cfg.transaction_fee_pct = meta["default_fee_bps"] / 10_000.0
    risk_cfg.slippage_pct = meta["default_slippage_bps"] / 10_000.0

    train_out = train_multi_model_pipeline(
        pipeline_data=pipeline_data,
        models_to_train=selected_models,
        timesteps=timesteps,
        risk_config=risk_cfg,
        models_dir=MODELS_DIR,
    )

    print("\n[3/3] Validation-Calibrated Ensemble Weights (unseen by training):")
    for m_name, w in train_out["val_weights"].items():
        print(f"      - {m_name:<15s} : weight = {w:.4f}")

    print("\n" + "=" * 70)
    print(f"[SUCCESS] All models & preprocessors saved in {MODELS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-Model AI Quant Agents")
    parser.add_argument("--symbol", type=str, default="SPY", help="Ticker (e.g. SPY, ^NSEI, RELIANCE.NS, BTC-USD)")
    parser.add_argument("--models", nargs="+", default=["ppo", "a2c", "dqn", "sac", "hist_gbm", "random_forest"], help="Models to train")
    parser.add_argument("--timesteps", type=int, default=12_000, help="RL training timesteps per model")
    parser.add_argument("--start", type=str, default="2019-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-06-30", help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    run_training_pipeline(
        symbol=args.symbol,
        models=args.models,
        timesteps=args.timesteps,
        start_date=args.start,
        end_date=args.end,
    )
