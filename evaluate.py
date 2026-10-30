"""CLI Out-of-Sample Evaluation & Benchmark Orchestrator
Loads fitted scaler, regime model, and trained PPO weights to evaluate performance
on unseen chronological test data against Buy & Hold and Moving Average benchmarks.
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
    MODELS_DIR, ARTIFACTS_DIR
)
from src.data_loader import MarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.regime_detection import MarketRegimeDetector
from src.trading_environment import TradingEnvironment
from src.ppo_trainer import PPOTrainer
from src.backtester import BacktestEngine


def run_evaluation(symbol: str = "SPY", start_date: str = "2019-01-01", end_date: str = "2024-06-30"):
    print("=" * 70)
    print(f"[EVAL] INITIATING OUT-OF-SAMPLE BENCHMARK EVALUATION: {symbol}")
    print("=" * 70)

    # 1. Load Data & Generate Features
    loader = MarketDataLoader()
    raw_df = loader.fetch_data(symbol=symbol, start_date=start_date, end_date=end_date)
    fe = FeatureEngineer()
    featured_df = fe.compute_features(raw_df)

    # 2. Extract strictly unseen chronological test partition
    _, _, test_df = loader.train_val_test_split(featured_df)
    print(f"\n[1/3] Unseen Out-of-Sample Test Window:")
    print(f"      Start: {test_df.index[0].strftime('%Y-%m-%d')} | End: {test_df.index[-1].strftime('%Y-%m-%d')} ({len(test_df)} bars)")

    # 3. Load pre-fitted preprocessors and agent model
    print("\n[2/3] Loading Model Weights & Preprocessors...")
    regime_detector = MarketRegimeDetector()
    test_scaled = fe.transform_features(test_df)
    test_labels, test_probs = regime_detector.predict(test_df)

    test_env = TradingEnvironment(
        df=test_df,
        scaled_features=test_scaled,
        regime_labels=test_labels,
        regime_probs=test_probs,
        risk_config=RISK_CONFIG,
    )

    ppo_trainer = PPOTrainer()
    model = ppo_trainer.load(model_path=MODELS_DIR / "ppo_agent.zip", env=test_env)

    # 4. Comparative Evaluation
    print("\n[3/3] Running Comparative Backtest Simulation...")
    backtester = BacktestEngine(risk_config=RISK_CONFIG)
    results = backtester.compare_strategies(test_env, model, test_df)

    print("\n" + "=" * 70)
    print("STRATEGY PERFORMANCE SCORECARD (OUT-OF-SAMPLE TEST SET)")
    print("=" * 70)
    comparison_table = results["comparison_table"]
    print(comparison_table.to_string(index=False))

    # Save artifact report
    report_file = ARTIFACTS_DIR / f"backtest_report_{symbol}.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(f"# Strategy Evaluation Report: {symbol}\n\n")
        f.write(f"**Period:** {test_df.index[0].strftime('%Y-%m-%d')} to {test_df.index[-1].strftime('%Y-%m-%d')}\n\n")
        f.write("## Comparative Metrics\n\n")
        
        # Format markdown table without requiring tabulate
        headers = list(comparison_table.columns)
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for _, row in comparison_table.iterrows():
            f.write("| " + " | ".join([str(row[h]) for h in headers]) + " |\n")

        f.write("\n## Risk Governance Summary\n")
        f.write(f"- Circuit Breaker Limit: {RISK_CONFIG.max_drawdown_limit * 100:.1f}%\n")
        f.write(f"- Stop-Loss: -{RISK_CONFIG.stop_loss_pct * 100:.1f}%\n")
        f.write(f"- Broker Fee: {RISK_CONFIG.transaction_fee_pct * 10_000:.1f} bps\n")
        f.write(f"- Base Slippage: {RISK_CONFIG.slippage_pct * 10_000:.1f} bps\n")

    print(f"\nSaved Markdown Report to: {report_file}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AI Quant Trading PPO Agent")
    parser.add_argument("--symbol", type=str, default="SPY", help="Ticker symbol")
    parser.add_argument("--start", type=str, default="2019-01-01", help="Start date")
    parser.add_argument("--end", type=str, default="2024-06-30", help="End date")
    args = parser.parse_args()

    run_evaluation(symbol=args.symbol, start_date=args.start, end_date=args.end)
