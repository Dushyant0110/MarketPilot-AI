"""CLI Multi-Model Out-of-Sample Evaluation & Benchmark Orchestrator
Evaluates PPO, A2C, DQN, SAC, HistGBM, RandomForest, and Ensemble Meta-Agent
on strictly unseen test data for US, Indian (NSE/NIFTY), or Crypto markets.
"""
import sys
import argparse
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import RISK_CONFIG, MODELS_DIR, ARTIFACTS_DIR, get_market_metadata
from src.pipelines import (
    prepare_market_pipeline,
    load_or_bootstrap_models,
    evaluate_multi_model_pipeline,
)


def run_evaluation(symbol: str = "SPY", start_date: str = "2019-01-01", end_date: str = "2024-06-30"):
    meta = get_market_metadata(symbol)
    print("=" * 80)
    print(f"[EVAL] MULTI-MODEL OUT-OF-SAMPLE BENCHMARK: {symbol} ({meta['market']})")
    print("=" * 80)

    pipeline_data = prepare_market_pipeline(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        save_artifacts=False,
        models_dir=MODELS_DIR,
    )
    test_df = pipeline_data["test_df"]
    print(f"\n[1/3] Unseen Test Horizon: {test_df.index[0].strftime('%Y-%m-%d')} to {test_df.index[-1].strftime('%Y-%m-%d')} ({len(test_df)} bars)")

    risk_cfg = RISK_CONFIG
    risk_cfg.transaction_fee_pct = meta["default_fee_bps"] / 10_000.0
    risk_cfg.slippage_pct = meta["default_slippage_bps"] / 10_000.0

    print("\n[2/3] Loading Multi-Model Zoo & Ensemble Meta-Agent...")
    models = load_or_bootstrap_models(pipeline_data, risk_config=risk_cfg, models_dir=MODELS_DIR)

    print(f"\n[3/3] Benchmarking {len(models)} AI models vs Buy & Hold and SMA Crossover...")
    results = evaluate_multi_model_pipeline(pipeline_data, models, risk_config=risk_cfg)
    comparison_table = results["comparison_table"]

    print("\n" + "=" * 80)
    print("MULTI-MODEL STRATEGY SCORECARD (OUT-OF-SAMPLE TEST SET)")
    print("=" * 80)
    print(comparison_table.to_string(index=False))

    sanitized = symbol.replace("/", "_").replace("^", "")
    report_file = ARTIFACTS_DIR / f"backtest_report_{sanitized}.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(f"# Multi-Model Evaluation Report: {symbol} ({meta['market']})\n\n")
        f.write(f"**Test Period:** {test_df.index[0].strftime('%Y-%m-%d')} to {test_df.index[-1].strftime('%Y-%m-%d')} ({len(test_df)} bars)\n\n")
        f.write("## Comparative Multi-Model Metrics\n\n")
        headers = list(comparison_table.columns)
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for _, row in comparison_table.iterrows():
            f.write("| " + " | ".join([str(row[h]) for h in headers]) + " |\n")
        f.write("\n## Risk Governance Summary\n")
        f.write(f"- Market Currency: {meta['currency_code']} ({meta['currency']})\n")
        f.write(f"- Circuit Breaker Limit: {risk_cfg.max_drawdown_limit * 100:.1f}%\n")
        f.write(f"- Stop-Loss: -{risk_cfg.stop_loss_pct * 100:.1f}%\n")
        f.write(f"- Broker + Regulatory Fee: {meta['default_fee_bps']:.1f} bps\n")
        f.write(f"- Base Slippage: {meta['default_slippage_bps']:.1f} bps\n")

    print(f"\nSaved Markdown Report to: {report_file}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Multi-Model AI Quant Trading Agents")
    parser.add_argument("--symbol", type=str, default="SPY", help="Ticker symbol (e.g. SPY, ^NSEI, RELIANCE.NS)")
    parser.add_argument("--start", type=str, default="2019-01-01", help="Start date")
    parser.add_argument("--end", type=str, default="2024-06-30", help="End date")
    args = parser.parse_args()

    run_evaluation(symbol=args.symbol, start_date=args.start, end_date=args.end)
