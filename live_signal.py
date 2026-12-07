"""Live Market Signal Generator (BUY / SELL / HOLD)
Fetches the latest live market data via yfinance, computes 21 stationary features
and K-Means market regimes, runs the Multi-Model Ensemble (or chosen model),
and validates the final order through the Risk Management Gatekeeper.
"""
import sys
import argparse
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import MARKET_UNIVERSES, REGIME_CONFIG, RISK_CONFIG, MODELS_DIR, get_market_metadata
from src.data_loader import MarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.regime_detection import MarketRegimeDetector
from src.risk_manager import RiskManager
from src.pipelines import prepare_market_pipeline, load_or_bootstrap_models


SIGNAL_MAP = {0: "HOLD", 1: "BUY", 2: "SELL"}


def fetch_live_ohlcv(symbol: str, interval: str = "1d", lookback_days: int = 730) -> pd.DataFrame:
    """Fetches fresh live OHLCV bars up to the current timestamp via yfinance."""
    end_dt = datetime.now() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=lookback_days)
    df = yf.download(symbol, start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"), interval=interval, progress=False)
    if df is None or df.empty:
        # Fallback to loader if offline
        return MarketDataLoader().fetch_data(symbol=symbol)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def get_live_signal(
    symbol: str = "^NSEI",
    model_name: str = "ENSEMBLE",
    interval: str = "1d",
    cash: Optional[float] = None,
    shares_held: float = 0.0,
) -> dict:
    """Computes live BUY / SELL / HOLD signal and Risk Gatekeeper execution plan."""
    meta = get_market_metadata(symbol)
    curr = meta["currency"]
    avail_cash = cash if cash is not None else meta["initial_cash"]

    raw_df = fetch_live_ohlcv(symbol, interval=interval)
    fe = FeatureEngineer()
    featured_df = fe.compute_features(raw_df)

    loader = MarketDataLoader()
    train_df, val_df, test_df = loader.train_val_test_split(featured_df)
    fe.fit_scaler(train_df, save_path=MODELS_DIR / "_live_scaler.pkl")

    reg = MarketRegimeDetector()
    reg.fit(train_df, save_path=MODELS_DIR / "_live_regime.pkl")

    scaled_all = fe.transform_features(featured_df)
    labels_all, probs_all = reg.predict(featured_df)

    # Prepare pipeline dict for loading/bootstrapping models
    pipeline_data = {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_scaled": fe.transform_features(train_df),
        "train_labels": reg.predict(train_df)[0],
        "train_probs": reg.predict(train_df)[1],
        "val_scaled": fe.transform_features(val_df),
        "val_labels": reg.predict(val_df)[0],
        "val_probs": reg.predict(val_df)[1],
        "test_scaled": fe.transform_features(test_df),
        "test_labels": reg.predict(test_df)[0],
        "test_probs": reg.predict(test_df)[1],
    }

    risk_cfg = RISK_CONFIG
    risk_cfg.initial_cash = avail_cash
    risk_cfg.transaction_fee_pct = meta["default_fee_bps"] / 10_000.0
    risk_cfg.slippage_pct = meta["default_slippage_bps"] / 10_000.0

    models = load_or_bootstrap_models(pipeline_data, risk_config=risk_cfg, models_dir=MODELS_DIR)
    model = models.get(model_name.upper()) or models.get("ENSEMBLE") or next(iter(models.values()))

    # Build latest 30D observation
    latest_feats = scaled_all[-1]
    latest_probs = probs_all[-1]
    latest_regime_id = int(labels_all[-1])
    latest_vol = float(featured_df["volatility_20"].iloc[-1])
    latest_price = float(featured_df["Close"].iloc[-1])
    latest_rsi = float(featured_df["rsi_14"].iloc[-1])
    latest_ts = featured_df.index[-1]

    equity = avail_cash + (shares_held * latest_price)
    cash_ratio = avail_cash / max(equity, 1e-8)
    pos_ratio = (shares_held * latest_price) / max(equity, 1e-8)
    port_state = np.array([cash_ratio, pos_ratio, 0.0, 0.0, np.clip(latest_vol, 0.0, 2.0)], dtype=np.float32)
    obs = np.concatenate([latest_feats, latest_probs, port_state]).astype(np.float32)

    proposed_act, extra = model.predict(obs, deterministic=True)
    proposed_act = int(proposed_act)

    rm = RiskManager(risk_cfg)
    decision = rm.validate_action(
        proposed_action=proposed_act,
        current_price=latest_price,
        cash=avail_cash,
        shares=shares_held,
        peak_equity=equity,
        entry_price=latest_price if shares_held > 0 else None,
        current_volatility=latest_vol,
        regime_id=latest_regime_id,
    )

    return {
        "symbol": symbol,
        "market": meta["market"],
        "currency": curr,
        "timestamp": str(latest_ts),
        "price": latest_price,
        "rsi_14": latest_rsi,
        "volatility_pct": latest_vol * 100.0,
        "regime": REGIME_CONFIG.regime_names.get(latest_regime_id, "Unknown"),
        "proposed_signal": SIGNAL_MAP[proposed_act],
        "final_signal": SIGNAL_MAP[decision["action"]],
        "target_shares": decision["target_shares"],
        "exec_price": decision["execution_price"],
        "stop_loss_price": latest_price * (1.0 - risk_cfg.stop_loss_pct),
        "take_profit_price": latest_price * (1.0 + risk_cfg.take_profit_pct),
        "fee": decision["fee"],
        "reason": decision["reason"],
        "votes": extra.get("individual", {}) if isinstance(extra, dict) else {},
    }


def main():
    parser = argparse.ArgumentParser(description="Live BUY/SELL/HOLD Signal Generator")
    parser.add_argument("--symbol", type=str, default="^NSEI", help="Ticker (e.g. ^NSEI, RELIANCE.NS, SPY, BTC-USD)")
    parser.add_argument("--model", type=str, default="ENSEMBLE", help="Model (ENSEMBLE, PPO, A2C, DQN, SAC, HIST_GBM, RANDOM_FOREST)")
    parser.add_argument("--interval", type=str, default="1d", help="Bar interval (1d, 1h, 15m)")
    parser.add_argument("--universe", type=str, default="", help="Optional batch scan: INDIA, US, or CRYPTO")
    args = parser.parse_args()

    if args.universe:
        key_map = {"INDIA": "INDIA (NSE)", "US": "US EQUITIES", "CRYPTO": "CRYPTO"}
        u_key = key_map.get(args.universe.upper(), "INDIA (NSE)")
        print("=" * 85)
        print(f"LIVE MULTI-ASSET SIGNAL SCANNER | {u_key} | MODEL: {args.model.upper()}")
        print("=" * 85)
        for sym in MARKET_UNIVERSES[u_key][:6]:
            res = get_live_signal(sym, model_name=args.model, interval=args.interval)
            print(f"{res['symbol']:<14s} | {res['currency']}{res['price']:>10,.2f} | RSI:{res['rsi_14']:>5.1f} | {res['regime']:<24s} | SIGNAL: {res['final_signal']}")
        print("=" * 85)
        return

    res = get_live_signal(args.symbol, model_name=args.model, interval=args.interval)
    c = res["currency"]
    print("=" * 65)
    print(f"LIVE AI TRADING SIGNAL: {res['symbol']} ({res['market']})")
    print("=" * 65)
    print(f"Timestamp          : {res['timestamp']}")
    print(f"Latest Live Price  : {c}{res['price']:,.2f}")
    print(f"RSI (14) / Vol     : {res['rsi_14']:.1f} / {res['volatility_pct']:.1f}%")
    print(f"Market Regime      : {res['regime']}")
    print(f"AI Proposed Signal : {res['proposed_signal']}")
    if res["votes"]:
        vote_str = ", ".join(f"{k}:{SIGNAL_MAP[v]}" for k, v in res["votes"].items())
        print(f"Model Votes        : {vote_str}")
    print("-" * 65)
    print(f"FINAL RISK SIGNAL  : >>> {res['final_signal']} <<<")
    print(f"Approved Shares    : {res['target_shares']:.2f} units")
    print(f"Stop-Loss / Target : {c}{res['stop_loss_price']:,.2f} / {c}{res['take_profit_price']:,.2f}")
    print(f"Gatekeeper Reason  : {res['reason']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
