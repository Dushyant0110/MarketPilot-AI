"""Multi-Pipeline Orchestration Engine
Provides clean, leakage-free pipelines for:
1. Data & Feature Pipeline (single or multi-market: India NSE, US Equities, Crypto)
2. Multi-Model Training Pipeline (PPO, A2C, DQN, SAC, HistGBM, RandomForest)
3. Validation Calibration & Ensemble Weighting Pipeline (zero test leakage)
4. Multi-Model Out-of-Sample Benchmarking Pipeline
5. Multi-Asset Live Signal Scanner Pipeline
"""
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from config import (
    DATA_CONFIG,
    REGIME_CONFIG,
    RISK_CONFIG,
    MODELS_DIR,
    RiskConfig,
    get_market_metadata,
)
from src.data_loader import MarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.regime_detection import MarketRegimeDetector
from src.trading_environment import TradingEnvironment
from src.model_zoo import MultiModelZoo, MLAlphaModel, EnsembleTradingAgent
from src.backtester import BacktestEngine


def prepare_market_pipeline(
    symbol: str = "SPY",
    start_date: str = "2019-01-01",
    end_date: str = "2024-06-30",
    save_artifacts: bool = True,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """End-to-end leakage-free ingestion, feature engineering, regime clustering, and splitting."""
    loader = MarketDataLoader()
    raw_df = loader.fetch_data(symbol=symbol, start_date=start_date, end_date=end_date)

    fe = FeatureEngineer()
    featured_df = fe.compute_features(raw_df)
    train_df, val_df, test_df = loader.train_val_test_split(featured_df)

    scaler_path = (models_dir / "scaler.pkl") if save_artifacts else None
    regime_path = (models_dir / "regime_model.pkl") if save_artifacts else None

    if save_artifacts:
        fe.fit_scaler(train_df, save_path=scaler_path)
    else:
        fe.scaler = fe.fit_scaler(train_df, save_path=models_dir / "_tmp_scaler.pkl")

    regime_detector = MarketRegimeDetector()
    regime_detector.fit(train_df, save_path=regime_path if save_artifacts else (models_dir / "_tmp_regime.pkl"))

    train_scaled = fe.transform_features(train_df)
    train_labels, train_probs = regime_detector.predict(train_df)

    val_scaled = fe.transform_features(val_df)
    val_labels, val_probs = regime_detector.predict(val_df)

    test_scaled = fe.transform_features(test_df)
    test_labels, test_probs = regime_detector.predict(test_df)

    return {
        "symbol": symbol,
        "meta": get_market_metadata(symbol),
        "raw_df": raw_df,
        "featured_df": featured_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_scaled": train_scaled,
        "train_labels": train_labels,
        "train_probs": train_probs,
        "val_scaled": val_scaled,
        "val_labels": val_labels,
        "val_probs": val_probs,
        "test_scaled": test_scaled,
        "test_labels": test_labels,
        "test_probs": test_probs,
        "feature_engineer": fe,
        "regime_detector": regime_detector,
    }


def train_multi_model_pipeline(
    pipeline_data: Dict[str, Any],
    models_to_train: Optional[List[str]] = None,
    timesteps: int = 12_000,
    risk_config: Optional[RiskConfig] = None,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Trains multiple RL and Supervised ML models on train split, calibrates Ensemble on val split."""
    selected = models_to_train or ["ppo", "a2c", "dqn", "sac", "hist_gbm", "random_forest"]
    cfg = risk_config or RISK_CONFIG

    train_env = TradingEnvironment(
        df=pipeline_data["train_df"],
        scaled_features=pipeline_data["train_scaled"],
        regime_labels=pipeline_data["train_labels"],
        regime_probs=pipeline_data["train_probs"],
        risk_config=cfg,
    )
    val_env = TradingEnvironment(
        df=pipeline_data["val_df"],
        scaled_features=pipeline_data["val_scaled"],
        regime_labels=pipeline_data["val_labels"],
        regime_probs=pipeline_data["val_probs"],
        risk_config=cfg,
    )

    zoo = MultiModelZoo()
    backtester = BacktestEngine(risk_config=cfg)
    trained_models: Dict[str, Any] = {}
    val_scores: Dict[str, float] = {}

    for m_name in selected:
        name_lower = m_name.lower()
        if name_lower in ("ppo", "a2c", "dqn", "sac"):
            save_file = models_dir / f"{name_lower}_agent.zip"
            model = zoo.train_rl_model(name_lower, train_env, total_timesteps=timesteps, save_path=save_file)
        elif name_lower in ("hist_gbm", "random_forest"):
            save_file = models_dir / f"ml_{name_lower}.pkl"
            model = MLAlphaModel(model_type=name_lower).fit(
                pipeline_data["train_df"],
                pipeline_data["train_scaled"],
                pipeline_data["train_probs"],
                save_path=save_file,
            )
        else:
            continue

        trained_models[name_lower.upper()] = model

        # Validation calibration (strictly unseen by training, test set still untouched)
        val_res = backtester.run_agent(val_env, model, name=name_lower.upper())
        val_sharpe = float(val_res["metrics"].get("sharpe_ratio", 0.0))
        val_ret = float(val_res["metrics"].get("total_return_pct", 0.0))
        val_trades = int(val_res["metrics"].get("total_trades", 0))
        # Reward active risk-adjusted validation models; downweight inactive or negative-sharpe models
        activity_bonus = 0.25 if val_trades > 0 else 0.0
        raw_score = (1.5 * val_sharpe) + (0.04 * val_ret) + activity_bonus
        val_scores[name_lower.upper()] = float(np.exp(np.clip(raw_score, -3.0, 3.0)))

    # Save validation-calibrated ensemble weights
    weights_path = models_dir / "ensemble_weights.json"
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(val_scores, f, indent=2)

    ensemble = EnsembleTradingAgent(models=trained_models, weights=val_scores)
    trained_models["ENSEMBLE"] = ensemble

    return {
        "models": trained_models,
        "val_weights": val_scores,
    }


def load_or_bootstrap_models(
    pipeline_data: Dict[str, Any],
    risk_config: Optional[RiskConfig] = None,
    models_dir: Path = MODELS_DIR,
    quick_timesteps: int = 6_000,
) -> Dict[str, Any]:
    """Loads persisted multi-models from disk; auto-bootstraps fast if running on fresh cloud container."""
    zoo = MultiModelZoo()
    available = zoo.list_available_models(models_dir=models_dir)
    cfg = risk_config or RISK_CONFIG

    # Ensure core ensemble models exist (PPO + A2C + DQN + HistGBM + RandomForest)
    core_models = ["ppo", "a2c", "dqn", "hist_gbm", "random_forest"]
    missing = [m for m in core_models if m not in available]

    if missing:
        train_multi_model_pipeline(
            pipeline_data=pipeline_data,
            models_to_train=missing,
            timesteps=quick_timesteps,
            risk_config=cfg,
            models_dir=models_dir,
        )
        available = zoo.list_available_models(models_dir=models_dir)

    test_env = TradingEnvironment(
        df=pipeline_data["test_df"],
        scaled_features=pipeline_data["test_scaled"],
        regime_labels=pipeline_data["test_labels"],
        regime_probs=pipeline_data["test_probs"],
        risk_config=cfg,
    )

    loaded: Dict[str, Any] = {}
    for m_name in available:
        try:
            loaded[m_name.upper()] = zoo.load_model(m_name, env=test_env, models_dir=models_dir)
        except Exception:
            continue

    weights_path = models_dir / "ensemble_weights.json"
    val_weights = None
    if weights_path.exists():
        try:
            with open(weights_path, "r", encoding="utf-8") as f:
                val_weights = json.load(f)
        except Exception:
            val_weights = None

    if loaded:
        loaded["ENSEMBLE"] = EnsembleTradingAgent(models=loaded, weights=val_weights)

    return loaded


def evaluate_multi_model_pipeline(
    pipeline_data: Dict[str, Any],
    models: Dict[str, Any],
    risk_config: Optional[RiskConfig] = None,
) -> Dict[str, Any]:
    """Runs comparative backtest across all loaded RL/ML/Ensemble models vs Buy & Hold and SMA."""
    cfg = risk_config or RISK_CONFIG
    test_env = TradingEnvironment(
        df=pipeline_data["test_df"],
        scaled_features=pipeline_data["test_scaled"],
        regime_labels=pipeline_data["test_labels"],
        regime_probs=pipeline_data["test_probs"],
        risk_config=cfg,
    )
    backtester = BacktestEngine(risk_config=cfg)
    return backtester.compare_all_models(test_env, models, pipeline_data["test_df"])


def market_scanner_pipeline(
    symbols: List[str],
    models: Dict[str, Any],
    start_date: str = "2020-01-01",
    end_date: str = "2024-06-30",
    active_model_key: str = "ENSEMBLE",
) -> pd.DataFrame:
    """Scans a list of assets (e.g., Indian NSE Blue-Chips or US Equities) for latest signals & regimes."""
    loader = MarketDataLoader()
    fe = FeatureEngineer()
    regime_detector = MarketRegimeDetector()
    model = models.get(active_model_key) or next(iter(models.values()))

    rows = []
    for sym in symbols:
        try:
            meta = get_market_metadata(sym)
            raw_df = loader.fetch_data(symbol=sym, start_date=start_date, end_date=end_date)
            featured_df = fe.compute_features(raw_df)
            train_df, _, test_df = loader.train_val_test_split(featured_df)

            # Fit local feature scaler & regime detector on this asset's train split
            local_fe = FeatureEngineer()
            local_fe.fit_scaler(train_df, save_path=MODELS_DIR / "_scan_scaler.pkl")
            local_reg = MarketRegimeDetector()
            local_reg.fit(train_df, save_path=MODELS_DIR / "_scan_regime.pkl")

            scaled = local_fe.transform_features(test_df)
            labels, probs = local_reg.predict(test_df)

            # Construct latest 30D observation vector (cash-rich neutral portfolio state)
            latest_feats = scaled[-1]
            latest_probs = probs[-1]
            latest_vol = float(test_df["volatility_20"].iloc[-1])
            neutral_port = np.array([1.0, 0.0, 0.0, 0.0, np.clip(latest_vol, 0.0, 2.0)], dtype=np.float32)
            obs = np.concatenate([latest_feats, latest_probs, neutral_port]).astype(np.float32)

            action_code, _ = model.predict(obs, deterministic=True)
            signal_map = {0: "HOLD", 1: "BUY", 2: "SELL"}
            regime_id = int(labels[-1])
            regime_name = REGIME_CONFIG.regime_names.get(regime_id, "Unknown")

            last_close = float(test_df["Close"].iloc[-1])
            prev_close = float(test_df["Close"].iloc[-2]) if len(test_df) > 1 else last_close
            chg_pct = ((last_close - prev_close) / prev_close) * 100.0
            rsi_val = float(test_df["rsi_14"].iloc[-1])

            rows.append({
                "Symbol": sym,
                "Market": meta["market"],
                "Currency": meta["currency"],
                "Last Close": f"{meta['currency']}{last_close:,.2f}",
                "1D Change": f"{chg_pct:+.2f}%",
                "RSI (14)": f"{rsi_val:.1f}",
                "Annual Vol": f"{latest_vol * 100:.1f}%",
                "Market Regime": regime_name,
                "AI Signal": signal_map.get(int(action_code), "HOLD"),
            })
        except Exception as e:
            rows.append({
                "Symbol": sym,
                "Market": "N/A",
                "Currency": "$",
                "Last Close": "ERR",
                "1D Change": "0.00%",
                "RSI (14)": "-",
                "Annual Vol": "-",
                "Market Regime": str(e)[:30],
                "AI Signal": "HOLD",
            })

    return pd.DataFrame(rows)
