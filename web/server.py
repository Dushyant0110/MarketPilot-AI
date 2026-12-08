"""Standalone FastAPI Web Server for Market Pilot (Render Deployment)
Serves a custom, modern editorial web application (completely independent of Streamlit)
with live REST APIs for market signals, multi-model backtests, and Black-Scholes Greeks.
"""
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from functools import lru_cache
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse

from config import MARKET_UNIVERSES, RISK_CONFIG, MODELS_DIR, get_market_metadata
from src.pipelines import (
    prepare_market_pipeline,
    evaluate_multi_model_pipeline,
    market_scanner_pipeline,
)
from src.model_zoo import MultiModelZoo, MLAlphaModel, EnsembleTradingAgent
from src.options_theory import BlackScholesEngine, build_option_strategy_payoff
from live_signal import get_live_signal

app = FastAPI(title="Market Pilot Quant Web API", version="2.0.0")

HTML_PATH = Path(__file__).resolve().parent / "index.html"


@lru_cache(maxsize=8)
def _cached_pipeline(symbol: str):
    return prepare_market_pipeline(symbol=symbol, save_artifacts=True, models_dir=MODELS_DIR)


def _get_fast_models(p_data):
    """Loads persisted models or fast-trains Scikit-Learn alpha models (<0.5s) for Render free tier."""
    zoo = MultiModelZoo()
    available = zoo.list_available_models(models_dir=MODELS_DIR)
    if not available:
        MLAlphaModel("hist_gbm").fit(p_data["train_df"], p_data["train_scaled"], p_data["train_probs"])
        MLAlphaModel("random_forest").fit(p_data["train_df"], p_data["train_scaled"], p_data["train_probs"])
        available = zoo.list_available_models(models_dir=MODELS_DIR)

    loaded = {}
    for m_name in available:
        try:
            loaded[m_name.upper()] = zoo.load_model(m_name, env=None, models_dir=MODELS_DIR)
        except Exception:
            continue
    if loaded:
        loaded["ENSEMBLE"] = EnsembleTradingAgent(models=loaded)
    return loaded


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    return HTMLResponse(content=HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {"status": "ok", "service": "market-pilot-web"}


@app.get("/api/live-signal")
async def api_live_signal(
    symbol: str = Query("^NSEI"),
    model: str = Query("ENSEMBLE"),
):
    try:
        import numpy as np
        from config import REGIME_CONFIG
        from src.risk_manager import RiskManager
        from live_signal import fetch_live_ohlcv, SIGNAL_MAP

        meta = get_market_metadata(symbol)
        p_data = _cached_pipeline(symbol)
        models = _get_fast_models(p_data)
        mdl = models.get(model.upper()) or models.get("ENSEMBLE") or next(iter(models.values()))

        live_df = fetch_live_ohlcv(symbol, interval="1d", lookback_days=300)
        fe = p_data["feature_engineer"]
        reg = p_data["regime_detector"]
        featured = fe.compute_features(live_df)
        if featured.empty:
            featured = p_data["test_df"]

        scaled = fe.transform_features(featured)
        labels, probs = reg.predict(featured)
        latest_price = float(featured["Close"].iloc[-1])
        latest_vol = float(featured["volatility_20"].iloc[-1])
        latest_rsi = float(featured["rsi_14"].iloc[-1])
        latest_reg = int(labels[-1])

        port_state = np.array([1.0, 0.0, 0.0, 0.0, np.clip(latest_vol, 0.0, 2.0)], dtype=np.float32)
        obs = np.concatenate([scaled[-1], probs[-1], port_state]).astype(np.float32)
        proposed_act, _ = mdl.predict(obs, deterministic=True)
        proposed_act = int(proposed_act)

        rm = RiskManager(RISK_CONFIG)
        decision = rm.validate_action(
            proposed_action=proposed_act,
            current_price=latest_price,
            cash=meta["initial_cash"],
            shares=0.0,
            peak_equity=meta["initial_cash"],
            current_volatility=latest_vol,
            regime_id=latest_reg,
        )
        tail_df = featured.tail(90)
        return JSONResponse(content={
            "symbol": symbol,
            "market": meta["market"],
            "currency": meta["currency"],
            "timestamp": str(featured.index[-1]),
            "price": latest_price,
            "rsi_14": latest_rsi,
            "volatility_pct": latest_vol * 100.0,
            "regime": REGIME_CONFIG.regime_names.get(latest_reg, "Unknown"),
            "proposed_signal": SIGNAL_MAP[proposed_act],
            "final_signal": SIGNAL_MAP[decision["action"]],
            "target_shares": decision["target_shares"],
            "stop_loss_price": latest_price * (1.0 - RISK_CONFIG.stop_loss_pct),
            "take_profit_price": latest_price * (1.0 + RISK_CONFIG.take_profit_pct),
            "reason": decision["reason"],
            "chart": {
                "dates": [str(d)[:10] for d in tail_df.index],
                "open": tail_df["Open"].round(2).tolist(),
                "high": tail_df["High"].round(2).tolist(),
                "low": tail_df["Low"].round(2).tolist(),
                "close": tail_df["Close"].round(2).tolist(),
                "sma20": tail_df["sma_20"].round(2).tolist(),
                "sma50": tail_df["sma_50"].round(2).tolist(),
            },
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/backtest")
async def api_backtest(symbol: str = Query("^NSEI")):
    try:
        meta = get_market_metadata(symbol)
        p_data = _cached_pipeline(symbol)
        models = _get_fast_models(p_data)
        eval_res = evaluate_multi_model_pipeline(p_data, models, risk_config=RISK_CONFIG)

        table_df = eval_res["comparison_table"]
        records = table_df.to_dict(orient="records")

        # Extract PPO & Buy & Hold equity curves for charting
        ppo_hist = eval_res["models"].get("PPO", next(iter(eval_res["models"].values())))["history"]
        bnh_hist = eval_res["buy_and_hold"]["history"]

        return JSONResponse(content={
            "symbol": symbol,
            "market": meta["market"],
            "currency": meta["currency"],
            "scorecard": records,
            "ppo_equity": ppo_hist["equity"].round(2).tolist() if not ppo_hist.empty else [],
            "bnh_equity": bnh_hist["equity"].round(2).tolist() if not bnh_hist.empty else [],
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/scanner")
async def api_scanner(market: str = Query("INDIA")):
    try:
        key_map = {"INDIA": "INDIA (NSE)", "US": "US EQUITIES", "CRYPTO": "CRYPTO"}
        u_key = key_map.get(market.upper(), "INDIA (NSE)")
        p_data = _cached_pipeline(MARKET_UNIVERSES[u_key][0])
        models = _get_fast_models(p_data)
        df = market_scanner_pipeline(symbols=MARKET_UNIVERSES[u_key][:6], models=models)
        return JSONResponse(content={"market": u_key, "rows": df.to_dict(orient="records")})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/options")
async def api_options(
    S: float = Query(24000.0),
    K: float = Query(24000.0),
    dte: int = Query(30),
    iv: float = Query(18.0),
    r: float = Query(6.8),
    strategy: str = Query("Iron Condor"),
):
    T = max(dte, 1) / 365.0
    sigma = iv / 100.0
    rate = r / 100.0
    call = BlackScholesEngine.price_and_greeks(S, K, T, rate, sigma, 0.0, "call")
    put = BlackScholesEngine.price_and_greeks(S, K, T, rate, sigma, 0.0, "put")
    payoff = build_option_strategy_payoff(strategy, spot_price=S, dte=dte, iv=sigma, r=rate)
    return JSONResponse(content={
        "call": call,
        "put": put,
        "payoff": {
            "strategy": payoff["strategy"],
            "net_debit": payoff["net_debit"],
            "max_profit": payoff["max_profit"],
            "max_loss": payoff["max_loss"],
            "net_greeks": payoff["net_greeks"],
            "spot_range": [round(float(x), 2) for x in payoff["spot_range"]],
            "expiry_pnl": [round(float(x), 2) for x in payoff["expiry_pnl"]],
            "t0_pnl": [round(float(x), 2) for x in payoff["t0_pnl"]],
        },
    })
