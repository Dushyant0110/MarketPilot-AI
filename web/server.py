"""Standalone FastAPI Web Server for Market Pilot (Render Deployment)
Serves a custom, modern editorial web application (completely independent of Streamlit)
with live REST APIs for market signals, multi-model backtests, and Black-Scholes Greeks.
"""
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse

from config import MARKET_UNIVERSES, RISK_CONFIG, MODELS_DIR, get_market_metadata
from src.pipelines import (
    prepare_market_pipeline,
    load_or_bootstrap_models,
    evaluate_multi_model_pipeline,
    market_scanner_pipeline,
)
from src.options_theory import BlackScholesEngine, build_option_strategy_payoff
from live_signal import get_live_signal

app = FastAPI(title="Market Pilot Quant Web API", version="2.0.0")

HTML_PATH = Path(__file__).resolve().parent / "index.html"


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
        res = get_live_signal(symbol=symbol, model_name=model)
        return JSONResponse(content=res)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/backtest")
async def api_backtest(symbol: str = Query("^NSEI")):
    try:
        meta = get_market_metadata(symbol)
        p_data = prepare_market_pipeline(symbol=symbol, save_artifacts=False, models_dir=MODELS_DIR)
        models = load_or_bootstrap_models(p_data, risk_config=RISK_CONFIG, models_dir=MODELS_DIR)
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
        p_data = prepare_market_pipeline(symbol=MARKET_UNIVERSES[u_key][0], save_artifacts=False, models_dir=MODELS_DIR)
        models = load_or_bootstrap_models(p_data, risk_config=RISK_CONFIG, models_dir=MODELS_DIR)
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
        },
    })
