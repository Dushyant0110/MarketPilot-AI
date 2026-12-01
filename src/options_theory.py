"""Module 7 — Option Market Theory, Greeks Engine & OrderGlow Microstructure
Provides:
1. Black-Scholes-Merton Analytical Pricing & 1st/2nd Order Greeks
   (Delta, Gamma, Theta, Vega, Rho, Vanna, Volga, Charm)
2. Implied Volatility Solver & Volatility Skew / Smile Surface
3. Option Chain Generator & Dealer Gamma Exposure (GEX) Profile
4. Multi-Leg Option Strategy Payoff Builder (Straddle, Iron Condor, Spreads)
5. OrderGlow Microstructure Engine (LOB Liquidity Ladder, OFI, CVD, VWAP Bands)
"""
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq


class BlackScholesEngine:
    """Analytical Black-Scholes-Merton Option Pricing and Higher-Order Greeks Engine."""

    @staticmethod
    def price_and_greeks(
        S: float,
        K: float,
        T: float,
        r: float = 0.05,
        sigma: float = 0.20,
        q: float = 0.0,
        option_type: str = "call",
    ) -> Dict[str, float]:
        """Computes exact BSM option price, 1st-order Greeks, and 2nd-order Greeks.

        Args:
            S: Underlying spot price
            K: Strike price
            T: Time to expiration in years (e.g., days / 365.0)
            r: Risk-free interest rate (annualized decimal)
            sigma: Volatility (annualized decimal)
            q: Continuous dividend yield (annualized decimal)
            option_type: 'call' or 'put'
        """
        T = max(float(T), 1e-6)
        sigma = max(float(sigma), 1e-4)
        S = max(float(S), 1e-4)
        K = max(float(K), 1e-4)
        opt = option_type.lower()

        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T

        exp_qT = np.exp(-q * T)
        exp_rT = np.exp(-r * T)
        pdf_d1 = float(norm.pdf(d1))

        if opt == "call":
            price = S * exp_qT * float(norm.cdf(d1)) - K * exp_rT * float(norm.cdf(d2))
            delta = exp_qT * float(norm.cdf(d1))
            theta_annual = (
                -(S * exp_qT * pdf_d1 * sigma) / (2.0 * sqrt_T)
                - r * K * exp_rT * float(norm.cdf(d2))
                + q * S * exp_qT * float(norm.cdf(d1))
            )
            rho = K * T * exp_rT * float(norm.cdf(d2)) / 100.0
            charm = -exp_qT * (
                pdf_d1 * (2.0 * (r - q) * T - d2 * sigma * sqrt_T) / (2.0 * T * sigma * sqrt_T)
                - q * float(norm.cdf(d1))
            )
        else:
            price = K * exp_rT * float(norm.cdf(-d2)) - S * exp_qT * float(norm.cdf(-d1))
            delta = exp_qT * (float(norm.cdf(d1)) - 1.0)
            theta_annual = (
                -(S * exp_qT * pdf_d1 * sigma) / (2.0 * sqrt_T)
                + r * K * exp_rT * float(norm.cdf(-d2))
                - q * S * exp_qT * float(norm.cdf(-d1))
            )
            rho = -K * T * exp_rT * float(norm.cdf(-d2)) / 100.0
            charm = -exp_qT * (
                pdf_d1 * (2.0 * (r - q) * T - d2 * sigma * sqrt_T) / (2.0 * T * sigma * sqrt_T)
                + q * float(norm.cdf(-d1))
            )

        gamma = (exp_qT * pdf_d1) / (S * sigma * sqrt_T)
        vega = (S * exp_qT * pdf_d1 * sqrt_T) / 100.0  # per 1% IV move
        theta_daily = theta_annual / 365.0

        # 2nd-Order Cross Greeks
        vanna = -exp_qT * pdf_d1 * (d2 / sigma) / 100.0
        volga = vega * (d1 * d2 / sigma)

        intrinsic = max(S - K, 0.0) if opt == "call" else max(K - S, 0.0)
        time_value = max(price - intrinsic, 0.0)

        return {
            "price": float(max(price, 0.0)),
            "intrinsic": float(intrinsic),
            "time_value": float(time_value),
            "delta": float(delta),
            "gamma": float(gamma),
            "theta": float(theta_daily),
            "vega": float(vega),
            "rho": float(rho),
            "vanna": float(vanna),
            "volga": float(volga),
            "charm": float(charm / 365.0),
            "d1": float(d1),
            "d2": float(d2),
        }

    @staticmethod
    def implied_volatility(
        market_price: float,
        S: float,
        K: float,
        T: float,
        r: float = 0.05,
        q: float = 0.0,
        option_type: str = "call",
    ) -> float:
        """Solves for annualized Implied Volatility via Brent root-finding."""
        def objective(vol: float) -> float:
            res = BlackScholesEngine.price_and_greeks(S, K, T, r, vol, q, option_type)
            return res["price"] - market_price

        try:
            return float(brentq(objective, 1e-3, 5.0, maxiter=100))
        except ValueError:
            return 0.20


def build_option_chain_surface(
    spot_price: float,
    base_vol: float = 0.18,
    risk_free_rate: float = 0.065,
    expiry_days_list: Optional[List[int]] = None,
    n_strikes: int = 13,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generates calibrated Option Chain with Volatility Skew, Open Interest, and Dealer GEX."""
    expiries = expiry_days_list or [7, 14, 30, 60, 90]
    step = _nice_strike_step(spot_price)
    atm_strike = round(spot_price / step) * step
    half = n_strikes // 2
    strikes = [atm_strike + (i - half) * step for i in range(n_strikes) if atm_strike + (i - half) * step > 0]

    surface_rows = []
    gex_rows = []

    np.random.seed(int(spot_price) % 10_000 + 42)
    for dte in expiries:
        T = dte / 365.0
        for K in strikes:
            moneyness = K / spot_price
            # Realistic smirk / skew: OTM puts carry higher IV than ATM; slight OTM call wing
            skew_adj = -0.22 * (moneyness - 1.0) + 0.45 * ((moneyness - 1.0) ** 2)
            term_adj = 0.015 * np.sqrt(30.0 / max(dte, 3.0))
            iv = float(np.clip(base_vol + skew_adj + term_adj, 0.06, 1.50))

            call_g = BlackScholesEngine.price_and_greeks(spot_price, K, T, risk_free_rate, iv, 0.0, "call")
            put_g = BlackScholesEngine.price_and_greeks(spot_price, K, T, risk_free_rate, iv, 0.0, "put")

            # Simulated institutional Open Interest centered around ATM & round strikes
            dist_atm = abs(moneyness - 1.0)
            oi_base = np.exp(-18.0 * (dist_atm ** 2)) * 25_000
            call_oi = int(oi_base * (1.25 if K >= spot_price else 0.70) * np.random.uniform(0.85, 1.2))
            put_oi = int(oi_base * (1.35 if K <= spot_price else 0.65) * np.random.uniform(0.85, 1.2))

            surface_rows.append({
                "Strike": float(K),
                "DTE": int(dte),
                "Moneyness": float(moneyness),
                "IV_Pct": iv * 100.0,
                "Call_Price": call_g["price"],
                "Put_Price": put_g["price"],
                "Call_Delta": call_g["delta"],
                "Put_Delta": put_g["delta"],
                "Gamma": call_g["gamma"],
                "Theta": call_g["theta"],
                "Vega": call_g["vega"],
                "Vanna": call_g["vanna"],
                "Call_OI": call_oi,
                "Put_OI": put_oi,
            })

            if dte == expiries[1] if len(expiries) > 1 else dte == expiries[0]:
                # Dealer Gamma Exposure (net dealers assumed long calls / short puts convention)
                net_gex = (call_oi - put_oi) * call_g["gamma"] * (spot_price ** 2) * 0.01
                gex_rows.append({
                    "Strike": float(K),
                    "Call_OI": call_oi,
                    "Put_OI": put_oi,
                    "PCR": put_oi / max(call_oi, 1),
                    "Net_GEX": float(net_gex),
                })

    return pd.DataFrame(surface_rows), pd.DataFrame(gex_rows)


def _nice_strike_step(spot: float) -> float:
    if spot >= 15_000:
        return 200.0
    elif spot >= 3_000:
        return 50.0
    elif spot >= 1_000:
        return 25.0
    elif spot >= 300:
        return 10.0
    elif spot >= 100:
        return 5.0
    return 1.0


def build_option_strategy_payoff(
    strategy_name: str,
    spot_price: float,
    dte: int = 30,
    iv: float = 0.20,
    r: float = 0.065,
) -> Dict[str, Any]:
    """Builds multi-leg option strategy payoff curves (Expiry vs T+0) and Net Greeks."""
    step = _nice_strike_step(spot_price)
    atm = round(spot_price / step) * step
    T = max(dte, 1) / 365.0

    # Define legs: (option_type, strike, qty) -> +1 long, -1 short
    if strategy_name == "Long Call":
        legs = [("call", atm, 1)]
    elif strategy_name == "Long Put":
        legs = [("put", atm, 1)]
    elif strategy_name == "Bull Call Spread":
        legs = [("call", atm, 1), ("call", atm + 2 * step, -1)]
    elif strategy_name == "Bear Put Spread":
        legs = [("put", atm, 1), ("put", atm - 2 * step, -1)]
    elif strategy_name == "Long Straddle":
        legs = [("call", atm, 1), ("put", atm, 1)]
    elif strategy_name == "Long Strangle":
        legs = [("call", atm + step, 1), ("put", atm - step, 1)]
    elif strategy_name == "Iron Condor":
        legs = [
            ("put", atm - 3 * step, 1),
            ("put", atm - step, -1),
            ("call", atm + step, -1),
            ("call", atm + 3 * step, 1),
        ]
    else:
        legs = [("call", atm, 1)]

    # Calculate entry premium & net Greeks at current spot
    net_entry_cost = 0.0
    net_greeks = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    for opt_type, K, qty in legs:
        g = BlackScholesEngine.price_and_greeks(spot_price, K, T, r, iv, 0.0, opt_type)
        net_entry_cost += qty * g["price"]
        for gk in net_greeks:
            net_greeks[gk] += qty * g[gk]

    spot_range = np.linspace(spot_price * 0.80, spot_price * 1.20, 120)
    expiry_pnl = np.zeros_like(spot_range)
    t0_pnl = np.zeros_like(spot_range)

    for i, s_val in enumerate(spot_range):
        exp_val = 0.0
        t0_val = 0.0
        for opt_type, K, qty in legs:
            intrinsic = max(s_val - K, 0.0) if opt_type == "call" else max(K - s_val, 0.0)
            exp_val += qty * intrinsic
            t0_g = BlackScholesEngine.price_and_greeks(s_val, K, T, r, iv, 0.0, opt_type)
            t0_val += qty * t0_g["price"]
        expiry_pnl[i] = exp_val - net_entry_cost
        t0_pnl[i] = t0_val - net_entry_cost

    return {
        "strategy": strategy_name,
        "legs": legs,
        "spot_range": spot_range,
        "expiry_pnl": expiry_pnl,
        "t0_pnl": t0_pnl,
        "net_debit": float(net_entry_cost),
        "net_greeks": net_greeks,
        "max_profit": float(np.max(expiry_pnl)),
        "max_loss": float(np.min(expiry_pnl)),
    }


class OrderFlowAnalyzer:
    """OrderGlow Microstructure Engine: computes CVD, VWAP Bands, OFI, and LOB Liquidity Ladder."""

    @staticmethod
    def compute_orderflow_series(df: pd.DataFrame) -> pd.DataFrame:
        """Derives intra-bar buying vs selling volume pressure, CVD, OFI, and VWAP bands."""
        data = df.copy()
        hl_span = (data["High"] - data["Low"]).replace(0.0, np.nan).fillna(1e-6)
        # Close Location Value (CLV) in [-1, 1] estimates net buyer vs seller aggression
        clv = ((data["Close"] - data["Low"]) - (data["High"] - data["Close"])) / hl_span
        clv = clv.clip(-1.0, 1.0)

        data["buy_volume"] = data["Volume"] * (0.5 + 0.5 * clv)
        data["sell_volume"] = data["Volume"] * (0.5 - 0.5 * clv)
        data["volume_delta"] = data["buy_volume"] - data["sell_volume"]
        data["cvd"] = data["volume_delta"].cumsum()

        # Rolling Order Flow Imbalance (OFI) normalized in [-1, 1]
        vol_roll = data["Volume"].rolling(14).sum().replace(0.0, np.nan).fillna(1.0)
        data["ofi_14"] = (data["volume_delta"].rolling(14).sum() / vol_roll).fillna(0.0)

        # Rolling 20-Day Institutional VWAP & Standard Deviation Bands
        typical_price = (data["High"] + data["Low"] + data["Close"]) / 3.0
        tp_vol = (typical_price * data["Volume"]).rolling(20).sum()
        v_sum = data["Volume"].rolling(20).sum().replace(0.0, np.nan).fillna(1.0)
        data["vwap_20"] = (tp_vol / v_sum).bfill()
        vwap_std = typical_price.rolling(20).std().bfill()
        data["vwap_upper"] = data["vwap_20"] + 1.5 * vwap_std
        data["vwap_lower"] = data["vwap_20"] - 1.5 * vwap_std

        return data

    @staticmethod
    def simulate_lob_ladder(
        spot_price: float,
        volatility: float = 0.20,
        ofi_bias: float = 0.10,
        levels: int = 12,
    ) -> pd.DataFrame:
        """Synthesizes a calibrated Limit Order Book (LOB) liquidity ladder around current spot."""
        np.random.seed(int(spot_price * 10) % 10_000 + 7)
        tick_step = max(round(spot_price * 0.0012, 2), 0.05)

        rows = []
        for lvl in range(1, levels + 1):
            bid_p = round(spot_price - lvl * tick_step, 2)
            ask_p = round(spot_price + lvl * tick_step, 2)

            # Liquidity clusters at round psychological levels & decays away from touch
            decay = np.exp(-0.12 * lvl)
            bid_wall = 1.6 if int(bid_p) % 50 == 0 else 1.0
            ask_wall = 1.6 if int(ask_p) % 50 == 0 else 1.0

            bid_sz = int(1_200 * decay * bid_wall * (1.0 + max(ofi_bias, -0.4)) * np.random.uniform(0.7, 1.8))
            ask_sz = int(1_200 * decay * ask_wall * (1.0 - min(ofi_bias, 0.4)) * np.random.uniform(0.7, 1.8))

            rows.append({
                "Level": lvl,
                "Bid_Price": bid_p,
                "Bid_Size": max(bid_sz, 50),
                "Ask_Price": ask_p,
                "Ask_Size": max(ask_sz, 50),
            })

        return pd.DataFrame(rows)
