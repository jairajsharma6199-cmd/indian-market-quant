"""
Indian Market Quant Analyzer — Speed-Optimized
Parallel data fetching, tiered caching, batch downloads.

DISCLAIMER: Educational/informational only. Not financial advice.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
WORKERS = 12  # parallel threads for fetching

app = FastAPI(title="Indian Market Quant Analyzer")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Stock Universe ───────────────────────────────────────────────────────────

STOCK_UNIVERSE = {
    "IT": {"TCS.NS": "TCS", "INFY.NS": "Infosys", "WIPRO.NS": "Wipro", "HCLTECH.NS": "HCL Tech", "TECHM.NS": "Tech Mahindra"},
    "Banking": {"HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank", "SBIN.NS": "SBI", "KOTAKBANK.NS": "Kotak Bank", "AXISBANK.NS": "Axis Bank"},
    "Energy": {"RELIANCE.NS": "Reliance", "ONGC.NS": "ONGC", "NTPC.NS": "NTPC", "POWERGRID.NS": "Power Grid", "ADANIENT.NS": "Adani Ent"},
    "Auto": {"MARUTI.NS": "Maruti Suzuki", "TATAMOTORS.NS": "Tata Motors", "M&M.NS": "Mahindra", "BAJAJ-AUTO.NS": "Bajaj Auto", "HEROMOTOCO.NS": "Hero Moto"},
    "Pharma": {"SUNPHARMA.NS": "Sun Pharma", "DRREDDY.NS": "Dr Reddys", "CIPLA.NS": "Cipla", "DIVISLAB.NS": "Divis Lab", "APOLLOHOSP.NS": "Apollo Hospital"},
    "FMCG": {"HINDUNILVR.NS": "Hindustan Unilever", "ITC.NS": "ITC", "NESTLEIND.NS": "Nestle India", "BRITANNIA.NS": "Britannia", "TATACONSUM.NS": "Tata Consumer"},
    "Metals": {"TATASTEEL.NS": "Tata Steel", "HINDALCO.NS": "Hindalco", "JSWSTEEL.NS": "JSW Steel", "COALINDIA.NS": "Coal India"},
    "Infra": {"LT.NS": "L&T", "ULTRACEMCO.NS": "UltraTech Cement", "GRASIM.NS": "Grasim", "ADANIPORTS.NS": "Adani Ports"},
}

INDICES = {"^NSEI": "Nifty 50", "^BSESN": "Sensex"}

TICKER_INFO = {}
for sector, stocks in STOCK_UNIVERSE.items():
    for ticker, name in stocks.items():
        TICKER_INFO[ticker] = {"name": name, "sector": sector}

# ── Tiered Cache ─────────────────────────────────────────────────────────────

_cache: dict = {}
# Different TTLs: price data refreshes often, fundamentals/history rarely change
CACHE_TTLS = {
    "data": 300,        # 5 min — price data
    "info": 600,        # 10 min
    "batch": 300,       # 5 min — batch price data
    "analyze": 300,     # 5 min — full analysis result
    "financials": 1800, # 30 min — financial statements
    "ratios": 1800,     # 30 min
    "history": 3600,    # 1 hour — full IPO history
}


def _get_cached(prefix: str, key: str):
    ck = f"{prefix}:{key}"
    if ck in _cache:
        ts, data = _cache[ck]
        ttl = CACHE_TTLS.get(prefix, 300)
        if (datetime.now() - ts).total_seconds() < ttl:
            return data
    return None


def _set_cached(prefix: str, key: str, data):
    _cache[f"{prefix}:{key}"] = (datetime.now(), data)


# ── Batch Data Fetching ──────────────────────────────────────────────────────

_batch_data: dict[str, pd.DataFrame] = {}
_batch_ts: Optional[datetime] = None


def _fetch_batch_prices():
    """Download 1y price data for ALL stocks in one batch call."""
    global _batch_data, _batch_ts

    # Check if batch is fresh
    if _batch_ts and (datetime.now() - _batch_ts).total_seconds() < 300:
        return _batch_data

    all_tickers = list(TICKER_INFO.keys()) + list(INDICES.keys())
    ticker_str = " ".join(all_tickers)

    logger.info(f"Batch downloading {len(all_tickers)} tickers...")
    try:
        df = yf.download(ticker_str, period="1y", group_by="ticker", progress=False, threads=True)
        if df is None or df.empty:
            return _batch_data

        result = {}
        for t in all_tickers:
            try:
                if len(all_tickers) == 1:
                    sub = df
                else:
                    sub = df[t] if t in df.columns.get_level_values(0) else None
                if sub is not None and not sub.empty:
                    sub = sub.dropna(subset=["Close"])
                    if len(sub) >= 20:
                        result[t] = sub
            except Exception:
                pass

        _batch_data = result
        _batch_ts = datetime.now()
        logger.info(f"Batch download complete: {len(result)} tickers loaded")
    except Exception as e:
        logger.error(f"Batch download failed: {e}")

    return _batch_data


def get_stock_data(ticker: str) -> Optional[pd.DataFrame]:
    """Get stock data from batch cache, fallback to individual fetch."""
    batch = _fetch_batch_prices()
    if ticker in batch:
        return batch[ticker]
    # Fallback
    cached = _get_cached("data", ticker)
    if cached is not None:
        return cached
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="1y", auto_adjust=True)
        if df.empty or len(df) < 20:
            return None
        _set_cached("data", ticker, df)
        return df
    except Exception:
        return None


# ── Technical Indicators ─────────────────────────────────────────────────────

def compute_sma(s, w):
    return s.rolling(window=w, min_periods=w).mean()

def compute_ema(s, span):
    return s.ewm(span=span, adjust=False).mean()

def compute_rsi(s, period=14):
    delta = s.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    ag = gain.rolling(period, min_periods=period).mean()
    al = loss.rolling(period, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_macd(s):
    ema12 = compute_ema(s, 12)
    ema26 = compute_ema(s, 26)
    ml = ema12 - ema26
    sl = compute_ema(ml, 9)
    return ml, sl, ml - sl

def compute_atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def compute_bollinger(s, w=20, sd=2.0):
    sma = compute_sma(s, w)
    std = s.rolling(w).std()
    return sma + sd * std, sma, sma - sd * std


# ── Stock Analysis ───────────────────────────────────────────────────────────

def analyze_stock(ticker: str) -> Optional[dict]:
    """Run quantitative analysis on a single stock."""
    df = get_stock_data(ticker)
    if df is None or len(df) < 50:
        return None

    close = df["Close"]
    volume = df["Volume"]
    price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2])

    sma20 = compute_sma(close, 20)
    sma50 = compute_sma(close, 50)
    n200 = min(200, len(close) - 1)
    sma200 = compute_sma(close, n200) if n200 >= 50 else sma50

    def sv(s): return float(s.iloc[-1]) if not pd.isna(s.iloc[-1]) else price
    sma20_val, sma50_val, sma200_val = sv(sma20), sv(sma50), sv(sma200)

    rsi = compute_rsi(close)
    rsi_val = float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

    macd_line, signal_line, macd_hist = compute_macd(close)
    macd_val = float(macd_line.iloc[-1]) if not pd.isna(macd_line.iloc[-1]) else 0
    signal_val = float(signal_line.iloc[-1]) if not pd.isna(signal_line.iloc[-1]) else 0
    hist_val = float(macd_hist.iloc[-1]) if not pd.isna(macd_hist.iloc[-1]) else 0
    prev_hist = float(macd_hist.iloc[-2]) if len(macd_hist) > 1 and not pd.isna(macd_hist.iloc[-2]) else 0

    avg_vol_20 = float(volume.rolling(20).mean().iloc[-1])
    vol_ratio = float(volume.iloc[-1]) / avg_vol_20 if avg_vol_20 > 0 else 1.0

    bb_upper, _, bb_lower = compute_bollinger(close)
    bb_u = float(bb_upper.iloc[-1]) if not pd.isna(bb_upper.iloc[-1]) else price * 1.05
    bb_l = float(bb_lower.iloc[-1]) if not pd.isna(bb_lower.iloc[-1]) else price * 0.95
    bb_width = (bb_u - bb_l) / price * 100 if price > 0 else 0

    atr = compute_atr(df)
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else 0
    atr_pct = atr_val / price * 100 if price > 0 else 0

    daily_return = ((price - prev_price) / prev_price * 100) if prev_price > 0 else 0

    def safe_ret(n):
        if len(close) > n:
            old = float(close.iloc[-n - 1])
            return ((price - old) / old * 100) if old > 0 else 0
        return 0

    ret_5d, ret_20d, ret_60d = safe_ret(5), safe_ret(20), safe_ret(60)

    # Scoring
    score = 50
    score += 8 if price > sma20_val else -8
    score += 10 if price > sma50_val else -10
    score += 12 if price > sma200_val else -12
    score += 8 if sma20_val > sma50_val else -8
    score += 8 if sma50_val > sma200_val else -8

    if 50 < rsi_val < 70: score += 8
    elif rsi_val >= 70: score -= 5
    elif 30 < rsi_val <= 50: score -= 6
    elif rsi_val <= 30: score += 5

    score += 8 if macd_val > signal_val else -8
    if hist_val > 0 and hist_val > prev_hist: score += 4
    elif hist_val < 0 and hist_val < prev_hist: score -= 4

    if vol_ratio > 1.2 and daily_return > 0: score += 6
    elif vol_ratio > 1.2 and daily_return < 0: score -= 6

    score += 4 if ret_20d > 5 else (-4 if ret_20d < -5 else 0)
    score += 4 if ret_60d > 10 else (-4 if ret_60d < -10 else 0)
    score = max(0, min(100, score))

    # Signal
    if score >= 75:   signal, sig_emoji, sig_color, desc = "STRONG BUY", "rocket", "emerald", "Super strong! Flying like a rocket!"
    elif score >= 60: signal, sig_emoji, sig_color, desc = "BUY", "bull", "green", "Looking good! The bull is charging!"
    elif score >= 45: signal, sig_emoji, sig_color, desc = "HOLD", "thinking", "amber", "Hmm, let's wait and watch."
    elif score >= 30: signal, sig_emoji, sig_color, desc = "SELL", "bear", "red", "The bear is here. Be careful!"
    else:             signal, sig_emoji, sig_color, desc = "STRONG SELL", "warning", "darkred", "Sliding down fast!"

    stars = min(5, max(1, round(score / 20)))

    if atr_pct > 3:     risk, risk_emoji = "High", "fire"
    elif atr_pct > 1.5: risk, risk_emoji = "Medium", "cloud"
    else:               risk, risk_emoji = "Low", "shield"

    sparkline = [round(float(x), 2) for x in close.tail(30).values]
    info = TICKER_INFO.get(ticker, {"name": ticker, "sector": "Other"})

    return {
        "ticker": ticker, "name": info["name"], "sector": info["sector"],
        "price": round(price, 2), "change_today": round(daily_return, 2),
        "change_5d": round(ret_5d, 2), "change_20d": round(ret_20d, 2), "change_60d": round(ret_60d, 2),
        "score": score, "signal": signal, "signal_emoji": sig_emoji, "signal_color": sig_color,
        "description": desc, "stars": stars,
        "rsi": round(rsi_val, 1), "macd_bullish": macd_val > signal_val,
        "above_sma200": price > sma200_val, "volume_ratio": round(vol_ratio, 2),
        "risk": risk, "risk_emoji": risk_emoji, "atr_pct": round(atr_pct, 2),
        "bb_width": round(bb_width, 2), "sparkline": sparkline,
        "sma20": round(sma20_val, 2), "sma50": round(sma50_val, 2), "sma200": round(sma200_val, 2),
    }


def analyze_index(ticker: str) -> Optional[dict]:
    df = get_stock_data(ticker)
    if df is None:
        return None

    close = df["Close"]
    price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) > 1 else price
    daily_return = ((price - prev_price) / prev_price * 100) if prev_price else 0

    def sr(n):
        if len(close) > n:
            old = float(close.iloc[-n - 1])
            return ((price - old) / old * 100) if old > 0 else 0
        return 0

    sma50 = compute_sma(close, 50)
    n200 = min(200, len(close) - 1)
    sma200 = compute_sma(close, n200) if n200 >= 50 else sma50
    rsi = compute_rsi(close)
    s50 = float(sma50.iloc[-1]) if not pd.isna(sma50.iloc[-1]) else price
    s200 = float(sma200.iloc[-1]) if not pd.isna(sma200.iloc[-1]) else price
    rv = float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50
    sparkline = [round(float(x), 2) for x in close.tail(60).values]

    if price > s50 and price > s200 and rv > 50: mood, me, md = "Happy", "sun", "The market is happy!"
    elif price > s200: mood, me, md = "Okay", "partly_sunny", "Doing okay, some clouds."
    elif price > s50:  mood, me, md = "Nervous", "cloud", "A bit nervous today."
    else:              mood, me, md = "Sad", "rain", "Feeling sad. Be careful!"

    return {
        "ticker": ticker, "name": INDICES.get(ticker, ticker), "price": round(price, 2),
        "change_today": round(daily_return, 2), "change_5d": round(sr(5), 2),
        "change_20d": round(sr(20), 2), "change_60d": round(sr(60), 2),
        "rsi": round(rv, 1), "above_sma50": price > s50, "above_sma200": price > s200,
        "mood": mood, "mood_emoji": me, "mood_desc": md, "sparkline": sparkline,
    }


# ── Sector / Portfolio ───────────────────────────────────────────────────────

def analyze_sector(sector, stock_results):
    ss = [s for s in stock_results if s["sector"] == sector]
    if not ss: return {"sector": sector, "score": 50, "signal": "HOLD", "stocks": []}
    avg = sum(s["score"] for s in ss) / len(ss)
    r20 = sum(s["change_20d"] for s in ss) / len(ss)
    if avg >= 65:   sig, col, emo = "HOT", "green", "fire_green"
    elif avg >= 50: sig, col, emo = "WARM", "amber", "sun"
    else:           sig, col, emo = "COLD", "blue", "snowflake"
    return {"sector": sector, "score": round(avg, 1), "signal": sig, "color": col, "emoji": emo,
            "avg_return_20d": round(r20, 2), "stock_count": len(ss),
            "buy_count": sum(1 for s in ss if s["score"] >= 60),
            "sell_count": sum(1 for s in ss if s["score"] < 40)}


def generate_portfolio(stock_results):
    buys = sorted([s for s in stock_results if s["score"] >= 60], key=lambda x: x["score"], reverse=True)
    portfolio, sc = [], {}
    for s in buys:
        sec = s["sector"]
        if sc.get(sec, 0) < 2:
            portfolio.append(s)
            sc[sec] = sc.get(sec, 0) + 1
        if len(portfolio) >= 10: break
    n = len(portfolio) or 1
    w = round(100 / n, 1)
    return {
        "stocks": [{"ticker": s["ticker"], "name": s["name"], "sector": s["sector"],
                     "score": s["score"], "signal": s["signal"], "weight": w,
                     "price": s["price"], "stars": s["stars"]} for s in portfolio],
        "total_stocks": len(portfolio),
        "sectors_covered": len(set(s["sector"] for s in portfolio)),
        "avg_score": round(sum(s["score"] for s in portfolio) / n, 1) if portfolio else 0,
    }


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/analyze")
async def full_analysis():
    """Run full market analysis — parallel stock analysis."""
    # Check full-result cache first
    cached = _get_cached("analyze", "full")
    if cached is not None:
        logger.info("Serving cached analysis")
        return JSONResponse(cached)

    logger.info("Starting full market analysis (parallel)...")

    # Step 1: Batch download all price data in one call
    _fetch_batch_prices()

    # Step 2: Analyze all stocks in parallel threads
    all_tickers = list(TICKER_INFO.keys())
    index_tickers = list(INDICES.keys())

    stock_results = []
    index_results = []

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        # Submit all stock + index analyses
        stock_futures = {executor.submit(analyze_stock, t): t for t in all_tickers}
        index_futures = {executor.submit(analyze_index, t): t for t in index_tickers}

        for f in as_completed(stock_futures):
            result = f.result()
            if result:
                stock_results.append(result)

        for f in as_completed(index_futures):
            result = f.result()
            if result:
                index_results.append(result)

    stock_results.sort(key=lambda x: x["score"], reverse=True)

    sector_results = sorted(
        [analyze_sector(s, stock_results) for s in STOCK_UNIVERSE],
        key=lambda x: x["score"], reverse=True
    )
    portfolio = generate_portfolio(stock_results)

    avg_score = sum(s["score"] for s in stock_results) / len(stock_results) if stock_results else 50
    bc = sum(1 for s in stock_results if s["score"] >= 60)
    sc = sum(1 for s in stock_results if s["score"] < 40)

    if avg_score >= 65:   mm, me, mc = "Party Time!", "party", "emerald"
    elif avg_score >= 55: mm, me, mc = "Happy Days", "sun", "green"
    elif avg_score >= 45: mm, me, mc = "Thinking...", "thinking", "amber"
    elif avg_score >= 35: mm, me, mc = "Be Careful", "cloud", "orange"
    else:                 mm, me, mc = "Hide & Wait", "rain", "red"

    result = {
        "timestamp": datetime.now().isoformat(),
        "market_summary": {"mood": mm, "mood_emoji": me, "mood_color": mc,
                           "avg_score": round(avg_score, 1), "total_stocks": len(stock_results),
                           "buy_count": bc, "sell_count": sc, "hold_count": len(stock_results) - bc - sc},
        "indices": index_results, "top_picks": stock_results[:5],
        "avoid": stock_results[-5:][::-1] if len(stock_results) >= 5 else [],
        "all_stocks": stock_results, "sectors": sector_results, "portfolio": portfolio,
    }
    _set_cached("analyze", "full", result)
    return JSONResponse(result)


@app.get("/api/stock/{ticker}")
async def single_stock(ticker: str):
    if not ticker.endswith(".NS"): ticker += ".NS"
    result = analyze_stock(ticker)
    if result is None:
        return JSONResponse({"error": f"Could not analyze {ticker}"}, status_code=404)
    return JSONResponse(result)


# ── Fundamentals ─────────────────────────────────────────────────────────────

def _safe_val(val):
    if val is None or (isinstance(val, float) and np.isnan(val)): return None
    if isinstance(val, (np.integer,)): return int(val)
    if isinstance(val, (np.floating,)): return round(float(val), 2)
    if isinstance(val, float): return round(val, 2)
    if isinstance(val, int): return val
    return None


def _extract_statement(df, key_map):
    if df is None or df.empty: return []
    results = []
    for col in df.columns:
        pl = col.strftime("%b %Y") if hasattr(col, "strftime") else str(col)
        row = {"period": pl}
        for dn, keys in key_map.items():
            val = None
            for k in keys:
                if k in df.index:
                    val = _safe_val(df.loc[k, col])
                    if val is not None: break
            row[dn] = val
        results.append(row)
    return results


def _add_computed_metrics(income_list, balance_list, cashflow_list):
    """Add computed per-period metrics to financial statement lists in-place."""
    # ── Income statement metrics ──
    for i, period in enumerate(income_list):
        rev = period.get("revenue")
        try:
            gp = period.get("gross_profit")
            period["gross_margin_pct"] = round(gp / rev * 100, 2) if rev and gp is not None else None
        except Exception:
            period["gross_margin_pct"] = None
        try:
            oi = period.get("operating_income")
            period["operating_margin_pct"] = round(oi / rev * 100, 2) if rev and oi is not None else None
        except Exception:
            period["operating_margin_pct"] = None
        try:
            ni = period.get("net_income")
            period["net_margin_pct"] = round(ni / rev * 100, 2) if rev and ni is not None else None
        except Exception:
            period["net_margin_pct"] = None
        try:
            eb = period.get("ebitda")
            period["ebitda_margin_pct"] = round(eb / rev * 100, 2) if rev and eb is not None else None
        except Exception:
            period["ebitda_margin_pct"] = None
        try:
            tax = period.get("tax")
            pti = period.get("pretax_income")
            period["tax_rate_pct"] = round(tax / pti * 100, 2) if pti and tax is not None else None
        except Exception:
            period["tax_rate_pct"] = None
        # Growth metrics (compare to next period in list since list is newest-first)
        if i < len(income_list) - 1:
            prev = income_list[i + 1]
            try:
                cr, pr = period.get("revenue"), prev.get("revenue")
                period["revenue_growth_pct"] = round((cr - pr) / abs(pr) * 100, 2) if pr and cr is not None else None
            except Exception:
                period["revenue_growth_pct"] = None
            try:
                cn, pn = period.get("net_income"), prev.get("net_income")
                period["net_income_growth_pct"] = round((cn - pn) / abs(pn) * 100, 2) if pn and cn is not None else None
            except Exception:
                period["net_income_growth_pct"] = None
            try:
                ce, pe = period.get("eps_diluted"), prev.get("eps_diluted")
                period["eps_growth_pct"] = round((ce - pe) / abs(pe) * 100, 2) if pe and ce is not None else None
            except Exception:
                period["eps_growth_pct"] = None
        else:
            period["revenue_growth_pct"] = None
            period["net_income_growth_pct"] = None
            period["eps_growth_pct"] = None

    # ── Balance sheet metrics ──
    for period in balance_list:
        try:
            ca, cl = period.get("current_assets"), period.get("current_liabilities")
            period["current_ratio"] = round(ca / cl, 2) if cl and ca is not None else None
        except Exception:
            period["current_ratio"] = None
        try:
            td, te = period.get("total_debt"), period.get("total_equity")
            period["debt_to_equity"] = round(td / te, 2) if te and td is not None else None
        except Exception:
            period["debt_to_equity"] = None
        try:
            tl, ta = period.get("total_liabilities"), period.get("total_assets")
            period["debt_to_assets_pct"] = round(tl / ta * 100, 2) if ta and tl is not None else None
        except Exception:
            period["debt_to_assets_pct"] = None
        try:
            te2, ta2 = period.get("total_equity"), period.get("total_assets")
            period["equity_ratio_pct"] = round(te2 / ta2 * 100, 2) if ta2 and te2 is not None else None
        except Exception:
            period["equity_ratio_pct"] = None
        try:
            cash, td2 = period.get("cash"), period.get("total_debt")
            period["cash_to_debt"] = round(cash / td2, 2) if td2 and cash is not None else None
        except Exception:
            period["cash_to_debt"] = None

    # ── Cashflow metrics ──
    # Build a lookup of income periods by period label for revenue matching
    income_by_period = {p.get("period"): p for p in income_list}
    for period in cashflow_list:
        plabel = period.get("period")
        inc_period = income_by_period.get(plabel, {})
        rev = inc_period.get("revenue")
        ocf = period.get("operating_cashflow")
        capex = period.get("capex")
        try:
            fcf = period.get("free_cashflow")
            period["fcf_margin_pct"] = round(fcf / rev * 100, 2) if rev and fcf is not None else None
        except Exception:
            period["fcf_margin_pct"] = None
        try:
            period["capex_to_revenue_pct"] = round(abs(capex) / rev * 100, 2) if rev and capex is not None else None
        except Exception:
            period["capex_to_revenue_pct"] = None
        try:
            period["capex_to_ocf_pct"] = round(abs(capex) / ocf * 100, 2) if ocf and capex is not None else None
        except Exception:
            period["capex_to_ocf_pct"] = None
        try:
            div = period.get("dividends_paid")
            period["dividend_payout_ocf_pct"] = round(abs(div) / ocf * 100, 2) if ocf and div is not None else None
        except Exception:
            period["dividend_payout_ocf_pct"] = None


def fetch_financials(ticker: str) -> dict:
    cached = _get_cached("financials", ticker)
    if cached is not None: return cached

    try:
        stock = yf.Ticker(ticker)
    except Exception:
        return {"income": [], "income_q": [], "balance": [], "balance_q": [],
                "cashflow": [], "cashflow_q": [], "health": {}}

    income_keys = {
        "revenue": ["Total Revenue", "Operating Revenue"],
        "cost_of_revenue": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
        "gross_profit": ["Gross Profit"],
        "operating_expense": ["Operating Expense", "Other Operating Expenses", "Total Expenses"],
        "operating_income": ["Operating Income", "EBIT"],
        "ebitda": ["EBITDA", "Normalized EBITDA"],
        "interest_expense": ["Interest Expense", "Interest Expense Non Operating"],
        "other_income": ["Other Non Operating Income Expenses"],
        "pretax_income": ["Pretax Income"],
        "tax": ["Tax Provision", "Income Tax Expense"],
        "net_income": ["Net Income", "Net Income Common Stockholders"],
        "minority_interest": ["Minority Interests"],
        "net_income_cont_ops": ["Net Income Continuous Operations", "Net Income From Continuing Operation Net Minority Interest"],
        "eps_basic": ["Basic EPS"],
        "eps_diluted": ["Diluted EPS"],
        "shares_basic": ["Basic Average Shares"],
        "shares_diluted": ["Diluted Average Shares"],
        "normalized_income": ["Normalized Income"],
    }
    balance_keys = {
        "total_assets": ["Total Assets"],
        "current_assets": ["Current Assets"],
        "cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
        "short_term_investments": ["Other Short Term Investments"],
        "receivables": ["Accounts Receivable", "Other Receivables"],
        "inventory": ["Inventory"],
        "other_current_assets": ["Other Current Assets", "Prepaid Assets"],
        "non_current_assets": ["Total Non Current Assets"],
        "net_ppe": ["Net PPE"],
        "goodwill": ["Goodwill"],
        "intangible_assets": ["Other Intangible Assets", "Goodwill And Other Intangible Assets"],
        "long_term_investments": ["Long Term Equity Investment", "Investmentin Financial Assets"],
        "current_liabilities": ["Current Liabilities"],
        "accounts_payable": ["Accounts Payable", "Payables"],
        "current_debt": ["Current Debt", "Current Debt And Capital Lease Obligation"],
        "total_non_current_liabilities": ["Total Non Current Liabilities Net Minority Interest"],
        "long_term_debt": ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
        "total_liabilities": ["Total Liabilities Net Minority Interest"],
        "total_equity": ["Stockholders Equity", "Total Stockholders Equity", "Total Equity Gross Minority Interest"],
        "retained_earnings": ["Retained Earnings"],
        "total_debt": ["Total Debt"],
        "net_debt": ["Net Debt"],
        "working_capital": ["Working Capital"],
        "tangible_book_value": ["Tangible Book Value"],
        "shares_issued": ["Share Issued", "Ordinary Shares Number"],
    }
    cashflow_keys = {
        "operating_cashflow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
        "depreciation_amortization": ["Depreciation And Amortization", "Depreciation Amortization Depletion"],
        "stock_based_compensation": ["Stock Based Compensation"],
        "deferred_tax": ["Deferred Tax", "Deferred Income Tax"],
        "change_in_working_capital": ["Change In Working Capital"],
        "change_in_receivables": ["Change In Receivables", "Changes In Account Receivables"],
        "change_in_inventory": ["Change In Inventory"],
        "change_in_payables": ["Change In Payable", "Change In Payables And Accrued Expense"],
        "taxes_paid": ["Taxes Refund Paid"],
        "interest_received": ["Interest Received Cfi"],
        "investing_cashflow": ["Investing Cash Flow", "Cash Flow From Continuing Investing Activities"],
        "capex": ["Capital Expenditure", "Purchase Of PPE"],
        "acquisitions": ["Purchase Of Business", "Net Business Purchase And Sale"],
        "investment_purchases": ["Purchase Of Investment"],
        "investment_sales": ["Sale Of Investment"],
        "financing_cashflow": ["Financing Cash Flow", "Cash Flow From Continuing Financing Activities"],
        "debt_repayment": ["Repayment Of Debt", "Long Term Debt Payments"],
        "dividends_paid": ["Cash Dividends Paid", "Common Stock Dividend Paid"],
        "stock_buyback": ["Repurchase Of Capital Stock", "Common Stock Payments"],
        "free_cashflow": ["Free Cash Flow"],
        "net_change_in_cash": ["Changes In Cash"],
        "end_cash_position": ["End Cash Position"],
    }

    def safe_extract(attr, keys):
        try:
            df = getattr(stock, attr, None)
            return _extract_statement(df, keys) if df is not None else []
        except Exception:
            return []

    # Fetch all 6 statements (annual + quarterly) — these are cached by yfinance internally
    income = safe_extract("income_stmt", income_keys)
    income_q = safe_extract("quarterly_income_stmt", income_keys)
    balance = safe_extract("balance_sheet", balance_keys)
    balance_q = safe_extract("quarterly_balance_sheet", balance_keys)
    cashflow = safe_extract("cashflow", cashflow_keys)
    cashflow_q = safe_extract("quarterly_cashflow", cashflow_keys)

    # Add computed metrics to each period
    _add_computed_metrics(income, balance, cashflow)
    _add_computed_metrics(income_q, balance_q, cashflow_q)

    # Health check
    health = {}
    try:
        if income and income[0].get("revenue") and income[0].get("net_income"):
            rev, ni = income[0]["revenue"], income[0]["net_income"]
            health["profit_margin"] = round(ni / rev * 100, 1) if rev else None
            health["profitable"] = ni > 0
        if len(income) >= 2 and income[0].get("revenue") and income[1].get("revenue"):
            r0, r1 = income[0]["revenue"], income[1]["revenue"]
            health["revenue_growth"] = round((r0 - r1) / abs(r1) * 100, 1) if r1 else None
        if balance and balance[0].get("total_debt") and balance[0].get("total_equity"):
            d, e = balance[0]["total_debt"] or 0, balance[0]["total_equity"] or 1
            health["debt_to_equity"] = round(d / e, 2) if e else None
            health["low_debt"] = (d / e) < 1 if e else None
        if balance and balance[0].get("current_assets") and balance[0].get("current_liabilities"):
            health["current_ratio"] = round((balance[0]["current_assets"] or 0) / (balance[0]["current_liabilities"] or 1), 2)
        if cashflow and cashflow[0].get("operating_cashflow"):
            health["positive_cashflow"] = cashflow[0]["operating_cashflow"] > 0
            if cashflow[0].get("free_cashflow"):
                health["free_cashflow_positive"] = cashflow[0]["free_cashflow"] > 0
    except Exception:
        pass

    result = {"income": income, "income_q": income_q, "balance": balance, "balance_q": balance_q,
              "cashflow": cashflow, "cashflow_q": cashflow_q, "health": health}
    _set_cached("financials", ticker, result)
    return result


def fetch_key_ratios(ticker: str) -> dict:
    cached = _get_cached("ratios", ticker)
    if cached is not None: return cached

    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        return {}

    def g(k, fb=None):
        v = info.get(k)
        return fb if v is None or (isinstance(v, float) and np.isnan(v)) else v

    r = {}
    # Valuation
    r["market_cap"] = g("marketCap"); r["enterprise_value"] = g("enterpriseValue")
    r["pe_trailing"] = _safe_val(g("trailingPE")); r["pe_forward"] = _safe_val(g("forwardPE"))
    r["pb_ratio"] = _safe_val(g("priceToBook")); r["ps_ratio"] = _safe_val(g("priceToSalesTrailing12Months"))
    r["ev_ebitda"] = _safe_val(g("enterpriseToEbitda")); r["ev_revenue"] = _safe_val(g("enterpriseToRevenue"))
    r["peg_ratio"] = _safe_val(g("pegRatio"))
    # Profitability
    r["roe"] = _safe_val(g("returnOnEquity")); r["roa"] = _safe_val(g("returnOnAssets"))
    r["gross_margin"] = _safe_val(g("grossMargins")); r["operating_margin"] = _safe_val(g("operatingMargins"))
    r["profit_margin"] = _safe_val(g("profitMargins")); r["ebitda_margins"] = _safe_val(g("ebitdaMargins"))
    # Growth
    r["revenue_growth"] = _safe_val(g("revenueGrowth")); r["earnings_growth"] = _safe_val(g("earningsGrowth"))
    r["earnings_quarterly_growth"] = _safe_val(g("earningsQuarterlyGrowth"))
    # Dividends
    r["dividend_yield"] = _safe_val(g("dividendYield")); r["dividend_rate"] = _safe_val(g("dividendRate"))
    r["payout_ratio"] = _safe_val(g("payoutRatio"))
    r["ex_dividend_date"] = None
    exd = g("exDividendDate")
    if exd:
        try: r["ex_dividend_date"] = datetime.fromtimestamp(exd).strftime("%d %b %Y") if isinstance(exd, (int, float)) else str(exd)
        except Exception: pass
    # Price
    r["price"] = _safe_val(g("currentPrice") or g("regularMarketPrice"))
    r["week_52_high"] = _safe_val(g("fiftyTwoWeekHigh")); r["week_52_low"] = _safe_val(g("fiftyTwoWeekLow"))
    r["fifty_day_avg"] = _safe_val(g("fiftyDayAverage")); r["two_hundred_day_avg"] = _safe_val(g("twoHundredDayAverage"))
    r["beta"] = _safe_val(g("beta")); r["book_value"] = _safe_val(g("bookValue"))
    # Per-share
    r["eps_trailing"] = _safe_val(g("trailingEps")); r["eps_forward"] = _safe_val(g("forwardEps"))
    r["revenue_per_share"] = _safe_val(g("revenuePerShare"))
    # Debt
    r["debt_to_equity"] = _safe_val(g("debtToEquity")); r["current_ratio"] = _safe_val(g("currentRatio"))
    r["quick_ratio"] = _safe_val(g("quickRatio"))
    # Cash
    r["total_cash"] = g("totalCash"); r["total_cash_per_share"] = _safe_val(g("totalCashPerShare"))
    r["total_debt"] = g("totalDebt"); r["free_cashflow"] = g("freeCashflow")
    r["operating_cashflow"] = g("operatingCashflow")
    # Other
    r["shares_outstanding"] = g("sharesOutstanding"); r["float_shares"] = g("floatShares")
    r["held_by_insiders"] = _safe_val(g("heldPercentInsiders"))
    r["held_by_institutions"] = _safe_val(g("heldPercentInstitutions"))
    r["target_mean_price"] = _safe_val(g("targetMeanPrice")); r["target_high_price"] = _safe_val(g("targetHighPrice"))
    r["target_low_price"] = _safe_val(g("targetLowPrice")); r["recommendation"] = g("recommendationKey")
    r["number_of_analysts"] = g("numberOfAnalystOpinions")
    # Additional info fields
    r["sector"] = g("sector")
    r["industry"] = g("industry")
    r["full_name"] = g("longName")
    r["website"] = g("website")
    r["avg_volume"] = g("averageVolume")
    r["avg_volume_10d"] = g("averageDailyVolume10Day")
    r["enterprise_to_revenue"] = _safe_val(g("enterpriseToRevenue"))
    r["total_revenue"] = g("totalRevenue")
    r["gross_profits"] = g("grossProfits")
    r["ebitda"] = g("ebitda")

    _set_cached("ratios", ticker, r)
    return r


def _fetch_yahoo_direct(ticker: str, interval: str = "1wk") -> Optional[pd.DataFrame]:
    """Fetch full history directly from Yahoo Finance API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": "max", "interval": interval}
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    try:
        resp = httpx.get(url, params=params, headers=headers, timeout=20)
        data = resp.json()
        if not data.get("chart", {}).get("result"): return None
        result = data["chart"]["result"][0]
        ts = result["timestamp"]
        q = result["indicators"]["quote"][0]
        df = pd.DataFrame({"Close": q.get("close"), "Open": q.get("open"), "High": q.get("high"),
                           "Low": q.get("low"), "Volume": q.get("volume")},
                          index=pd.to_datetime(ts, unit="s"))
        df.index.name = "Date"
        return df.dropna(subset=["Close"])
    except Exception as ex:
        logger.error(f"Direct Yahoo fetch failed for {ticker}: {ex}")
        return None


def fetch_full_history(ticker: str) -> dict:
    cached = _get_cached("history", ticker)
    if cached is not None: return cached

    df = _fetch_yahoo_direct(ticker, interval="1wk")
    if df is None or len(df) < 10:
        return {}

    close = df["Close"]
    first_date, last_date = df.index[0], df.index[-1]
    first_price, last_price = float(close.iloc[0]), float(close.iloc[-1])
    total_years = (last_date - first_date).days / 365.25

    ath, ath_date = float(close.max()), close.idxmax()
    atl, atl_date = float(close.min()), close.idxmin()
    total_return = ((last_price - first_price) / first_price * 100) if first_price > 0 else 0
    cagr = round(((last_price / first_price) ** (1 / total_years) - 1) * 100, 2) if total_years > 0 and first_price > 0 else None
    dd = round((last_price - ath) / ath * 100, 2) if ath > 0 else 0

    def period_return(years):
        target = last_date - pd.DateOffset(years=years)
        if target >= first_date:
            idx = close.index.get_indexer([target], method="nearest")[0]
            if 0 <= idx < len(close):
                old = float(close.iloc[idx])
                return round((last_price - old) / old * 100, 2) if old > 0 else None
        return None

    yearly_returns = []
    try:
        yr = close.resample("YE").last().pct_change() * 100
        yearly_returns = [{"year": dt.year, "return": round(float(r), 2)} for dt, r in yr.items() if not pd.isna(r)]
    except Exception: pass

    # Sample ~500 points for chart
    total_pts = len(close)
    step = max(1, total_pts // 500)
    sampled = close.iloc[::step]
    history_prices = [{"d": dt.strftime("%Y-%m-%d"), "p": round(float(p), 2)} for dt, p in sampled.items()]

    milestones = {}
    for label, years in [("1y", 1), ("3y", 3), ("5y", 5), ("10y", 10), ("15y", 15), ("20y", 20)]:
        target = last_date - pd.DateOffset(years=years)
        if target >= first_date:
            idx = close.index.get_indexer([target], method="nearest")[0]
            if 0 <= idx < len(close):
                old = float(close.iloc[idx])
                ret = round((last_price - old) / old * 100, 2) if old > 0 else None
                cagr_p = round(((last_price / old) ** (1 / years) - 1) * 100, 2) if old > 0 else None
                milestones[label] = {"price_then": round(old, 2), "return_pct": ret, "cagr": cagr_p}

    result = {
        "ipo_date": first_date.strftime("%d %b %Y"), "ipo_price": round(first_price, 2),
        "trading_since_years": round(total_years, 1), "total_trading_days": total_pts,
        "current_price": round(last_price, 2),
        "all_time_high": round(ath, 2), "all_time_high_date": ath_date.strftime("%d %b %Y"),
        "all_time_low": round(atl, 2), "all_time_low_date": atl_date.strftime("%d %b %Y"),
        "total_return_pct": round(total_return, 2), "cagr": cagr, "drawdown_from_ath": dd,
        "return_1y": period_return(1), "return_3y": period_return(3),
        "return_5y": period_return(5), "return_10y": period_return(10),
        "milestones": milestones, "yearly_returns": yearly_returns, "price_history": history_prices,
    }
    _set_cached("history", ticker, result)
    return result


@app.get("/api/financials/{ticker}")
async def stock_financials(ticker: str):
    """Get full fundamentals — parallel fetch of ratios + statements + history."""
    if not ticker.endswith(".NS"): ticker += ".NS"
    info = TICKER_INFO.get(ticker, {"name": ticker.replace(".NS", ""), "sector": "Other"})

    # Fetch all three in parallel
    with ThreadPoolExecutor(max_workers=3) as executor:
        f_fin = executor.submit(fetch_financials, ticker)
        f_rat = executor.submit(fetch_key_ratios, ticker)
        f_hist = executor.submit(fetch_full_history, ticker)

        fin = f_fin.result()
        ratios = f_rat.result()
        history = f_hist.result()

    return JSONResponse({
        "ticker": ticker, "name": info["name"], "sector": info["sector"],
        "ratios": ratios, "history": history, **fin,
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8777)
