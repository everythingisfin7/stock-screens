"""Turn raw prices + fundamentals into one flat metrics row per ticker."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import num, yahoo_symbol
from .patterns import detect_base

CYCLICAL_SECTORS = {"Energy", "Materials"}
CYCLICAL_KEYWORDS = ("Automobile", "Automotive", "Airlines", "Homebuilding", "Steel", "Construction Machinery",
                     "Agricultural & Farm Machinery", "Hotels", "Cruise", "Trucking", "Rail",
                     "Paper", "Commodity Chemicals", "Copper", "Aluminum")


def price_metrics(df: pd.DataFrame) -> dict:
    close, vol = df["Close"].dropna(), df["Volume"].fillna(0)
    last = float(close.iloc[-1])
    win = close.iloc[-252:]
    hi52 = float(win.max())
    lo52 = float(win.min())
    dma50 = float(close.iloc[-50:].mean()) if len(close) >= 50 else None
    dma200 = float(close.iloc[-200:].mean()) if len(close) >= 200 else None

    def ret(n):
        return float(close.iloc[-1] / close.iloc[-n - 1] - 1) if len(close) > n else None

    r3, r6, r9, r12 = ret(63), ret(126), ret(189), ret(252)
    # IBD-style weighting: most recent quarter counts double
    parts = [(r3, .4), (r6, .2), (r9, .2), (r12, .2)]
    rs_raw = sum(r * w for r, w in parts) if all(r is not None for r, _ in parts) else None

    chg = close.diff().iloc[-50:]
    v50 = vol.iloc[-50:]
    up_v, down_v = v50[chg > 0].sum(), v50[chg < 0].sum()
    avg_vol50 = float(v50.mean()) if len(v50) else None
    return {
        "price": round(last, 2),
        "high_52w": round(hi52, 2),
        "low_52w": round(lo52, 2),
        "pct_off_high": round((1 - last / hi52) * 100, 1) if hi52 else None,
        "dma50": dma50, "dma200": dma200,
        "above_50dma": dma50 is not None and last > dma50,
        "above_200dma": dma200 is not None and last > dma200,
        "ret_3m": r3, "ret_12m": r12,
        "rs_raw": rs_raw,
        "updown_vol": round(float(up_v / down_v), 2) if down_v > 0 else None,
        "rel_volume": round(float(vol.iloc[-1] / avg_vol50), 2) if avg_vol50 else None,
        "spark": [round(float(x), 2) for x in close.iloc[-126::3]],  # ~6 months, every 3rd day
    }


def eps_metrics(fund: dict) -> dict:
    q = pd.Series(fund.get("q_eps", {}), dtype=float).sort_index()
    a = pd.Series(fund.get("a_eps", {}), dtype=float).sort_index()
    info = fund.get("info", {})

    q_yoy = None
    if len(q) >= 5 and q.iloc[-5] > 0:
        q_yoy = (q.iloc[-1] / q.iloc[-5] - 1) * 100
    elif num(info.get("earningsQuarterlyGrowth")) is not None:
        q_yoy = num(info["earningsQuarterlyGrowth"]) * 100

    a_cagr, a_years = None, 0
    a = a.iloc[-4:]
    if len(a) >= 2 and a.iloc[0] > 0 and a.iloc[-1] > 0:
        a_years = len(a) - 1
        a_cagr = ((a.iloc[-1] / a.iloc[0]) ** (1 / a_years) - 1) * 100
    a_rising = bool(len(a) >= 3 and (a.diff().dropna() > 0).all())
    eps_fell_hard = bool(len(a) >= 2 and a.max() > 0 and a.iloc[-1] < 0.5 * a.max())
    return {
        "eps_q_yoy": round(q_yoy, 1) if q_yoy is not None else None,
        "eps_cagr": round(a_cagr, 1) if a_cagr is not None else None,
        "eps_cagr_years": a_years,
        "eps_annual_rising": a_rising,
        "eps_fell_hard": eps_fell_hard,
        "eps_history": [round(float(x), 2) for x in a.values],
    }


def build_metrics(universe: pd.DataFrame, prices: dict, funds: dict) -> pd.DataFrame:
    rows = []
    for _, u in universe.iterrows():
        sym = u["symbol"]
        px = prices.get(yahoo_symbol(sym))
        f = funds.get(sym)
        if px is None or f is None:
            continue
        info = f["info"]
        row = {"symbol": sym, "name": info.get("longName") or u["name"],
               "sector": u["sector"] or info.get("sector"),
               "sub_industry": u["sub_industry"] or info.get("industry"),
               "index": u["index"], "in_sp500": bool(u["in_sp500"]), "on_watchlist": bool(u["on_watchlist"]),
               "fund_date": f.get("fetched"), "fund_stale": bool(f.get("stale"))}
        row.update(price_metrics(px))
        row.update(detect_base(px))
        row.update(eps_metrics(f))
        price = row["price"]
        # Price-driven ratios use today's close, so rotating fundamentals refreshes never make them stale
        shares, teps = num(info.get("sharesOutstanding")), num(info.get("trailingEps"))
        ymcap, yprice = num(info.get("marketCap")), num(info.get("currentPrice"))
        # scale Yahoo's market cap (which counts every share class) by the move since it was fetched
        mcap = ymcap * price / yprice if ymcap and yprice and price else (shares * price if shares and price else ymcap)
        pe = price / teps if teps and teps > 0 and price else None
        dte = num(info.get("debtToEquity"))
        div_rate = num(info.get("dividendRate"))
        dy = (div_rate / price * 100) if div_rate and price else (num(info.get("dividendYield")) or 0.0)
        cash, debt = num(info.get("totalCash")) or 0, num(info.get("totalDebt")) or 0
        row.update({
            "market_cap_b": round(mcap / 1e9, 1) if mcap else None,
            "pe": round(pe, 1) if pe else None,
            "forward_pe": round(num(info.get("forwardPE")), 1) if num(info.get("forwardPE")) else None,
            "trailing_eps": num(info.get("trailingEps")),
            "debt_to_equity": round(dte / 100, 2) if dte is not None else None,
            "div_yield": round(dy, 2),
            "roe": round(num(info.get("returnOnEquity")) * 100, 1) if num(info.get("returnOnEquity")) is not None else None,
            "inst_pct": round(num(info.get("heldPercentInstitutions")) * 100, 1) if num(info.get("heldPercentInstitutions")) is not None else None,
            "rev_growth": round(num(info.get("revenueGrowth")) * 100, 1) if num(info.get("revenueGrowth")) is not None else None,
            "price_to_book": num(info.get("priceToBook")),
            "net_cash_pct_mcap": round((cash - debt) / mcap * 100, 1) if mcap else None,
        })
        sector, sub = row["sector"] or "", row["sub_industry"] or ""
        row["is_cyclical"] = sector in CYCLICAL_SECTORS or any(k in sub for k in CYCLICAL_KEYWORDS)
        rows.append(row)
    df = pd.DataFrame(rows)
    # RS rating: percentile of weighted 12-month performance across the universe (1-99)
    rank = df["rs_raw"].rank(pct=True)
    df["rs_rating"] = (rank * 98 + 1).round().astype("Int64")
    return df


def market_direction(spy: pd.DataFrame) -> dict:
    """CAN SLIM 'M': S&P 500 trend + distribution-day count over the last 25 sessions."""
    c, v = spy["Close"], spy["Volume"]
    last = float(c.iloc[-1])
    d50, d200 = float(c.iloc[-50:].mean()), float(c.iloc[-200:].mean())
    pct = c.pct_change()
    dist = ((pct <= -0.002) & (v > v.shift(1))).iloc[-25:]
    n_dist = int(dist.sum())
    if last > d50 and last > d200 and n_dist < 5:
        status, ok = "Confirmed uptrend", True
    elif last > d200:
        status, ok = "Uptrend under pressure", True
    else:
        status, ok = "Market in correction", False
    tail = spy.iloc[-252:]
    return {
        "status": status, "ok": ok, "price": round(last, 2),
        "dma50": round(d50, 2), "dma200": round(d200, 2),
        "distribution_days": n_dist,
        "ret_ytd": round(float(c.iloc[-1] / c[c.index.year == c.index[-1].year].iloc[0] - 1) * 100, 1),
        "series": {
            "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
            "close": [round(float(x), 2) for x in tail["Close"]],
            "dma50": [round(float(x), 2) if not np.isnan(x) else None
                      for x in c.rolling(50).mean().iloc[-252:]],
            "dma200": [round(float(x), 2) if not np.isnan(x) else None
                       for x in c.rolling(200).mean().iloc[-252:]],
        },
    }
