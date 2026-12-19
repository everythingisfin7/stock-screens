"""Data layer: universe, daily prices, and per-ticker fundamentals from Yahoo Finance (yfinance).

Kept behind small functions so another source (e.g. a Finviz Elite CSV export) can be swapped in.
"""
from __future__ import annotations

import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

log = logging.getLogger(__name__)

SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
CACHE_DIR = Path("data/cache")


def load_universe(cfg: dict) -> pd.DataFrame:
    """Return DataFrame with columns: symbol, name, sector, sub_industry."""
    watch = [t.upper() for t in cfg.get("watchlist", [])]
    rows = []
    if cfg.get("universe", "sp500") == "sp500":
        resp = requests.get(SP500_CSV, timeout=30)
        resp.raise_for_status()
        sp = pd.read_csv(io.StringIO(resp.text))
        for _, r in sp.iterrows():
            rows.append({"symbol": r["Symbol"], "name": r["Security"],
                         "sector": r["GICS Sector"], "sub_industry": r["GICS Sub-Industry"]})
    known = {r["symbol"] for r in rows}
    for t in watch:
        if t not in known:
            rows.append({"symbol": t, "name": t, "sector": None, "sub_industry": None})
    df = pd.DataFrame(rows).drop_duplicates("symbol").reset_index(drop=True)
    df["in_sp500"] = df["symbol"].isin(known)
    df["on_watchlist"] = df["symbol"].isin(watch)
    return df


def yahoo_symbol(sym: str) -> str:
    return sym.replace(".", "-")  # BRK.B -> BRK-B


def download_prices(symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    """Daily OHLCV for each symbol (plus SPY as the market proxy)."""
    ysyms = sorted({yahoo_symbol(s) for s in symbols} | {"SPY"})
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(ysyms), 200):
        chunk = ysyms[i:i + 200]
        raw = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                          auto_adjust=True, threads=True, progress=False)
        for s in chunk:
            try:
                df = raw[s].dropna(how="all") if len(chunk) > 1 else raw.dropna(how="all")
            except KeyError:
                continue
            if len(df) > 30:
                out[s] = df
    log.info("prices: %d/%d symbols", len(out), len(ysyms))
    return out


def _eps_row(stmt: pd.DataFrame) -> pd.Series | None:
    if stmt is None or stmt.empty:
        return None
    for key in ("Diluted EPS", "Basic EPS"):
        if key in stmt.index:
            s = pd.to_numeric(stmt.loc[key], errors="coerce").dropna()
            return s.sort_index()  # oldest -> newest
    return None


def _fetch_one(sym: str, retries: int = 3) -> dict | None:
    ysym = yahoo_symbol(sym)
    for attempt in range(retries):
        try:
            t = yf.Ticker(ysym)
            info = t.info or {}
            q = _eps_row(t.quarterly_income_stmt)
            a = _eps_row(t.income_stmt)
            return {
                "info": {k: info.get(k) for k in (
                    "longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
                    "trailingEps", "forwardEps", "earningsGrowth", "earningsQuarterlyGrowth",
                    "revenueGrowth", "debtToEquity", "dividendYield", "dividendRate", "returnOnEquity",
                    "heldPercentInstitutions", "priceToBook", "totalCash", "totalDebt",
                    "sharesOutstanding", "currentPrice", "pegRatio", "trailingPegRatio")},
                "q_eps": {str(k.date()): float(v) for k, v in q.items()} if q is not None else {},
                "a_eps": {str(k.date()): float(v) for k, v in a.items()} if a is not None else {},
                "fetched": time.strftime("%Y-%m-%d"),
            }
        except Exception as e:  # network hiccups / rate limits
            log.warning("fundamentals %s attempt %d failed: %s", sym, attempt + 1, e)
            time.sleep(2 * (attempt + 1))
    return None


def fetch_fundamentals(symbols: list[str], workers: int = 6) -> dict[str, dict]:
    """Fetch fundamentals for all symbols; falls back to the last cached copy on failure."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "fundamentals.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, s): s for s in symbols}
        for n, f in enumerate(as_completed(futs), 1):
            s = futs[f]
            res = f.result()
            if res is None and s in cache:
                res = cache[s]
            if res is not None:
                out[s] = res
            if n % 50 == 0:
                log.info("fundamentals: %d/%d", n, len(symbols))
    cache.update(out)
    cache_file.write_text(json.dumps(cache))
    return out


def num(x) -> float | None:
    """Coerce to a finite float or None."""
    try:
        f = float(x)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None
