"""Data layer: universe, daily prices, and per-ticker fundamentals from Yahoo Finance (yfinance).

Kept behind small functions so another source (e.g. a Finviz Elite CSV export) can be swapped in.
"""
from __future__ import annotations

import io
import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

log = logging.getLogger(__name__)

SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
WIKI_LIST = "https://en.wikipedia.org/wiki/List_of_S%26P_{n}_companies"
UNIVERSE_FILE = Path("data/universe.csv")   # last good member list, used if a source is down
CACHE_DIR = Path("data/cache")
INDEXES = {"sp500": ["S&P 500"], "sp1500": ["S&P 500", "S&P 400", "S&P 600"]}


def _fetch_index(index: str) -> pd.DataFrame:
    if index == "S&P 500":
        resp = requests.get(SP500_CSV, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
    else:
        resp = requests.get(WIKI_LIST.format(n=index.split()[-1]), timeout=30,
                            headers={"User-Agent": "stock-screens/1.0 (personal research)"})
        resp.raise_for_status()
        df = next(t for t in pd.read_html(io.StringIO(resp.text)) if "Symbol" in t.columns)
    df = df.rename(columns={"Symbol": "symbol", "Security": "name", "GICS Sector": "sector",
                            "GICS Sub-Industry": "sub_industry"})[["symbol", "name", "sector", "sub_industry"]]
    df["index"] = index
    if len(df) < 300:
        raise ValueError(f"{index}: only {len(df)} members parsed")
    return df


def load_universe(cfg: dict) -> pd.DataFrame:
    """Return DataFrame with columns: symbol, name, sector, sub_industry, index, in_sp500, on_watchlist."""
    watch = [t.upper() for t in cfg.get("watchlist", [])]
    saved = pd.read_csv(UNIVERSE_FILE) if UNIVERSE_FILE.exists() else pd.DataFrame(columns=["index"])
    parts = []
    for index in INDEXES.get(cfg.get("universe", "sp1500"), []):
        try:
            parts.append(_fetch_index(index))
        except Exception as e:
            old = saved[saved["index"] == index]
            log.warning("could not load %s list (%s); using saved list of %d", index, e, len(old))
            parts.append(old)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["symbol", "name", "sector", "sub_industry", "index"])
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates("symbol")
    if len(df):
        UNIVERSE_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(UNIVERSE_FILE, index=False)
    extra = [{"symbol": t, "name": t, "sector": None, "sub_industry": None, "index": "Watchlist"}
             for t in watch if t not in set(df["symbol"])]
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True).reset_index(drop=True)
    df["in_sp500"] = df["index"] == "S&P 500"
    df["on_watchlist"] = df["symbol"].isin(watch)
    log.info("universe: %s", df["index"].value_counts().to_dict())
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
    if out:  # drop symbols whose prices stopped (delisted / acquired but still on a stale member list)
        latest = max(df.index[-1] for df in out.values())
        out = {s: df for s, df in out.items() if (latest - df.index[-1]).days <= 7}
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


class Throttle:
    """Spaces out requests across all worker threads and pauses everyone after a rate-limit reply."""

    def __init__(self, delay: float):
        self.delay = delay
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.delay * random.uniform(0.8, 1.3)
        if start > now:
            time.sleep(start - now)

    def cooldown(self, seconds: float) -> None:
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + seconds)


INFO_KEYS = ("longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
             "trailingEps", "forwardEps", "earningsGrowth", "earningsQuarterlyGrowth",
             "revenueGrowth", "debtToEquity", "dividendYield", "dividendRate", "returnOnEquity",
             "heldPercentInstitutions", "priceToBook", "totalCash", "totalDebt",
             "sharesOutstanding", "currentPrice", "pegRatio", "trailingPegRatio")


def _is_rate_limit(e: Exception) -> bool:
    return "RateLimit" in type(e).__name__ or "Too Many Requests" in str(e) or "429" in str(e)


def _fetch_one(sym: str, throttle: Throttle, retries: int = 4) -> dict | None:
    ysym = yahoo_symbol(sym)
    for attempt in range(retries):
        try:
            t = yf.Ticker(ysym)
            throttle.wait()
            info = t.info or {}
            if len(info) < 5:  # Yahoo sometimes answers a throttled request with an almost empty body
                raise RuntimeError("Too Many Requests (empty info)")
            throttle.wait()
            q = _eps_row(t.quarterly_income_stmt)
            throttle.wait()
            a = _eps_row(t.income_stmt)
            return {
                "info": {k: info.get(k) for k in INFO_KEYS},
                "q_eps": {str(k.date()): float(v) for k, v in q.items()} if q is not None else {},
                "a_eps": {str(k.date()): float(v) for k, v in a.items()} if a is not None else {},
                "fetched": time.strftime("%Y-%m-%d"),
            }
        except Exception as e:
            if _is_rate_limit(e):
                pause = min(30 * 2 ** attempt, 240)
                log.warning("rate limited on %s (attempt %d); pausing all requests %ds", sym, attempt + 1, pause)
                throttle.cooldown(pause)
            else:
                log.warning("fundamentals %s attempt %d failed: %s", sym, attempt + 1, e)
                time.sleep(2 * (attempt + 1))
    return None


def _run_pass(symbols: list[str], workers: int, delay: float, label: str) -> dict[str, dict]:
    throttle, out = Throttle(delay), {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, s, throttle): s for s in symbols}
        for n, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res is not None:
                out[futs[f]] = res
            if n % 50 == 0:
                log.info("fundamentals %s: %d/%d", label, n, len(symbols))
    return out


def fetch_fundamentals(symbols: list[str], workers: int = 2, delay: float = 0.4,
                       retry_pause: int = 90, max_refresh: int | None = None) -> tuple[dict[str, dict], dict]:
    """Fetch fundamentals slowly enough to stay under Yahoo's limits.

    Stocks with no cached copy are always fetched. Of the rest, up to `max_refresh` are refreshed each
    run, oldest first, so a large universe is refreshed on a rotation. (Price-driven numbers such as
    P/E and market cap are recomputed from each day's close, so they never go stale.)
    Pass 1 uses `workers` threads with at least `delay` seconds between requests; failures are retried
    one at a time, twice as slowly, after `retry_pause`; anything still failing keeps its cached copy.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "fundamentals.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    today = time.strftime("%Y-%m-%d")

    new = [s for s in symbols if s not in cache]
    due = sorted((s for s in symbols if s in cache and cache[s].get("fetched", "") < today),
                 key=lambda s: cache[s].get("fetched", ""))
    todo = new + (due if max_refresh is None else due[:max_refresh])
    log.info("fundamentals: %d new, %d of %d cached due for refresh", len(new), len(todo) - len(new), len(due))

    out = _run_pass(todo, workers, delay, "pass 1")
    failed = [s for s in todo if s not in out]
    if failed:
        log.info("fundamentals: %d failed in pass 1; retrying one at a time after %ds", len(failed), retry_pause)
        time.sleep(retry_pause)
        out.update(_run_pass(failed, 1, delay * 2, "pass 2"))

    cache.update(out)
    cache_file.write_text(json.dumps(cache))
    fetched, failed_now = len(out), [s for s in todo if s not in out]
    missing = []
    for s in symbols:
        if s not in out:
            if s in cache:
                out[s] = cache[s]
            else:
                missing.append(s)
    dates = sorted(v.get("fetched", today) for k, v in out.items())
    oldest = (pd.Timestamp(today) - pd.Timestamp(dates[0])).days if dates else 0
    stats = {"fetched": fetched, "failed": len(failed_now), "from_cache": len(symbols) - fetched - len(missing),
             "missing": len(missing), "oldest_days": oldest}
    log.info("fundamentals: %s; missing: %s", stats, " ".join(missing[:30]) or "none")
    return out, stats


def num(x) -> float | None:
    """Coerce to a finite float or None."""
    try:
        f = float(x)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None
