"""Backtest the base-breakout signals on historical prices.

    python -m screener.backtest                # 10 years, S&P 1500, 8% stop / 20% target
    python -m screener.backtest --years 5 --stop 7 --target 25 --max-hold 126

Method (no look-ahead):
  1. Download daily prices (plus one warm-up year) for today's S&P 1500 members and SPY.
  2. Every 5th trading day, run the same detector the dashboard uses on the data up to that day and note
     any breakout in the previous 15 days.
  3. Re-run the detector on data ending on each breakout day. Only breakouts it reports that day count,
     exactly as the nightly scanner would have seen them. Entry is that day's close.
  4. Exit at -stop% (or the open, if it gaps below), +target% (or the open, if it gaps above), or after
     max-hold days. If both levels are touched on one day the stop is assumed first.
  5. Portfolio: 10 equal slots, actionable signals only (in buy zone, volume-confirmed, RS >= 70),
     strongest RS first when several arrive the same day.

Known biases: today's index members only (survivorship), fundamentals (C, A, I) not testable because
Yahoo has no point-in-time history; RS and market direction are rebuilt from prices.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import pickle
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from jinja2 import Environment, FileSystemLoader

from .data import UNIVERSE_FILE, yahoo_symbol
from .patterns import detect_base

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/backtest"
PRICE_CACHE = ROOT / "data/cache/bt_prices.pkl"
log = logging.getLogger("backtest")
STEP = 5
_PRICES: dict[str, pd.DataFrame] = {}


# ---------- data ----------
def load_prices(symbols: list[str], years: int, refresh: bool) -> dict[str, pd.DataFrame]:
    if PRICE_CACHE.exists() and not refresh:
        cached = pickle.loads(PRICE_CACHE.read_bytes())
        if cached.get("years") == years and set(symbols) <= set(cached["prices"]):
            log.info("prices: using cache from %s", cached["date"])
            return cached["prices"]
    start = (datetime.now() - timedelta(days=365 * (years + 1) + 30)).strftime("%Y-%m-%d")
    ysyms = sorted({yahoo_symbol(s) for s in symbols} | {"SPY"})
    out = {}
    for i in range(0, len(ysyms), 100):
        chunk = ysyms[i:i + 100]
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=start, interval="1d", group_by="ticker",
                                  auto_adjust=True, threads=True, progress=False)
                break
            except Exception as e:  # rate limit or network
                log.warning("download chunk %d failed (%s); retrying", i, e)
                time.sleep(30 * (attempt + 1))
        for s in chunk:
            try:
                df = raw[s].dropna(subset=["Close"])
            except KeyError:
                continue
            if len(df) > 300:
                out[s] = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        log.info("prices: %d/%d", min(i + 100, len(ysyms)), len(ysyms))
        time.sleep(2)
    PRICE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    PRICE_CACHE.write_bytes(pickle.dumps({"years": years, "date": time.strftime("%Y-%m-%d"), "prices": out}))
    return out


def rs_ratings(prices: dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """IBD-style RS rating (1-99) for every stock on every day, ranked within the universe."""
    closes = pd.DataFrame({s: df["Close"] for s, df in prices.items() if s != "SPY"}).reindex(dates)
    raw = (0.4 * closes.pct_change(63, fill_method=None) + 0.2 * closes.pct_change(126, fill_method=None)
           + 0.2 * closes.pct_change(189, fill_method=None) + 0.2 * closes.pct_change(252, fill_method=None))
    return (raw.rank(axis=1, pct=True) * 98 + 1).round()


def market_status(spy: pd.DataFrame) -> pd.Series:
    c, v = spy["Close"], spy["Volume"]
    d50, d200 = c.rolling(50).mean(), c.rolling(200).mean()
    dist = ((c.pct_change() <= -0.002) & (v > v.shift(1))).astype(int).rolling(25).sum()
    s = pd.Series("Market in correction", index=c.index)
    s[c > d200] = "Uptrend under pressure"
    s[(c > d50) & (c > d200) & (dist < 5)] = "Confirmed uptrend"
    return s


# ---------- signal scan ----------
def _scan_symbol(args) -> list[dict]:
    sym, start_date = args
    df = _PRICES[sym]
    idx = df.index
    first = max(260, int(idx.searchsorted(start_date)))
    candidates: dict[str, int] = {}
    for t in range(first, len(df), STEP):
        r = detect_base(df.iloc[:t + 1])
        if r.get("breakout_date") and r.get("breakout_days_ago", 99) <= 15:
            b = int(idx.searchsorted(pd.Timestamp(r["breakout_date"])))
            if b >= first:
                candidates[r["breakout_date"]] = b
    out = []
    for bdate, b in sorted(candidates.items()):
        r = detect_base(df.iloc[:b + 1])                       # what the scanner saw on breakout day
        if r.get("breakout_date") != bdate:
            continue
        r.pop("base_chart", None)
        out.append({"symbol": sym, "b": b, **r})
    return out


def scan(prices: dict[str, pd.DataFrame], start_date: pd.Timestamp, workers: int) -> list[dict]:
    global _PRICES
    _PRICES = prices
    syms = [s for s in prices if s != "SPY"]
    ctx = mp.get_context("fork")
    sigs: list[dict] = []
    t0 = time.time()
    with ctx.Pool(workers) as pool:
        for n, res in enumerate(pool.imap_unordered(_scan_symbol, [(s, start_date) for s in syms], chunksize=4), 1):
            sigs.extend(res)
            if n % 100 == 0:
                log.info("scanned %d/%d symbols, %d signals (%.0fs)", n, len(syms), len(sigs), time.time() - t0)
    return sigs


# ---------- outcomes ----------
def simulate(sig: dict, df: pd.DataFrame, stop: float, target: float, max_hold: int) -> dict:
    o, h, low, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    b = sig["b"]
    entry = c[b]
    sl, tp = entry * (1 - stop), entry * (1 + target)
    last = min(len(c) - 1, b + max_hold)
    exit_i, exit_px, reason = last, c[last], "Time"
    for i in range(b + 1, last + 1):
        if low[i] <= sl:
            exit_i, exit_px, reason = i, min(o[i], sl), "Stop"
            break
        if h[i] >= tp:
            exit_i, exit_px, reason = i, max(o[i], tp), "Target"
            break
    if reason == "Time" and last < b + max_hold:
        reason = "Open"                                         # still open at the end of the data
    return {"exit_i": exit_i, "exit_date": df.index[exit_i].strftime("%Y-%m-%d"), "exit_reason": reason,
            "ret": exit_px / entry - 1, "days": exit_i - b}


def enrich(sigs: list[dict], prices: dict, rs: pd.DataFrame, mkt: pd.Series, universe: pd.DataFrame,
           stop: float, target: float, max_hold: int) -> pd.DataFrame:
    spy = prices["SPY"]["Close"]
    idx_of = dict(zip(universe["symbol"].map(yahoo_symbol), universe["index"]))
    rows = []
    for s in sigs:
        df = prices[s["symbol"]]
        b, d = s["b"], df.index[s["b"]]
        c = df["Close"].to_numpy()
        row = {
            "symbol": s["symbol"], "index": idx_of.get(s["symbol"], ""), "date": d.strftime("%Y-%m-%d"),
            "pattern": s["base_pattern"], "weeks": s["base_weeks"], "depth": s["base_depth"],
            "pivot": s["pivot"], "entry": round(float(c[b]), 2),
            "pct_over_pivot": round((c[b] / s["pivot"] - 1) * 100, 2),
            "vol": s["breakout_vol"], "vol_ok": bool(s["breakout_vol_ok"]),
            "rs": float(rs.at[d, s["symbol"]]) if d in rs.index and pd.notna(rs.at[d, s["symbol"]]) else None,
            "market": mkt.get(d),
        }
        row["in_buy_zone"] = row["pct_over_pivot"] <= 5
        si = spy.index.searchsorted(d)
        for k, lab in ((21, "fwd_1m"), (63, "fwd_3m"), (126, "fwd_6m")):
            if b + k < len(c) and si + k < len(spy):
                row[lab] = round((c[b + k] / c[b] - 1) * 100, 2)
                row[lab + "_spy"] = round((spy.iloc[si + k] / spy.iloc[si] - 1) * 100, 2)
            else:
                row[lab] = row[lab + "_spy"] = None
        t = simulate(s, df, stop, target, max_hold)
        row.update({"exit_date": t["exit_date"], "exit_reason": t["exit_reason"],
                    "ret": round(t["ret"] * 100, 2), "days": t["days"]})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)
    out["actionable"] = out["in_buy_zone"] & out["vol_ok"] & (out["rs"].fillna(0) >= 70)
    return out


# ---------- stats ----------
def stats(df: pd.DataFrame) -> dict:
    closed = df[df["exit_reason"] != "Open"]
    r = closed["ret"]
    wins, losses = r[r > 0], r[r <= 0]
    ex3 = (df["fwd_3m"] - df["fwd_3m_spy"]).dropna()
    return {
        "trades": int(len(closed)), "open": int(len(df) - len(closed)),
        "win_rate": round(len(wins) / len(r) * 100, 1) if len(r) else None,
        "avg": round(r.mean(), 2) if len(r) else None,
        "median": round(r.median(), 2) if len(r) else None,
        "avg_win": round(wins.mean(), 2) if len(wins) else None,
        "avg_loss": round(losses.mean(), 2) if len(losses) else None,
        "profit_factor": round(wins.sum() / -losses.sum(), 2) if len(losses) and losses.sum() else None,
        "avg_days": round(closed["days"].mean(), 1) if len(closed) else None,
        "excess_3m": round(ex3.mean(), 2) if len(ex3) else None,
        "beat_spy_3m": round((ex3 > 0).mean() * 100, 1) if len(ex3) else None,
    }


def breakdowns(df: pd.DataFrame) -> list[dict]:
    bz = df[df["in_buy_zone"]]
    groups = [("All breakouts bought in the buy zone", "", bz),
              ("Actionable (volume-confirmed, RS ≥ 70)", "", bz[bz["actionable"]])]
    for col, title, d in (("pattern", "Pattern", bz), ("vol_ok", "Volume-confirmed", bz),
                          ("rs_bucket", "RS rating", bz.assign(rs_bucket=pd.cut(
                              bz["rs"], [0, 69.5, 89.5, 100], labels=["Under 70", "70–89", "90–99"]))),
                          ("market", "Market direction", bz), ("index", "Index", bz),
                          ("year", "Year", bz.assign(year=bz["date"].str[:4]))):
        for key, g in d.groupby(col, observed=True):
            label = {True: "Yes", False: "No"}.get(key, key) if col == "vol_ok" else key
            groups.append((str(label), title, g))
    groups.append(("Chased: bought more than 5% past the pivot", "Other", df[~df["in_buy_zone"]]))
    return [{"group": g, "section": sec, **stats(d)} for g, sec, d in groups if len(d)]


def portfolio(sigs: pd.DataFrame, prices: dict, start: pd.Timestamp, slots: int = 10) -> dict:
    spy = prices["SPY"]["Close"]
    dates = spy.index[spy.index >= start]
    todo = sigs[sigs["actionable"]].copy()
    todo["d"] = pd.to_datetime(todo["date"])
    todo["xd"] = pd.to_datetime(todo["exit_date"])
    by_day = {d: g.sort_values("rs", ascending=False) for d, g in todo.groupby("d")}
    closes = {s: prices[s]["Close"].reindex(dates).ffill() for s in todo["symbol"].unique()}
    cash, pos, eq, taken, invested_days = 1.0, [], [], 0, 0
    for d in dates:
        still = []
        for p in pos:
            if d >= p["xd"]:
                cash += p["alloc"] * (1 + p["ret"] / 100)
            else:
                still.append(p)
        pos = still
        value = cash + sum(p["alloc"] * closes[p["sym"]][d] / p["entry"] for p in pos)
        if d in by_day:
            for _, s in by_day[d].iterrows():
                if len(pos) >= slots or s["symbol"] in {p["sym"] for p in pos}:
                    continue
                alloc = min(cash, value / slots)
                if alloc <= 0:
                    break
                cash -= alloc
                pos.append({"sym": s["symbol"], "alloc": alloc, "entry": s["entry"], "ret": s["ret"], "xd": s["xd"]})
                taken += 1
        mtm = cash + sum(p["alloc"] * closes[p["sym"]][d] / p["entry"] for p in pos)
        eq.append(mtm)
        invested_days += bool(pos)
    eq = pd.Series(eq, index=dates)
    bench = spy.loc[dates] / spy.loc[dates].iloc[0]
    yrs = (dates[-1] - dates[0]).days / 365.25

    def cagr(s):
        return round((s.iloc[-1] ** (1 / yrs) - 1) * 100, 1)

    def mdd(s):
        return round(((s / s.cummax()) - 1).min() * 100, 1)

    weekly = eq.resample("W-FRI").last().dropna()
    wb = bench.resample("W-FRI").last().dropna()
    return {
        "trades": taken, "cagr": cagr(eq), "spy_cagr": cagr(bench), "max_dd": mdd(eq), "spy_max_dd": mdd(bench),
        "total": round((eq.iloc[-1] - 1) * 100, 1), "spy_total": round((bench.iloc[-1] - 1) * 100, 1),
        "exposure": round(invested_days / len(dates) * 100, 1),
        "curve": {"dates": [d.strftime("%Y-%m-%d") for d in weekly.index],
                  "strategy": [round(float(x) * 100, 1) for x in weekly],
                  "spy": [round(float(x) * 100, 1) for x in wb.reindex(weekly.index).ffill()]},
    }


# ---------- report ----------
SIG_COLS = ["symbol", "index", "date", "pattern", "weeks", "depth", "pivot", "entry", "pct_over_pivot", "vol",
            "vol_ok", "rs", "market", "actionable", "exit_date", "exit_reason", "ret", "days", "fwd_3m", "fwd_3m_spy"]


def render_report(summary: dict, df: pd.DataFrame) -> None:
    """Report page with signals stored column-wise (about a third of the size of a list of objects)."""
    cols = json.loads(df[SIG_COLS].to_json(orient="split", index=False))
    payload = {**summary, "signals": {"cols": cols["columns"], "rows": cols["data"]}}
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True)
    html = env.get_template("backtest.html.j2").render(
        data_json=json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"))
    (OUT / "report.html").write_text(html)
    log.info("wrote %s (%.1f MB)", OUT / "report.html", len(html) / 1e6)


# ---------- main ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--stop", type=float, default=8.0, help="stop loss, %% below entry")
    ap.add_argument("--target", type=float, default=20.0, help="profit target, %% above entry")
    ap.add_argument("--max-hold", type=int, default=126, help="trading days")
    ap.add_argument("--limit", type=int, help="only the first N symbols (quick test)")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--refresh-prices", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="rebuild report.html from the saved results")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.render_only:
        render_report(json.loads((OUT / "summary.json").read_text()), pd.read_csv(OUT / "signals.csv"))
        return
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    universe = pd.read_csv(UNIVERSE_FILE)
    syms = universe["symbol"].tolist()[: args.limit] if args.limit else universe["symbol"].tolist()
    prices = load_prices(syms, args.years, args.refresh_prices)
    if args.limit:
        keep = {yahoo_symbol(s) for s in syms} | {"SPY"}
        prices = {s: df for s, df in prices.items() if s in keep}
    spy = prices["SPY"]
    start = spy.index[0] + pd.Timedelta(days=365)
    log.info("backtest %s → %s on %d stocks", start.date(), spy.index[-1].date(), len(prices) - 1)

    sigs = scan(prices, start, args.workers)
    rs = rs_ratings(prices, spy.index)
    mkt = market_status(spy)
    df = enrich(sigs, prices, rs, mkt, universe, args.stop / 100, args.target / 100, args.max_hold)
    log.info("signals: %d (%d in buy zone, %d actionable)", len(df), df["in_buy_zone"].sum(), df["actionable"].sum())

    summary = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "params": {"years": args.years, "stop": args.stop, "target": args.target, "max_hold": args.max_hold,
                   "start": start.strftime("%Y-%m-%d"), "end": spy.index[-1].strftime("%Y-%m-%d"),
                   "stocks": len(prices) - 1, "slots": 10},
        "counts": {"signals": int(len(df)), "in_buy_zone": int(df["in_buy_zone"].sum()),
                   "actionable": int(df["actionable"].sum())},
        "groups": breakdowns(df),
        "portfolio": portfolio(df, prices, start),
        "exits": df[df["in_buy_zone"]]["exit_reason"].value_counts().to_dict(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "signals.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    render_report(summary, df)
    p = summary["portfolio"]
    log.info("portfolio: CAGR %s%% vs SPY %s%%, max drawdown %s%% vs %s%%, %d trades",
             p["cagr"], p["spy_cagr"], p["max_dd"], p["spy_max_dd"], p["trades"])


if __name__ == "__main__":
    main()
