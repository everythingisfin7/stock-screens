"""Peter Lynch and CAN SLIM screens. Each returns per-check booleans so the dashboard can show why."""
from __future__ import annotations

import pandas as pd


def _ok(x, cond) -> bool | None:
    """None when the input is missing, so 'unknown' is never shown as a pass or a fail."""
    return None if x is None or pd.isna(x) else bool(cond(x))


def lynch_category(r: pd.Series) -> str:
    g = r["eps_cagr"]
    if (r["trailing_eps"] is not None and r["trailing_eps"] <= 0) or \
            (r["eps_fell_hard"] and (r["eps_q_yoy"] or 0) > 0):
        return "Turnaround"
    if (r["price_to_book"] is not None and 0 < r["price_to_book"] < 1) or \
            (r["net_cash_pct_mcap"] is not None and r["net_cash_pct_mcap"] > 30):
        return "Asset play"
    if r["is_cyclical"]:
        return "Cyclical"
    if g is None or pd.isna(g):
        return "Unclassified"
    if g >= 20:
        return "Fast grower"
    if g >= 6:
        return "Stalwart"
    return "Slow grower"


def apply_lynch(df: pd.DataFrame, c: dict) -> pd.DataFrame:
    df = df.copy()
    df["lynch_category"] = df.apply(lynch_category, axis=1)
    g, pe = df["eps_cagr"], df["pe"]
    valid = g.notna() & (g > 0) & pe.notna() & (pe > 0)
    df["peg"] = (pe / g).where(valid).round(2)
    df["lynch_ratio"] = ((g + df["div_yield"]) / pe).where(valid).round(2)
    checks = {
        "growth": lambda r: _ok(r["eps_cagr"], lambda x: c["min_growth"] <= x <= c["max_growth"]),
        "peg": lambda r: _ok(r["peg"], lambda x: x <= c["max_peg"]),
        "lynch_ratio": lambda r: _ok(r["lynch_ratio"], lambda x: x >= c["min_lynch_ratio"]),
        "debt": lambda r: _ok(r["debt_to_equity"], lambda x: x <= c["max_debt_to_equity"]),
        "net_cash": lambda r: _ok(r["net_cash_pct_mcap"], lambda x: x > 0),
        "size": lambda r: _ok(r["market_cap_b"], lambda x: x >= c["min_market_cap_b"]),
    }
    for k, fn in checks.items():
        df[f"ly_{k}"] = df.apply(fn, axis=1)
    must = ["ly_growth", "ly_peg", "ly_debt", "ly_size"]
    df["lynch_score"] = df[[f"ly_{k}" for k in checks]].apply(lambda s: int((s == True).sum()), axis=1)  # noqa: E712
    df["lynch_pass"] = df[must].apply(lambda s: bool((s == True).all()), axis=1) & \
        df["lynch_category"].isin(["Fast grower", "Stalwart"])  # noqa: E712
    return df


def apply_canslim(df: pd.DataFrame, c: dict, market_ok: bool) -> pd.DataFrame:
    df = df.copy()
    checks = {
        "C": lambda r: _ok(r["eps_q_yoy"], lambda x: x >= c["c_min_quarterly_eps_growth"]),
        "A": lambda r: None if r["eps_cagr"] is None or pd.isna(r["eps_cagr"]) else bool(
            r["eps_cagr"] >= c["a_min_annual_eps_growth"]
            and (r["roe"] is None or pd.isna(r["roe"]) or r["roe"] >= c["a_min_roe"])),
        "N": lambda r: _ok(r["pct_off_high"], lambda x: x <= c["n_max_pct_off_high"]),
        "S": lambda r: _ok(r["updown_vol"], lambda x: x >= c["s_min_updown_volume"]),
        "L": lambda r: _ok(r["rs_rating"], lambda x: x >= c["l_min_rs_rating"]),
        "I": lambda r: _ok(r["inst_pct"], lambda x: x >= c["i_min_institutional"]),
    }
    for k, fn in checks.items():
        df[f"cs_{k}"] = df.apply(fn, axis=1)
    df["cs_M"] = market_ok
    cols = [f"cs_{k}" for k in "CANSLIM"]
    df["canslim_score"] = df[cols].apply(lambda s: int((s == True).sum()), axis=1)  # noqa: E712
    # Core growth-leader filter; M is reported separately so the list stays useful in corrections
    core = ["cs_C", "cs_A", "cs_N", "cs_L"]
    df["canslim_pass"] = df[core].apply(lambda s: bool((s == True).all()), axis=1) & df["above_50dma"]  # noqa: E712

    # Base breakouts: a sound base near or just through its pivot, on a stock with leadership traits
    rs_ok = df["rs_rating"].fillna(0) >= c.get("breakout_min_rs", 70)
    score_ok = df["canslim_score"] >= c.get("breakout_min_score", 4)
    for col in ("base_status", "breakout_vol_ok"):
        if col not in df:
            df[col] = None
    df["breakout_watch"] = df["base_status"].isin(["Near pivot", "Breakout", "In buy zone"]) & rs_ok & score_ok
    # alert-worthy: broke out within the last 15 days on volume at least 40% above average
    df["breakout_alert"] = (df["base_status"] == "Breakout") & (df["breakout_vol_ok"] == True) & rs_ok & score_ok  # noqa: E712
    return df
