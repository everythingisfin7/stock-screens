"""CAN SLIM base detection: flat base, cup (with or without handle), double bottom, and breakout status.

Rules follow William O'Neil's descriptions in *How to Make Money in Stocks*:
  * a base needs a prior uptrend of at least 30%;
  * flat base: at least 5 weeks, no deeper than 15%;
  * cup: at least 7 weeks, 12-35% deep (up to 50% in rough markets), U-shaped;
    handle: at least 1 week, drifts down no more than 15%, in the upper half of the cup;
  * double bottom: W shape, second low at or slightly under the first (O'Neil's "undercut"), middle peak in
    the upper half of the base, at least 7 weeks;
  * a base still forming must have climbed back into the upper half of its range;
  * buy point (pivot): handle high, double bottom middle peak, or the base's left high;
  * breakout: close above the pivot, ideally on volume at least 40% above the 50-day average;
  * buy zone: up to 5% past the pivot; a close 8% under the pivot is a failed breakout.

Statuses: Forming, Near pivot (within 5% below), Breakout (in the buy zone, broke out in the last 15 days),
In buy zone, Extended (more than 5% past), Back below pivot, Failed breakout (8% or more below).

Works on daily bars. Thresholds are deliberately a little loose, since base reading is part art.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_FLAT = 25        # trading days (5 weeks)
MIN_CUP = 35         # 7 weeks
MAX_BASE = 325       # 65 weeks
PRIOR_UPTREND = 0.30
BUY_ZONE = 0.05
FAIL = 0.08
BREAKOUT_VOL = 1.4
RECENT_BREAKOUT_DAYS = 15


def _swing_highs(h: np.ndarray, w: int) -> list[int]:
    out = []
    for i in range(w, len(h) - 1):
        lo, hi = max(0, i - w), min(len(h), i + w + 1)
        if h[i] == h[lo:hi].max():
            out.append(i)
    return out


def _find_handle(h, low, c, cup_low_i, p_high, depth_low, end):
    """Latest valid handle after the cup's right side: returns (start_index, pivot) or None."""
    mid = (p_high + depth_low) / 2
    best = None
    for r in _swing_highs(h[:end], 3):
        if r <= cup_low_i + 5 or h[r] < 0.85 * p_high or h[r] > p_high * 1.02:
            continue
        # handle runs from r until a close above its high (or the end of the base)
        above = np.nonzero(c[r + 1:end] > h[r])[0]
        stop = r + 1 + above[0] if len(above) else end
        if stop - r < 5:
            continue
        hl = low[r + 1:stop].min()
        hdepth = 1 - hl / h[r]
        if 0.02 <= hdepth <= 0.15 and hl >= mid:
            best = (r, float(h[r]), stop)
    return best


def _double_bottom(h, low, p, e, lip):
    seg = low[p:e]
    m1 = p + int(seg.argmin())
    cands = []
    if e - (m1 + 10) > 0:   # second low after the lowest low
        m2 = m1 + 10 + int(low[m1 + 10:e].argmin())
        cands.append((m1, m2))
    if m1 - 10 - p > 0:     # lowest low is the second (undercutting) low
        m0 = p + int(low[p:m1 - 10].argmin())
        cands.append((m0, m1))
    for a, b in cands:
        if b - a < 15:
            continue
        mid = a + 1 + int(h[a + 1:b].argmax())
        lvl = min(low[a], low[b])
        if (low[b] <= low[a] * 1.01 and low[b] >= low[a] * 0.95 and h[mid] >= lvl * 1.10
                and mid - a >= 5 and b - mid >= 5
                and h[mid] >= lvl + 0.5 * (lip - lvl)):   # middle peak in the upper half of the base
            return {"pivot": float(h[mid]), "from": b + 1}
    return None


def detect_base(df: pd.DataFrame) -> dict:
    """Most recent base in daily OHLCV `df` and where price stands relative to its pivot."""
    none = {"base_pattern": None, "base_status": None}
    df = df.dropna(subset=["Close", "High", "Low"]).iloc[-(MAX_BASE + 200):]
    n = len(df)
    if n < 160:
        return none
    c, h, low = df["Close"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float)
    v = df["Volume"].fillna(0).to_numpy(float)
    dates = df.index

    for p in reversed(_swing_highs(c, 10)):
        if p < n - MAX_BASE or p > n - MIN_FLAT:
            continue
        hp = c[p]
        if c[max(0, p - 60):p].max(initial=0) > hp:           # not the highest close of the prior 3 months
            continue
        prior_low = c[max(0, p - 126):p].min(initial=hp)
        if hp < prior_low * (1 + PRIOR_UPTREND):                # no prior uptrend
            continue
        above = np.nonzero(c[p + 1:] > hp)[0]
        e = p + 1 + above[0] if len(above) else n               # base ends at the first close over the left high
        if e - p < MIN_FLAT:
            continue
        lip = float(h[p])
        base_low = float(low[p:e].min())
        depth = 1 - base_low / lip
        length = e - p
        low_i = p + int(low[p:e].argmin())

        pattern, pivot, start_from, handle = None, lip, p + MIN_FLAT, None
        if depth < 0.03:
            continue   # pinned flat, typically a pending acquisition rather than a base
        if depth <= 0.15:
            pattern = "Flat base"
        elif depth <= 0.50 and length >= MIN_CUP:
            db = _double_bottom(h, low, p, e, lip)
            pos = (low_i - p) / length
            if db:
                pattern, pivot, start_from = "Double bottom", db["pivot"], db["from"]
            elif 0.15 <= pos <= 0.85 and depth >= 0.12:
                hnd = _find_handle(h, low, c, low_i, lip, base_low, e)
                if hnd:
                    pattern, pivot, start_from, handle = "Cup with handle", hnd[1], hnd[0] + 5, hnd
                else:
                    right = c[low_i:e].max()
                    if right >= lip * 0.90 or e < n:
                        pattern = "Cup without handle"
                        start_from = low_i + 5
        if pattern is None:
            continue

        pivot = round(pivot + 0.10, 2)                           # O'Neil: buy point = high + 10 cents
        hit = np.nonzero(c[start_from:] > pivot)[0] if start_from < n else []
        b = start_from + int(hit[0]) if len(hit) else None
        last = c[-1]
        pct = (last / pivot - 1)
        res = {
            "base_pattern": pattern,
            "base_weeks": round(((b if b is not None else n) - p) / 5),
            "base_depth": round(depth * 100, 1),
            "base_start": dates[p].strftime("%Y-%m-%d"),
            "pivot": pivot,
            "pct_from_pivot": round(pct * 100, 1),
            "breakout_date": None, "breakout_vol": None, "breakout_vol_ok": None,
        }
        if b is None:
            if last < base_low + 0.5 * (lip - base_low):
                return none   # still in the lower half of the range: a decline, not a base yet
            res["base_status"] = "Near pivot" if pct >= -BUY_ZONE else "Forming"
        else:
            avg = v[max(0, b - 50):b].mean() if b > 0 else 0
            vr = float(v[b] / avg) if avg else None
            days = n - 1 - b
            res.update({"breakout_date": dates[b].strftime("%Y-%m-%d"), "breakout_days_ago": days,
                        "breakout_vol": round(vr, 2) if vr else None,
                        "breakout_vol_ok": bool(vr and vr >= BREAKOUT_VOL)})
            if pct < -FAIL:
                res["base_status"] = "Failed breakout"
            elif pct > BUY_ZONE:
                res["base_status"] = "Extended"
            elif pct < 0:
                res["base_status"] = "Back below pivot"
            elif days <= RECENT_BREAKOUT_DAYS:
                res["base_status"] = "Breakout"
            else:
                res["base_status"] = "In buy zone"
            if days > 60:
                return none   # the latest base broke out long ago: no current base
        # price path for the dashboard's base chart: last ~9 months, every 2nd day
        k = max(0, n - 190)
        res["base_chart"] = {"start": dates[k].strftime("%Y-%m-%d"),
                             "close": [round(float(x), 2) for x in c[k::2]],
                             "base_from": max(0, (p - k) // 2),
                             "breakout_at": (b - k) // 2 if b is not None and b >= k else None}
        return res
    return none
