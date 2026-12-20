"""Detect changes in screen membership between runs and send notifications."""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

SCREENS = {"lynch_pass": "Peter Lynch", "canslim_pass": "CAN SLIM", "breakout_alert": "Base breakouts"}
ADDED_ONLY = {"Base breakouts"}   # breakouts age out on their own; only new ones are news


def diff_screens(prev: dict | None, rows: list[dict], market: dict) -> dict:
    prev_rows = {r["symbol"]: r for r in (prev or {}).get("stocks", [])}
    changes = {}
    for key, label in SCREENS.items():
        now = {r["symbol"] for r in rows if r.get(key)}
        before = {s for s, r in prev_rows.items() if r.get(key)} if prev else now
        changes[label] = {"added": sorted(now - before),
                          "removed": [] if label in ADDED_ONLY else sorted(before - now)}
    watch = []
    for r in rows:
        if not r.get("on_watchlist") or r["symbol"] not in prev_rows:
            continue
        p = prev_rows[r["symbol"]]
        for key, label in SCREENS.items():
            if label in ADDED_ONLY:
                continue
            if bool(r.get(key)) != bool(p.get(key)):
                watch.append(f"{r['symbol']} {'now passes' if r.get(key) else 'no longer passes'} {label}")
    prev_status = (prev or {}).get("market", {}).get("status")
    market_change = prev_status and prev_status != market["status"]
    return {
        "screens": changes,
        "watchlist": watch,
        "market": f"Market status changed: {prev_status} -> {market['status']}" if market_change else None,
        "any": bool(watch or market_change or any(v["added"] or v["removed"] for v in changes.values())),
    }


def to_markdown(alerts: dict, date: str, names: dict[str, str]) -> str:
    lines = [f"## Screen changes for {date}", ""]
    if alerts["market"]:
        lines += [f"**{alerts['market']}**", ""]
    for label, ch in alerts["screens"].items():
        if ch["added"] or ch["removed"]:
            lines.append(f"### {label}")
            verb = "broke out" if label in ADDED_ONLY else "entered"
            lines += [f"- 🟢 **{s}** {names.get(s, '')} {verb}" for s in ch["added"]]
            lines += [f"- 🔴 **{s}** {names.get(s, '')} dropped out" for s in ch["removed"]]
            lines.append("")
    if alerts["watchlist"]:
        lines += ["### Watchlist", *[f"- {w}" for w in alerts["watchlist"]], ""]
    lines.append("_Automated screen output, not investment advice._")
    return "\n".join(lines)


def send_email(subject: str, body: str) -> bool:
    host, to = os.environ.get("SMTP_HOST"), os.environ.get("ALERT_TO")
    if not host or not to:
        return False
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, to
    msg["From"] = os.environ.get("SMTP_FROM") or os.environ.get("SMTP_USER", "")
    msg.set_content(body)
    with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", 587))) as s:
        s.starttls()
        if os.environ.get("SMTP_USER"):
            s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"])
        s.send_message(msg)
    return True
