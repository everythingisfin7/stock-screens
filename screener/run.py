"""Entry point: python -m screener.run  -> data/latest.json, data/history/, site/index.html, alerts."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader

from . import alerts as al
from .data import download_prices, fetch_fundamentals, load_universe, yahoo_symbol
from .metrics import build_metrics, market_direction
from .screens import apply_canslim, apply_lynch

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("screener")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N tickers (for quick tests)")
    ap.add_argument("--render-only", action="store_true", help="rebuild the site from data/latest.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    latest = ROOT / "data/latest.json"

    if args.render_only:
        render(json.loads(latest.read_text()))
        return

    prev = json.loads(latest.read_text()) if latest.exists() else None
    universe = load_universe(cfg)
    if args.limit:
        universe = universe[universe["on_watchlist"] | (universe.index < args.limit)].reset_index(drop=True)
    syms = universe["symbol"].tolist()
    log.info("universe: %d tickers", len(syms))

    prices = download_prices(syms)
    market = market_direction(prices["SPY"])
    dcfg = cfg.get("data", {})
    priced = [s for s in syms if yahoo_symbol(s) in prices]
    if len(priced) < len(syms):
        log.info("no recent prices (likely delisted or acquired): %s", " ".join(s for s in syms if s not in priced))
    funds, fstats = fetch_fundamentals(priced, workers=dcfg.get("workers", 2),
                                       delay=dcfg.get("delay_seconds", 0.4),
                                       retry_pause=dcfg.get("retry_pause_seconds", 90),
                                       max_refresh=dcfg.get("max_refresh_per_run"))
    df = build_metrics(universe, prices, funds)
    df = apply_lynch(df, cfg["lynch"])
    df = apply_canslim(df, cfg["canslim"], market["ok"])
    df = df.drop(columns=["rs_raw", "dma50", "dma200"]).sort_values("symbol")

    rows = json.loads(df.to_json(orient="records"))
    now = datetime.now(timezone.utc)
    date = now.strftime("%Y-%m-%d")
    alerts = al.diff_screens(prev, rows, market)
    payload = {
        "generated": now.isoformat(timespec="minutes"),
        "date": date,
        "config": cfg,
        "market": market,
        "counts": {"universe": len(syms), "scored": len(rows),
                   "lynch": int(df["lynch_pass"].sum()), "canslim": int(df["canslim_pass"].sum()),
                   "breakout_watch": int(df["breakout_watch"].sum()), "breakouts": int(df["breakout_alert"].sum()),
                   "fundamentals": fstats},
        "alerts": alerts,
        "stocks": rows,
    }
    payload["history"] = update_history(payload)
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(json.dumps(payload, separators=(",", ":")))
    render(payload)

    if alerts["any"] and prev is not None:
        names = {r["symbol"]: r["name"] + (
            f" ({r['base_pattern'].lower()}, pivot ${r['pivot']:,.2f}, volume {r['breakout_vol']:.1f}× average)"
            if r.get("breakout_alert") else "") for r in rows}
        md = al.to_markdown(alerts, date, names)
        (ROOT / "data/alerts.md").write_text(md)
        if cfg.get("alerts", {}).get("email"):
            al.send_email(f"Stock screen changes {date}", md)
        log.info("alerts written")
    else:
        (ROOT / "data/alerts.md").unlink(missing_ok=True)
    log.info("done: %s", payload["counts"])


def update_history(payload: dict) -> list[dict]:
    """Small per-day snapshot (pass lists + market) to chart how screens evolve over time."""
    hdir = ROOT / "data/history"
    hdir.mkdir(parents=True, exist_ok=True)
    snap = {
        "date": payload["date"], "market": payload["market"]["status"],
        "spy": payload["market"]["price"],
        "lynch": [r["symbol"] for r in payload["stocks"] if r["lynch_pass"]],
        "canslim": [r["symbol"] for r in payload["stocks"] if r["canslim_pass"]],
        "breakout_watch": [r["symbol"] for r in payload["stocks"] if r.get("breakout_watch")],
    }
    (hdir / f"{payload['date']}.json").write_text(json.dumps(snap))
    hist = [json.loads(p.read_text()) for p in sorted(hdir.glob("*.json"))[-180:]]
    return [{"date": h["date"], "lynch": len(h["lynch"]), "canslim": len(h["canslim"]),
             "breakout_watch": len(h["breakout_watch"]) if "breakout_watch" in h else None,
             "market": h["market"]} for h in hist]


def render(payload: dict) -> None:
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True)
    html = env.get_template("index.html.j2").render(
        data_json=json.dumps(payload, separators=(",", ":")).replace("</", "<\\/"),
        generated=payload["generated"])
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(html)
    shutil.copy(ROOT / "data/latest.json", site / "latest.json")
    report = ROOT / "data/backtest/report.html"
    if report.exists():
        shutil.copy(report, site / "backtest.html")
    log.info("rendered site/index.html")


if __name__ == "__main__":
    main()
