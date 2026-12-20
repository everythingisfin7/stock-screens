# Stock Screens: Peter Lynch & CAN SLIM

A self-updating dashboard that screens the S&P 1500 (S&P 500 large caps, S&P 400 mid caps and S&P 600 small caps, plus your watchlist) every weekday evening using
**Peter Lynch's** growth-at-a-reasonable-price rules and a **CAN SLIM / MarketSmith-style** growth-leader screen.
It runs free on GitHub Actions, publishes to GitHub Pages, and opens a GitHub issue (which GitHub emails to you)
whenever a stock enters or leaves a screen.

## What it computes

**Peter Lynch** (*One Up on Wall Street*)
| Metric | Definition | Default rule |
|---|---|---|
| EPS growth | Annual EPS CAGR over up to 3 years | 10–50% (Lynch avoided "too hot" growth) |
| PEG | P/E ÷ growth | ≤ 1.0 |
| Lynch ratio | (growth + dividend yield) ÷ P/E | ≥ 1.5 (2+ is excellent) |
| Debt/equity | Total debt ÷ equity | ≤ 0.8 |
| Net cash | (cash − debt) ÷ market cap | > 0 (bonus) |
| Category | Slow grower, Stalwart, Fast grower, Cyclical, Turnaround, Asset play | Only fast growers and stalwarts can pass |

**CAN SLIM** (William O'Neil, IBD/MarketSmith)
| Letter | Implementation | Default rule |
|---|---|---|
| C | Latest quarter EPS vs. the same quarter a year earlier | ≥ 25% |
| A | Annual EPS CAGR (3 years) and ROE | ≥ 25% and ROE ≥ 17% |
| N | Distance from the 52-week high (proxy for new highs and breakouts) | within 15% |
| S | 50-day up-volume ÷ down-volume | ≥ 1.0 |
| L | RS rating: percentile of 0.4×3-month + 0.2×6, 9 and 12-month returns | ≥ 80 |
| I | Institutional ownership | ≥ 30% |
| M | SPY vs. its 50/200-day averages, plus distribution days in the last 25 sessions | Confirmed uptrend / under pressure / correction |

**Base breakouts** (`screener/patterns.py`) detect O'Neil's chart bases on daily prices:
| Pattern | Rules |
|---|---|
| Flat base | At least 5 weeks, 3–15% deep |
| Cup with handle | At least 7 weeks, 12–50% deep, U-shaped; handle at least 1 week, at most 15% deep, in the upper half |
| Cup without handle | Same cup rules with no valid handle; pivot is the left high |
| Double bottom | W shape, second low at or up to 5% under the first, middle peak in the upper half |

Every base needs a prior advance of at least 30%. The pivot (buy point) is the handle high, the double bottom's middle
peak, or the left high, plus 10¢. Status is one of: Forming, Near pivot (within 5%), Breakout (closed above the pivot
in the last 15 days), In buy zone (0–5% above), Extended (more than 5% above), Back below pivot, and Failed breakout
(8% or more below). Breakout volume of at least 1.4× the 50-day average confirms a breakout. **Actionable** stocks
are near or in the buy zone with an RS rating of at least 70 and at least 4 of 7 CAN SLIM letters. A volume-confirmed
breakout on an actionable stock triggers an alert.

A stock passes CAN SLIM when **C, A, N and L** all pass and its price is above the 50-day average. M is shown
as a separate banner, so the list stays useful during corrections. Every threshold lives in `config.yaml`.

## Backtest

`python -m screener.backtest` replays the base-breakout detector over 10 years of daily prices for the S&P 1500,
then writes `data/backtest/report.html`, published as **backtest.html** next to the dashboard. It also writes
`summary.json` and `signals.csv`, which lists every breakout with its outcome.

- **No look-ahead:** each breakout is detected using prices up to breakout day only, then bought at that day's close.
- **Exits (defaults):** 8% stop, 20% profit target, or 6 months, whichever comes first. If a stock gaps past a level,
  the trade fills at the open. Change them with `--stop`, `--target` and `--max-hold`.
- **Results:** win rate, expectancy, average win and loss, profit factor, and 3-month return against SPY. Broken down
  by pattern, volume confirmation, RS rating, market direction, index and year. Also a 10-slot portfolio of actionable
  signals against SPY: CAGR, maximum drawdown and an equity curve.
- **Limits:** only today's index members are tested (survivorship bias), and only the price-based parts of CAN SLIM
  (the base, volume, RS rating and market direction). Yahoo has no point-in-time history for earnings and other fundamentals.

Run it from **Actions → Backtest base breakouts → Run workflow**, where you can change the years, stop and target.
It also runs monthly. A run takes about 15 minutes.

## Setup (about 5 minutes)

1. Push this folder to a new GitHub repository.
2. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
3. **Actions → Update stock screens → Run workflow** for the first build. After that it runs at 22:17 UTC every weekday.
4. Your dashboard is at `https://<user>.github.io/<repo>/`.

**Alerts:** issues are on by default; watch the repo (or keep notifications on) to get them by email.
For direct email, set `alerts.email: true` and add the repo secrets `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`,
`SMTP_PASS` and `ALERT_TO`. For Gmail, use an app password.

## Run locally

```bash
pip install -r requirements.txt
python -m screener.run              # full S&P 1500: ~35 min the first time, ~20 min after
python -m screener.run --limit 40   # quick test: 40 tickers + watchlist
open site/index.html
```

## Layout

```
config.yaml           thresholds + watchlist
screener/data.py      universe (S&P 1500 lists), prices and throttled fundamentals from yfinance, with a cache
screener/metrics.py   per-stock metrics, RS rating, market direction
screener/screens.py   Lynch + CAN SLIM rules
screener/alerts.py    change detection, issue/email text
screener/run.py       pipeline → data/latest.json, data/history/, site/index.html
templates/            dashboard (single static HTML page, data embedded)
```

## Caveats

- Yahoo data via yfinance is unofficial. Occasional gaps are filled from the last cached value.
- The RS rating ranks against the S&P 1500. IBD ranks against about 6,000 stocks, so the numbers are close but not identical.
- To stay under Yahoo's rate limits, EPS, debt and ownership data are refreshed for 750 stocks per night, oldest first,
  so each stock is refreshed about every two days (`data.max_refresh_per_run`). P/E, market cap and dividend yield are
  recomputed from each night's close, so they're always current.
- Index members come from the S&P 500 dataset on GitHub and Wikipedia's S&P 400/600 lists. The last good list is saved
  in `data/universe.csv` and used if a source is unavailable. Stocks whose prices stopped (acquired or delisted) are skipped.
- MarketSmith's proprietary ratings (Composite, EPS rating, A/D, base patterns) are approximated, not reproduced.
- The data layer is isolated in `screener/data.py`. A paid source, such as a Finviz Elite CSV export or Financial Modeling Prep, can replace it.
- These are automated screens, not investment advice.
