"""Daily GitHub Actions refresh. Runs only at 09:00 Europe/Malta across DST."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd
import yfinance as yf
from universe import UNIVERSE, BENCHMARKS

now = datetime.now(ZoneInfo("Europe/Malta"))
if now.hour != 9:
    print(f"Skipping duplicate DST schedule: Malta local time is {now:%H:%M}.")
    raise SystemExit(0)

symbols = list(dict.fromkeys([s for group in UNIVERSE.values() for s in group] + list(BENCHMARKS.values())))
raw = yf.download(symbols, period="5d", interval="1d", auto_adjust=True, group_by="ticker", progress=False, threads=False)
rows = []
if raw is not None and not raw.empty and isinstance(raw.columns, pd.MultiIndex):
    for symbol in symbols:
        if symbol not in raw.columns.get_level_values(0):
            continue
        frame = raw[symbol].dropna(subset=["Close"])
        if frame.empty:
            continue
        close = frame["Close"]
        rows.append({"ticker": symbol, "latest_adjusted_close": float(close.iloc[-1]),
                     "daily_change_pct": float((close.iloc[-1] / close.iloc[-2] - 1) * 100) if len(close)>1 else None,
                     "price_date": close.index[-1].date().isoformat(), "refreshed_malta": now.isoformat()})
if not rows:
    raise RuntimeError("No market prices returned; refusing to publish an empty daily snapshot.")
Path("data").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("data/daily_snapshot.csv", index=False)
print(f"Wrote {len(rows)} daily market observations for {now.date()}.")
