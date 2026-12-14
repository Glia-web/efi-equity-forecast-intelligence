from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="EFI | Equity Forecast Intelligence", page_icon="📈", layout="wide")
st.title("EFI — Equity Forecast Intelligence")
st.caption("US and European equity research | Free-data edition")
st.warning("Research prototype. Yahoo Finance data may be delayed or incomplete. This release reports historical statistics, not predictions of future returns.")

UNIVERSE = {
    "United States": ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","BRK-B","JPM","LLY","AVGO","COST","XOM","V","WMT","ORCL"],
    "Europe": ["ASML.AS","SAP.DE","SIE.DE","MC.PA","OR.PA","AIR.PA","AZN.L","SHEL.L","HSBA.L","NESN.SW","NOVO-B.CO","SAN.MC","RACE.MI","SU.PA","DTE.DE"]
}
with st.sidebar:
    st.header("Research controls")
    markets = st.multiselect("Markets", list(UNIVERSE), default=list(UNIVERSE))
    period = st.selectbox("Historical data", ["5y","10y"])
    extra = st.text_area("Additional tickers (one per line)", placeholder="AMD\nBMW.DE")
    if st.button("Refresh data now"):
        st.cache_data.clear()

tickers = [t for m in markets for t in UNIVERSE[m]]
tickers += [x.strip().upper() for x in extra.splitlines() if x.strip()]
tickers = list(dict.fromkeys(tickers))
if not tickers:
    st.info("Select a market or enter a ticker.")
    st.stop()

@st.cache_data(ttl=900, show_spinner=False)
def fetch(symbols, period):
    raw = yf.download(list(symbols), period=period, interval="1d", auto_adjust=True,
                      group_by="ticker", progress=False, threads=False)
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        for s in symbols:
            if s in raw.columns.get_level_values(0):
                f = raw[s].dropna(subset=["Close"])
                if not f.empty:
                    out[s] = f
    elif len(symbols) == 1 and "Close" in raw:
        out[symbols[0]] = raw.dropna(subset=["Close"])
    return out

with st.spinner("Retrieving latest available daily prices..."):
    histories = fetch(tuple(tickers), period)
if not histories:
    st.error("No price data returned. The free source may be temporarily unavailable or rate-limited. Try again later.")
    st.stop()

rows = []
for ticker, frame in histories.items():
    close = frame["Close"].dropna()
    if len(close) < 2:
        continue
    daily = close.pct_change().dropna()
    rows.append({
        "Ticker": ticker,
        "Latest adjusted close": float(close.iloc[-1]),
        "Daily change %": (float(close.iloc[-1] / close.iloc[-2]) - 1) * 100,
        "Trailing 6M return %": (float(close.iloc[-1] / close.iloc[max(0, len(close)-127)]) - 1) * 100,
        "Trailing 12M return %": (float(close.iloc[-1] / close.iloc[max(0, len(close)-253)]) - 1) * 100,
        "Annualised historical volatility %": float(daily.tail(252).std() * np.sqrt(252) * 100),
        "Distance from 52-week high %": (float(close.iloc[-1] / close.tail(252).max()) - 1) * 100,
        "Price date": close.index[-1].date().isoformat()
    })
stats = pd.DataFrame(rows)
if stats.empty:
    st.error("Insufficient history to calculate statistics.")
    st.stop()

a,b,c,d = st.columns(4)
a.metric("Companies with data", len(stats))
best6 = stats.sort_values("Trailing 6M return %", ascending=False).iloc[0]
best12 = stats.sort_values("Trailing 12M return %", ascending=False).iloc[0]
b.metric("Best trailing 6M", best6["Ticker"], f'{best6["Trailing 6M return %"]:+.2f}%')
c.metric("Best trailing 12M", best12["Ticker"], f'{best12["Trailing 12M return %"]:+.2f}%')
d.metric("Latest price date", stats["Price date"].max())

t1,t2,t3 = st.tabs(["Market overview","Company analysis","Methodology & sources"])
with t1:
    metric = st.selectbox("Rank by", ["Trailing 6M return %","Trailing 12M return %","Daily change %","Annualised historical volatility %","Distance from 52-week high %"])
    ranked = stats.sort_values(metric, ascending=False)
    st.dataframe(ranked, use_container_width=True, hide_index=True)
    st.download_button("Download statistics CSV", stats.to_csv(index=False).encode(), "efi_market_statistics.csv", "text/csv")
    st.plotly_chart(px.bar(ranked.head(25), x="Ticker", y=metric, title=f"Top 25 by {metric}"), use_container_width=True)
with t2:
    ticker = st.selectbox("Select company", list(histories))
    frame = histories[ticker]
    chart = frame["Close"].dropna().rename("Adjusted close").reset_index()
    st.plotly_chart(px.line(chart, x=chart.columns[0], y="Adjusted close", title=f"{ticker} adjusted daily closing price"), use_container_width=True)
    row = stats[stats.Ticker == ticker].iloc[0]
    x,y,z = st.columns(3)
    x.metric("Trailing 6M", f'{row["Trailing 6M return %"]:+.2f}%')
    y.metric("Trailing 12M", f'{row["Trailing 12M return %"]:+.2f}%')
    z.metric("Annualised volatility", f'{row["Annualised historical volatility %"]:.2f}%')
    st.caption(f'Latest observation: {row["Price date"]}. Price is in the listing currency; no FX conversion is applied.')
with t3:
    st.subheader("Forward forecasting is not enabled yet")
    st.write("The 6- and 12-month figures are trailing historical returns, not forecasts. Forward estimates will be added only after point-in-time data controls, walk-forward testing and probability calibration.")
    st.markdown("""
    Planned free sources:
    - Yahoo Finance via yfinance: historical prices (unofficial interface)
    - SEC EDGAR: https://www.sec.gov/edgar
    - ECB Data Portal: https://data.ecb.europa.eu/
    - Eurostat: https://ec.europa.eu/eurostat/
    - FRED: https://fred.stlouisfed.org/
    - Kenneth French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
    """)
    st.caption("Free data can be delayed, incomplete, rate-limited or revised. This is a research tool, not a trading system.")
st.divider()
st.caption("EFI | Free-data prototype | " + datetime.now(ZoneInfo("Europe/Malta")).strftime("%d %b %Y %H:%M Malta time"))
