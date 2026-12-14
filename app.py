from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

from universe import UNIVERSE, BENCHMARKS, TICKER_REGION
from efi_engine import build_feature_panel, fit_forecast
from efi_validation import walk_forward_evaluate


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EFI | Equity Forecast Intelligence",
    page_icon="📈",
    layout="wide"
)

st.title("EFI — Equity Forecast Intelligence")
st.caption(
    "US and European equity research | Free-data edition | Experimental forecasting"
)

st.warning(
    "Model outputs are experimental statistical estimates, not reliable "
    "predictions or investment recommendations. Free market data may be "
    "delayed, incomplete or revised."
)


# --------------------------------------------------
# RESEARCH CONTROLS
# --------------------------------------------------

with st.sidebar:
    st.header("Research controls")

    markets = st.multiselect(
        "Markets",
        list(UNIVERSE),
        default=list(UNIVERSE)
    )

    period = st.selectbox(
        "Historical data",
        ["5y", "10y"],
        index=1
    )

    extra = st.text_area(
        "Additional tickers (one per line)",
        placeholder="AMD\nBMW.DE"
    )

    selected_horizon = st.radio(
        "Forecast horizon",
        ["6M", "12M"],
        horizontal=True
    )

    refresh = st.button("Refresh data now")

    if refresh:
        st.cache_data.clear()


tickers = list(dict.fromkeys(
    [t for m in markets for t in UNIVERSE[m]]
    + [
        x.strip().upper()
        for x in extra.splitlines()
        if x.strip()
    ]
))

if not tickers:
    st.info("Select a market or enter a ticker.")
    st.stop()


benchmark_symbols = list(BENCHMARKS.values())

all_symbols = list(dict.fromkeys(
    tickers + benchmark_symbols
))


# --------------------------------------------------
# MARKET DATA DOWNLOAD
# --------------------------------------------------

@st.cache_data(ttl=21600, show_spinner=False)
def download_history(symbols, period):

    raw = yf.download(
        list(symbols),
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=False
    )

    result = {}

    if raw is None or raw.empty:
        return result

    if isinstance(raw.columns, pd.MultiIndex):

        top = raw.columns.get_level_values(0)

        for symbol in symbols:

            if symbol in top:

                frame = raw[symbol].copy()

                if "Close" in frame:

                    frame = frame.dropna(subset=["Close"])

                    if not frame.empty:
                        result[symbol] = frame

    elif len(symbols) == 1 and "Close" in raw:

        result[symbols[0]] = raw.dropna(subset=["Close"])

    return result


with st.spinner(
    "Downloading adjusted daily prices and building the research panel..."
):

    histories = download_history(tuple(all_symbols), period)


price_data = {
    t: histories[t]
    for t in tickers
    if t in histories
}

benchmark_data = {}

for region, symbol in BENCHMARKS.items():

    if symbol in histories:

        benchmark_data[region] = (
            histories[symbol]["Close"].dropna()
        )


if not price_data:

    st.error(
        "No equity prices returned. The free data provider may be "
        "temporarily unavailable or rate-limited."
    )

    st.stop()


# --------------------------------------------------
# MARKET STATISTICS
# --------------------------------------------------

rows = []

for ticker, frame in price_data.items():

    close = frame["Close"].dropna()

    if len(close) < 2:
        continue

    daily = close.pct_change().dropna()

    region = TICKER_REGION.get(ticker, "Custom")

    benchmark = benchmark_data.get(region)

    benchmark_return = np.nan

    if benchmark is not None and not benchmark.empty:

        aligned = benchmark.reindex(close.index).ffill().dropna()

        if len(aligned) > 1:

            benchmark_return = (
                aligned.iloc[-1]
                / aligned.iloc[max(0, len(aligned) - 127)]
                - 1
            ) * 100

    rows.append({

        "Ticker": ticker,

        "Region": region,

        "Latest adjusted close": float(close.iloc[-1]),

        "Daily change %": (
            float(close.iloc[-1] / close.iloc[-2]) - 1
        ) * 100,

        "Trailing 6M return %": (
            float(
                close.iloc[-1]
                / close.iloc[max(0, len(close) - 127)]
            ) - 1
        ) * 100,

        "Trailing 12M return %": (
            float(
                close.iloc[-1]
                / close.iloc[max(0, len(close) - 253)]
            ) - 1
        ) * 100,

        "Annualised historical volatility %": float(
            daily.tail(252).std() * np.sqrt(252) * 100
        ),

        "Distance from 52-week high %": (
            float(close.iloc[-1] / close.tail(252).max()) - 1
        ) * 100,

        "Price date": close.index[-1].date().isoformat(),

        "6M benchmark return %": benchmark_return

    })


stats = pd.DataFrame(rows)

if stats.empty:

    st.error("Insufficient history to calculate statistics.")

    st.stop()


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

m1, m2, m3, m4 = st.columns(4)

m1.metric("Companies with data", len(stats))

m2.metric(
    "Best trailing 6M",
    stats.loc[
        stats["Trailing 6M return %"].idxmax(),
        "Ticker"
    ],
    f'{stats["Trailing 6M return %"].max():+.2f}%'
)

m3.metric(
    "Best trailing 12M",
    stats.loc[
        stats["Trailing 12M return %"].idxmax(),
        "Ticker"
    ],
    f'{stats["Trailing 12M return %"].max():+.2f}%'
)

m4.metric(
    "Latest price date",
    stats["Price date"].max()
)


# --------------------------------------------------
# RESEARCH ENGINE
# --------------------------------------------------

@st.cache_data(ttl=21600, show_spinner=False)
def run_research(prices, benchmark_series, ticker_region_map):

    panel = build_feature_panel(
        prices,
        benchmark_series,
        ticker_region_map
    )

    if panel.empty:
        return {}, {}, {}

    forecasts = {}
    evaluations = {}
    walk_forward = {}

    for horizon in ("6M", "12M"):

        forecasts[horizon], evaluations[horizon] = (
            fit_forecast(panel, horizon)
        )

        walk_forward[horizon] = walk_forward_evaluate(
            panel,
            horizon
        )

    return forecasts, evaluations, walk_forward


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

t1, t2, t3, t4 = st.tabs([
    "Market overview",
    "Forecast research",
    "Company analysis",
    "Methodology & sources"
])


# --------------------------------------------------
# TAB 1 — MARKET OVERVIEW
# --------------------------------------------------

with t1:

    st.subheader("Market overview")

    metric = st.selectbox(
        "Rank historical performance by",
        [
            "Trailing 6M return %",
            "Trailing 12M return %",
            "Daily change %",
            "Annualised historical volatility %",
            "Distance from 52-week high %"
        ]
    )

    ranked = stats.sort_values(metric, ascending=False)

    st.dataframe(
        ranked,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download market statistics CSV",
        stats.to_csv(index=False).encode(),
        "efi_market_statistics.csv",
        "text/csv"
    )

    st.plotly_chart(
        px.bar(
            ranked.head(25),
            x="Ticker",
            y=metric,
            color="Region",
            title=f"Top 25 by {metric}"
        ),
        use_container_width=True
    )

    st.subheader("Latest scheduled market snapshot")

    try:

        snapshot = pd.read_csv("data/daily_snapshot.csv")

        if not snapshot.empty:

            st.caption(
                "GitHub Actions daily snapshot. Scheduled for "
                "09:00 Malta time; the first snapshot appears "
                "after the workflow's first successful run."
            )

            st.dataframe(
                snapshot.sort_values("ticker"),
                use_container_width=True,
                hide_index=True
            )

    except (FileNotFoundError, pd.errors.EmptyDataError):

        st.info(
            "The scheduled daily snapshot has not been generated yet. "
            "It will appear after the first successful GitHub Actions run."
        )

    st.subheader("Benchmark context")

    benchmark_rows = []

    for region, symbol in BENCHMARKS.items():

        if symbol in histories:

            close = histories[symbol]["Close"].dropna()

            if len(close) > 127:

                benchmark_rows.append({

                    "Market": region,

                    "Benchmark": symbol,

                    "6M return %": (
                        close.iloc[-1] / close.iloc[-127] - 1
                    ) * 100,

                    "12M return %": (
                        (close.iloc[-1] / close.iloc[-253] - 1) * 100
                        if len(close) > 253 else np.nan
                    ),

                    "Latest date": close.index[-1].date().isoformat()

                })

    if benchmark_rows:

        st.dataframe(
            pd.DataFrame(benchmark_rows),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# TAB 2 — FORECAST RESEARCH
# --------------------------------------------------

with t2:

    st.subheader(
        f"Experimental {selected_horizon} forecasts"
    )

    st.caption(
        "Models: Random Forest + HistGradientBoosting + Ridge ensemble. "
        "A separate Random Forest classifier estimates the probability "
        "of a positive return. Probability outputs are not yet calibrated."
    )

    with st.spinner(
        "Running forecast models and historical validation..."
    ):

        forecast_rows, evaluations, walk_forward_results = run_research(
            price_data,
            benchmark_data,
            TICKER_REGION
        )

    forecast = forecast_rows.get(
        selected_horizon,
        pd.DataFrame()
    )

    evaluation = evaluations.get(
        selected_horizon,
        {}
    )

    if "error" in evaluation:

        st.warning(evaluation["error"])

    elif not forecast.empty:

        e1, e2, e3, e4 = st.columns(4)

        e1.metric(
            "Holdout directional accuracy",
            f'{evaluation["directional_accuracy"] * 100:.1f}%'
        )

        e2.metric(
            "Holdout MAE",
            f'{evaluation["mae"] * 100:.2f} pp'
        )

        e3.metric(
            "Holdout Brier score",
            f'{evaluation["probability_brier_score"]:.3f}'
        )

        e4.metric(
            "Holdout start",
            evaluation["holdout_start"]
        )

        st.caption(
            f'Chronological holdout: {evaluation["test_rows"]:,} '
            f'stock-month observations; training set excludes the '
            f'horizon-length period immediately before the holdout. '
            f'Zero-return baseline MAE: '
            f'{evaluation["baseline_zero_mae"] * 100:.2f} '
            f'percentage points.'
        )

        forecast = forecast.sort_values(
            "Risk-adjusted score",
            ascending=False
        )

        st.dataframe(
            forecast,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            f"Download {selected_horizon} forecast CSV",
            forecast.to_csv(index=False).encode(),
            f"efi_forecast_{selected_horizon.lower()}.csv",
            "text/csv"
        )

        st.plotly_chart(
            px.bar(
                forecast.head(20),
                x="Ticker",
                y="Expected return %",
                color="Region",
                title=(
                    f"Model-estimated {selected_horizon} returns "
                    "— not guarantees"
                )
            ),
            use_container_width=True
        )

        st.warning(
            "Forecasts are experimental. The holdout is a single "
            "historical period, and model probabilities are uncalibrated. "
            "Do not interpret these values as dependable odds or "
            "expected investment outcomes."
        )

    else:

        st.info(
            "The model needs more usable history. Try selecting "
            "10 years of data and both markets."
        )


    # ----------------------------------------------
    # WALK-FORWARD VALIDATION
    # ----------------------------------------------

    with st.expander(
        "Walk-forward validation results",
        expanded=True
    ):

        wf = walk_forward_results.get(
            selected_horizon,
            {}
        )

        if "error" in wf:

            st.warning(wf["error"])

        elif wf:

            st.subheader("Out-of-sample validation")

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Validation folds",
                wf["folds"]
            )

            m2.metric(
                "Observations",
                wf["observations"]
            )

            m3.metric(
                "Directional accuracy",
                f'{wf["model_directional_accuracy_pct"]:.1f}%'
            )

            m4.metric(
                "Model MAE",
                f'{wf["model_mae_pp"]:.2f} pp'
            )

            st.caption(
                f'Model baseline MAE: '
                f'{wf["zero_baseline_mae_pp"]:.2f} pp | '
                f'Historical mean MAE: '
                f'{wf["historical_mean_baseline_mae_pp"]:.2f} pp'
            )

            st.metric(
                "MAE improvement vs zero baseline",
                f'{wf["mae_improvement_vs_zero_pct"]:.1f}%'
            )

            st.dataframe(
                pd.DataFrame(wf["fold_detail"]),
                use_container_width=True
            )

        else:

            st.info(
                "No walk-forward validation results available."
            )


# --------------------------------------------------
# TAB 3 — COMPANY ANALYSIS
# --------------------------------------------------

with t3:

    ticker = st.selectbox(
        "Select company",
        list(price_data)
    )

    frame = price_data[ticker]

    chart = (
        frame["Close"]
        .dropna()
        .rename("Adjusted close")
        .reset_index()
    )

    st.plotly_chart(
        px.line(
            chart,
            x=chart.columns[0],
            y="Adjusted close",
            title=f"{ticker} adjusted daily closing price"
        ),
        use_container_width=True
    )

    row = stats[stats.Ticker == ticker].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Trailing 6M",
        f'{row["Trailing 6M return %"]:+.2f}%'
    )

    c2.metric(
        "Trailing 12M",
        f'{row["Trailing 12M return %"]:+.2f}%'
    )

    c3.metric(
        "Annualised volatility",
        f'{row["Annualised historical volatility %"]:.2f}%'
    )

    st.caption(
        f'Latest observation: {row["Price date"]}. '
        "Price is shown in the listing currency. "
        "No FX conversion is applied."
    )


# --------------------------------------------------
# TAB 4 — METHODOLOGY AND SOURCES
# --------------------------------------------------

with t4:

    st.subheader("Data and model design")

    st.markdown("""
    **Free price data:** Yahoo Finance via `yfinance`
    (unofficial interface; not an exchange-authorised feed).

    **Benchmarks:** S&P 500 (`^GSPC`) for US equities and
    EURO STOXX 50 (`^STOXX50E`) as a European large-cap proxy.
    These are not perfectly matched broad-market benchmarks.

    **Features:** 1/3/6/12-month momentum, realised volatility,
    drawdown, price-to-moving-average ratios, benchmark-relative
    momentum and rolling beta.

    **Validation:** chronological holdout with a purge equal to
    the forecast horizon. Metrics include MAE, RMSE, directional
    accuracy and Brier score. Repeated chronological walk-forward
    validation provides additional out-of-sample testing.

    **Limitations:** curated rather than exhaustive universe;
    no survivorship-bias-free historical constituents; no
    point-in-time fundamentals; no transaction costs, dividends tax,
    FX conversion or corporate-action audit; classifier probabilities
    are not calibrated; model risk remains material.
    """)

    st.markdown(
        "**Additional free macro/fundamental sources for later releases:** "
        "[SEC EDGAR](https://www.sec.gov/edgar), "
        "[ECB Data Portal](https://data.ecb.europa.eu/), "
        "[Eurostat](https://ec.europa.eu/eurostat/), "
        "[FRED](https://fred.stlouisfed.org/), "
        "[Kenneth French Data Library]"
        "(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)."
    )

    st.caption(
        "EFI is a research and statistical testing platform, "
        "not a trading system or investment advice."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EFI | "
    + datetime.now(
        ZoneInfo("Europe/Malta")
    ).strftime("%d %b %Y %H:%M Malta time")
    + " | Free-data research release"
)
