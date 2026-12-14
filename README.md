# EFI — Equity Forecast Intelligence

Free-data research dashboard for a curated US and European equity universe.

## Release 2
- Expanded curated watchlist across US and Europe.
- S&P 500 and EURO STOXX 50 benchmark context.
- Momentum, volatility, drawdown, moving-average, relative-momentum and beta features.
- Experimental 6- and 12-month forecasts using a Random Forest / HistGradientBoosting / Ridge ensemble.
- Separate Random Forest probability-of-positive-return classifier.
- Chronological holdout with horizon-length purge; MAE, RMSE, directional accuracy and Brier score.
- GitHub Actions daily price snapshot, scheduled for 09:00 Europe/Malta with CET/CEST handling.

## Deploy
Streamlit Community Cloud uses `app.py` as the entry point and installs `requirements.txt` automatically. Merging this release into `main` triggers the app's normal redeployment.

## Free data caveats
Yahoo Finance access through `yfinance` is unofficial and may be delayed, incomplete, rate-limited or revised. The universe is curated, not exhaustive or survivorship-bias-free. Price history is adjusted by Yahoo but corporate-action and dividend treatment should be independently audited before serious research conclusions.

## Model limitations
Forecasts are experimental estimates, not guarantees. The current validation is a single chronological holdout with a purge period, not yet a full rolling walk-forward study. Classifier probabilities are not calibrated. There are no point-in-time fundamentals, transaction costs, taxes, FX conversion, or survivorship-bias-free historical constituents. No deep-learning model is included in this release; it should be considered only after simpler models demonstrate stable out-of-sample value.
