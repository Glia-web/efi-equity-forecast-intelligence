# EFI — Equity Forecast Intelligence

Free-data research dashboard for US and European equities.

## Current release
- US and European watchlists
- Daily historical prices from Yahoo Finance through the unofficial `yfinance` package
- Trailing 6- and 12-month returns, daily change and annualised historical volatility
- Company price charts and CSV export

## Important
The 6- and 12-month figures are historical trailing returns, **not forecasts**. Forward forecasts will only be introduced after point-in-time data controls, chronological walk-forward validation and probability calibration.

## Upload to GitHub
In `Glia-web/efi-equity-forecast-intelligence`, choose **Add file → Upload files** and upload `app.py` and `requirements.txt` from this pack. Commit to `main`.

## Deploy free
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app**.
3. Repository: `Glia-web/efi-equity-forecast-intelligence`
4. Branch: `main`
5. Main file path: `app.py`
6. Deploy. Streamlit will provide the dashboard URL.

No paid data subscription or API key is required for this prototype. Yahoo Finance access through `yfinance` is unofficial and may be delayed, incomplete or rate-limited.
