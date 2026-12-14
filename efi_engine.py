"""Feature engineering, time-ordered model fitting and honest holdout evaluation."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, brier_score_loss

HORIZONS = {"6M": 6, "12M": 12}
FEATURES = [
    "mom_1m", "mom_3m", "mom_6m", "mom_12m", "vol_3m", "vol_6m", "vol_12m",
    "drawdown_12m", "price_sma_6m", "price_sma_12m", "price_sma_24m",
    "relative_mom_6m", "relative_mom_12m", "beta_12m", "market_mom_6m", "market_vol_6m"
]


def _monthly_last(series: pd.Series) -> pd.Series:
    """Month-end observations labelled with the actual final trading date."""
    grouped = series.groupby(series.index.to_period("M"))
    values = grouped.last()
    actual_dates = grouped.apply(lambda x: x.index[-1])
    values.index = pd.DatetimeIndex(actual_dates.to_list())
    return values


def build_feature_panel(prices: dict[str, pd.DataFrame], benchmarks: dict[str, pd.Series], ticker_region: dict[str, str]) -> pd.DataFrame:
    """Create month-end features and forward-return labels from adjusted prices."""
    panel = []
    benchmark_monthly = {k: _monthly_last(v.dropna()) for k, v in benchmarks.items()}
    for ticker, frame in prices.items():
        if "Close" not in frame:
            continue
        close = frame["Close"].dropna().astype(float)
        if len(close) < 520:
            continue
        monthly = _monthly_last(close)
        if len(monthly) < 30:
            continue
        ret = monthly.pct_change()
        region = ticker_region.get(ticker, "United States")
        bench = benchmark_monthly.get(region)
        if bench is None or bench.empty:
            continue
        bench = bench.reindex(monthly.index).ffill()
        bench_ret = bench.pct_change()
        f = pd.DataFrame(index=monthly.index)
        f["mom_1m"] = monthly.pct_change(1)
        f["mom_3m"] = monthly.pct_change(3)
        f["mom_6m"] = monthly.pct_change(6)
        f["mom_12m"] = monthly.pct_change(12)
        # Exclude the most recent month from momentum to reduce short-term reversal noise.
        f[["mom_1m", "mom_3m", "mom_6m", "mom_12m"]] = f[["mom_1m", "mom_3m", "mom_6m", "mom_12m"]].shift(1)
        f["vol_3m"] = ret.rolling(3).std() * np.sqrt(12)
        f["vol_6m"] = ret.rolling(6).std() * np.sqrt(12)
        f["vol_12m"] = ret.rolling(12).std() * np.sqrt(12)
        f["drawdown_12m"] = monthly / monthly.rolling(12).max() - 1
        f["price_sma_6m"] = monthly / monthly.rolling(6).mean() - 1
        f["price_sma_12m"] = monthly / monthly.rolling(12).mean() - 1
        f["price_sma_24m"] = monthly / monthly.rolling(24).mean() - 1
        bench_mom6 = bench.pct_change(6).shift(1)
        bench_mom12 = bench.pct_change(12).shift(1)
        f["relative_mom_6m"] = f["mom_6m"] - bench_mom6
        f["relative_mom_12m"] = f["mom_12m"] - bench_mom12
        covariance = ret.rolling(12).cov(bench_ret)
        variance = bench_ret.rolling(12).var().replace(0, np.nan)
        f["beta_12m"] = covariance / variance
        f["market_mom_6m"] = bench_mom6
        f["market_vol_6m"] = bench_ret.rolling(6).std() * np.sqrt(12)
        for name, months in HORIZONS.items():
            f[f"target_{name}"] = monthly.shift(-months) / monthly - 1
        f["Ticker"] = ticker
        f["Region"] = region
        f["Price"] = monthly
        panel.append(f.reset_index(names="Date"))
    if not panel:
        return pd.DataFrame()
    data = pd.concat(panel, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"])
    return data.replace([np.inf, -np.inf], np.nan)


def _model_bundle(seed: int = 17):
    return {
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=180, max_depth=6, min_samples_leaf=8,
                                  max_features=0.85, n_jobs=-1, random_state=seed)
        ),
        "Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(max_iter=180, learning_rate=0.045, max_leaf_nodes=15,
                                          l2_regularization=2.0, random_state=seed)
        ),
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=12.0))
    }


def fit_forecast(data: pd.DataFrame, horizon: str) -> tuple[pd.DataFrame, dict]:
    """Fit ensemble and evaluate a final chronological holdout with horizon purge."""
    target = f"target_{horizon}"
    usable = data.dropna(subset=[target]).copy()
    usable = usable.sort_values("Date")
    dates = np.array(sorted(usable["Date"].unique()))
    if len(dates) < 48 or usable["Ticker"].nunique() < 8:
        return pd.DataFrame(), {"error": "Not enough cross-sectional history for a defensible model."}
    holdout_start_idx = max(int(len(dates) * 0.80), 30)
    holdout_start = pd.Timestamp(dates[holdout_start_idx])
    purge_months = HORIZONS[horizon]
    purge_cutoff = holdout_start - pd.DateOffset(months=purge_months)
    train = usable[usable["Date"] < purge_cutoff]
    test = usable[usable["Date"] >= holdout_start]
    if len(train) < 300 or len(test) < 50:
        return pd.DataFrame(), {"error": "Insufficient observations after the time-based holdout and purge."}
    X_train, y_train = train[FEATURES], train[target]
    X_test, y_test = test[FEATURES], test[target]
    models = _model_bundle()
    test_preds = []
    for model in models.values():
        model.fit(X_train, y_train)
        test_preds.append(model.predict(X_test))
    pred_test = np.mean(test_preds, axis=0)
    positive_model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_leaf=10,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=23)
    )
    positive_model.fit(X_train, (y_train > 0).astype(int))
    prob_test = positive_model.predict_proba(X_test)[:, 1]
    actual_class = (y_test > 0).astype(int)
    metrics = {
        "holdout_start": holdout_start.date().isoformat(),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "mae": float(mean_absolute_error(y_test, pred_test)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred_test))),
        "directional_accuracy": float(accuracy_score(actual_class, pred_test > 0)),
        "probability_brier_score": float(brier_score_loss(actual_class, prob_test)),
        "test_mean_actual_return": float(y_test.mean()),
        "test_mean_predicted_return": float(np.mean(pred_test)),
        "baseline_zero_mae": float(mean_absolute_error(y_test, np.zeros(len(y_test))))
    }
    # Refit on every sample whose full forward label is already known as of latest data.
    final_models = _model_bundle()
    X_all, y_all = usable[FEATURES], usable[target]
    final_predictions = []
    for model in final_models.values():
        model.fit(X_all, y_all)
        final_predictions.append(model.predict(data.dropna(subset=FEATURES).sort_values("Date")[FEATURES]))
    current = data.dropna(subset=FEATURES).sort_values("Date").groupby("Ticker", as_index=False).tail(1).copy()
    # Align current rows with the most recently fitted predictions.
    current_X = current[FEATURES]
    per_model = [m.predict(current_X) for m in final_models.values()]
    current["Expected return %"] = np.mean(per_model, axis=0) * 100
    final_classifier = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=180, max_depth=6, min_samples_leaf=10,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=23)
    )
    final_classifier.fit(X_all, (y_all > 0).astype(int))
    current["Model probability positive %"] = final_classifier.predict_proba(current_X)[:, 1] * 100
    current["Annualised volatility %"] = current["vol_12m"] * 100
    current["Risk-adjusted score"] = current["Expected return %"] / current["Annualised volatility %"].replace(0, np.nan)
    current["Horizon"] = horizon
    current["Model status"] = "Experimental; probability not calibrated"
    return current[["Ticker", "Region", "Date", "Price", "Expected return %", "Model probability positive %",
                    "Annualised volatility %", "Risk-adjusted score", "Horizon", "Model status"]], metrics
