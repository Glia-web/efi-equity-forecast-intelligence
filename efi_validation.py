"""Repeated chronological walk-forward validation for EFI forecasts.

This module deliberately uses date-based folds and a horizon-length purge.
It compares the ensemble with simple, transparent baselines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

from efi_engine import FEATURES, HORIZONS, _model_bundle


def walk_forward_evaluate(data: pd.DataFrame, horizon: str, max_folds: int = 5, test_months: int = 6) -> dict:
    """Evaluate on successive unseen date blocks; purge overlapping labels.

    Returns aggregate out-of-sample metrics and per-fold diagnostics. A fold is
    skipped if it does not have enough training or test observations.
    """
    if horizon not in HORIZONS:
        return {"error": f"Unsupported horizon: {horizon}"}

    target = f"target_{horizon}"
    usable = data.dropna(subset=[target]).copy().sort_values("Date")
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(usable["Date"]).unique()))
    if len(dates) < 60:
        return {"error": "At least 60 usable month-end dates are required for walk-forward validation."}

    # Start late enough to retain a meaningful training history. Keep the most
    # recent folds, but never let a fold's training labels overlap its test.
    first_test_idx = max(36, int(len(dates) * 0.65))
    candidate_starts = list(range(first_test_idx, len(dates), test_months))
    candidate_starts = candidate_starts[-max_folds:]
    all_actual, all_pred, all_prob = [], [], []
    all_zero_pred, all_mean_pred, all_momentum_pred = [], [], []
    all_actual_class, all_majority_prob = [], []
    fold_rows = []
    purge_months = HORIZONS[horizon]

    for fold_no, start_idx in enumerate(candidate_starts, start=1):
        start_date = pd.Timestamp(dates[start_idx])
        end_idx = min(start_idx + test_months, len(dates))
        end_date = pd.Timestamp(dates[end_idx]) if end_idx < len(dates) else pd.Timestamp.max
        purge_cutoff = start_date - pd.DateOffset(months=purge_months)
        train = usable[usable["Date"] < purge_cutoff]
        test = usable[(usable["Date"] >= start_date) & (usable["Date"] < end_date)]
        if len(train) < 300 or len(test) < 50:
            continue

        X_train, y_train = train[FEATURES], train[target]
        X_test, y_test = test[FEATURES], test[target]
        model_predictions = []
        for model in _model_bundle(seed=17).values():
            model.fit(X_train, y_train)
            model_predictions.append(model.predict(X_test))
        prediction = np.mean(model_predictions, axis=0)

        classifier = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=180, max_depth=6, min_samples_leaf=10,
                class_weight="balanced_subsample", n_jobs=-1, random_state=23,
            ),
        )
        y_train_class = (y_train > 0).astype(int)
        classifier.fit(X_train, y_train_class)
        probability = classifier.predict_proba(X_test)[:, 1]
        actual_class = (y_test > 0).astype(int).to_numpy()

        actual = y_test.to_numpy()
        zero_prediction = np.zeros(len(test))
        mean_prediction = np.full(len(test), float(y_train.mean()))
        momentum_prediction = test["mom_12m"].fillna(0).to_numpy()
        majority_probability = np.full(len(test), float(y_train_class.mean()))

        all_actual.extend(actual)
        all_pred.extend(prediction)
        all_prob.extend(probability)
        all_zero_pred.extend(zero_prediction)
        all_mean_pred.extend(mean_prediction)
        all_momentum_pred.extend(momentum_prediction)
        all_actual_class.extend(actual_class)
        all_majority_prob.extend(majority_probability)
        fold_rows.append({
            "Fold": fold_no,
            "Test start": start_date.date().isoformat(),
            "Observations": int(len(test)),
            "Train observations": int(len(train)),
            "Model directional accuracy %": float(accuracy_score(actual_class, prediction > 0) * 100),
            "Model MAE pp": float(mean_absolute_error(actual, prediction) * 100),
        })

    if len(all_actual) < 150 or len(fold_rows) < 3:
        return {"error": "Fewer than three adequately sized walk-forward folds were available. Use 10 years of data and both markets."}

    y = np.asarray(all_actual)
    pred = np.asarray(all_pred)
    prob = np.asarray(all_prob)
    actual_class = np.asarray(all_actual_class)
    zero_pred = np.asarray(all_zero_pred)
    mean_pred = np.asarray(all_mean_pred)
    momentum_pred = np.asarray(all_momentum_pred)
    majority_prob = np.asarray(all_majority_prob)

    metrics = {
        "folds": len(fold_rows),
        "observations": len(y),
        "first_test_date": fold_rows[0]["Test start"],
        "last_test_date": fold_rows[-1]["Test start"],
        "model_mae_pp": float(mean_absolute_error(y, pred) * 100),
        "zero_baseline_mae_pp": float(mean_absolute_error(y, zero_pred) * 100),
        "historical_mean_baseline_mae_pp": float(mean_absolute_error(y, mean_pred) * 100),
        "model_directional_accuracy_pct": float(accuracy_score(actual_class, pred > 0) * 100),
        "momentum_directional_accuracy_pct": float(accuracy_score(actual_class, momentum_pred > 0) * 100),
        "majority_directional_accuracy_pct": float(max(actual_class.mean(), 1 - actual_class.mean()) * 100),
        "model_brier_score": float(brier_score_loss(actual_class, prob)),
        "majority_brier_score": float(brier_score_loss(actual_class, majority_prob)),
        "rmse_pp": float(np.sqrt(mean_squared_error(y, pred)) * 100),
        "fold_detail": fold_rows,
    }
    metrics["mae_improvement_vs_zero_pct"] = float(
        (1 - metrics["model_mae_pp"] / metrics["zero_baseline_mae_pp"]) * 100
    ) if metrics["zero_baseline_mae_pp"] else 0.0
    return metrics
