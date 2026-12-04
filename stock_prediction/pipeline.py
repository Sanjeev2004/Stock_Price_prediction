"""Train and score one close series without shuffling time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_prediction.metrics import regression_scores
from stock_prediction.models import RidgeForecaster, build_forecaster
from stock_prediction.preprocess import (
    fit_scaler,
    inverse_transform,
    make_sequences,
    split_bounds,
    transform_series,
)

DISCLAIMER = (
    "Not financial advice. This is a research model of the next daily close "
    "from lagged closes, not a recommendation to buy or sell."
)


def coerce_close(close: pd.Series | np.ndarray) -> pd.Series:
    if isinstance(close, pd.Series):
        series = close.copy()
    else:
        series = pd.Series(np.asarray(close, dtype=float))
    series = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    series = series.sort_index()
    if isinstance(series.index, pd.DatetimeIndex) and series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    series = series[~series.index.duplicated(keep="last")]
    if series.empty:
        raise ValueError("Close series is empty.")
    if np.any(series.to_numpy() <= 0):
        raise ValueError("Close prices must be positive.")
    series.name = "Close"
    return series


def score_holdout(
    values: np.ndarray,
    scaler,
    look_back: int,
    train_end: int,
    val_end: int,
    forecaster,
    *,
    fit_ridge_baseline: bool,
) -> dict:
    """Score one-step forecasts on the test prefix.

    Inputs are true past closes (not the model's own earlier predictions).
    This is a next-day evaluation, not a multi-day trading simulation.
    """
    if not (look_back < train_end < val_end < len(values)):
        raise ValueError(
            "look_back and the stored split do not fit this series. "
            "Evaluate needs the same ordered closes used for training."
        )
    scaled = transform_series(scaler, values)
    x, y, target_index = make_sequences(scaled, look_back)
    train_mask = target_index < train_end
    val_mask = (target_index >= train_end) & (target_index < val_end)
    test_mask = target_index >= val_end
    if not np.any(train_mask) or not np.any(test_mask):
        raise ValueError(
            "The look-back left no training or test sequences. "
            "Use a longer series or a smaller look_back."
        )

    actual = values[target_index[test_mask]]
    previous = values[target_index[test_mask] - 1]
    model_pred = inverse_transform(scaler, forecaster.predict(x[test_mask]))
    model_scores = regression_scores(actual, model_pred, previous, include_direction=True)
    persistence_scores = regression_scores(
        actual, previous, previous, include_direction=False
    )

    ridge_scores = None
    ridge_alpha = None
    if fit_ridge_baseline:
        baseline = RidgeForecaster(look_back=look_back)
        baseline.fit(x[train_mask], y[train_mask], x[val_mask], y[val_mask])
        ridge_pred = inverse_transform(scaler, baseline.predict(x[test_mask]))
        ridge_scores = regression_scores(actual, ridge_pred, previous, include_direction=True)
        ridge_alpha = baseline.alpha
    elif isinstance(forecaster, RidgeForecaster):
        ridge_alpha = forecaster.alpha

    return {
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "metrics": {
            "model": model_scores,
            "persistence": persistence_scores,
            "ridge_baseline": ridge_scores,
        },
        "ridge_alpha": None if ridge_alpha is None else float(ridge_alpha),
        "rmse_minus_persistence": float(model_scores["rmse"] - persistence_scores["rmse"]),
        "test_prediction_mean": float(np.mean(model_pred)),
    }


def run_experiment(
    close: pd.Series | np.ndarray,
    *,
    look_back: int = 60,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    model: str = "lstm",
    seed: int = 42,
    epochs: int = 10,
    units: int = 50,
    ticker: str = "",
) -> dict:
    """Fit ``model`` and score it on a later time slice.

    ``model`` is ``"lstm"`` or ``"ridge"``. The LSTM path also fits a ridge
    baseline on the same training windows so the two can be compared. The
    persistence baseline predicts that the next close equals the latest close.
    """
    series = coerce_close(close)
    values = series.to_numpy(dtype=float)
    train_end, val_end = split_bounds(len(values), train_ratio, val_ratio)
    if train_end <= look_back:
        raise ValueError(
            f"Training prefix ({train_end} rows) is not longer than look_back ({look_back}). "
            "Use more history or a shorter look_back."
        )
    scaler = fit_scaler(values[:train_end])
    scaled = transform_series(scaler, values)
    x, y, target_index = make_sequences(scaled, look_back)
    train_mask = target_index < train_end
    val_mask = (target_index >= train_end) & (target_index < val_end)

    forecaster = build_forecaster(
        model, look_back=look_back, seed=seed, epochs=epochs, units=units
    )
    forecaster.fit(x[train_mask], y[train_mask], x[val_mask], y[val_mask])
    scored = score_holdout(
        values,
        scaler,
        look_back,
        train_end,
        val_end,
        forecaster,
        fit_ridge_baseline=model != "ridge",
    )
    return {
        "ticker": ticker,
        "model_type": model,
        "look_back": look_back,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "seed": seed,
        "epochs": epochs if model == "lstm" else None,
        "units": units if model == "lstm" else None,
        "batch_size": 32 if model == "lstm" else None,
        "n_obs": int(len(values)),
        "train_end": int(train_end),
        "val_end": int(val_end),
        "train_close_min": float(scaler.data_min_[0]),
        "train_close_max": float(scaler.data_max_[0]),
        "forecaster": forecaster,
        "scaler": scaler,
        "disclaimer": DISCLAIMER,
        **scored,
    }
