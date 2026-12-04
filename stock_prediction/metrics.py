"""Error metrics on the original price scale."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def _flat(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(-1)


def mape_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error, in percent (10.0 means 10%)."""
    actual = _flat(y_true)
    predicted = _flat(y_pred)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted closes must have the same length.")
    if np.any(actual == 0):
        raise ValueError("MAPE is undefined when an actual close is 0.")
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100.0)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, previous: np.ndarray) -> float | None:
    """Fraction of days where the sign of the close-to-close move matches.

    Days with no actual move are excluded. A flat forecast (predicted change
    of zero) does not match a nonzero move.
    """
    actual = _flat(y_true)
    predicted = _flat(y_pred)
    prior = _flat(previous)
    true_delta = actual - prior
    pred_delta = predicted - prior
    moved = np.abs(true_delta) > 1e-12
    if not np.any(moved):
        return None
    matches = np.sign(true_delta[moved]) == np.sign(pred_delta[moved])
    return float(np.mean(matches))


def regression_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    previous: np.ndarray | None = None,
    *,
    include_direction: bool = True,
) -> dict:
    """RMSE and MAE in price units, plus MAPE in percent.

    Directional accuracy is omitted for the persistence baseline, which
    predicts a zero change, so a direction is not defined for it.
    """
    actual = _flat(y_true)
    predicted = _flat(y_pred)
    scores = {
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mape_percent": mape_percent(actual, predicted),
    }
    if include_direction:
        if previous is None:
            raise ValueError("previous closes are required to score direction.")
        scores["directional_accuracy"] = directional_accuracy(actual, predicted, previous)
    return scores
