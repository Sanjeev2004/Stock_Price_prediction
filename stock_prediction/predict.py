"""One-step forecast from the last look-back closes."""

from __future__ import annotations

import pandas as pd

from stock_prediction.pipeline import DISCLAIMER, coerce_close
from stock_prediction.preprocess import inverse_transform, transform_series


def date_label(value) -> str:
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_localize(None)
        return value.date().isoformat()
    return str(value)


def predict_next_close(forecaster, scaler, close, look_back: int) -> dict:
    """Forecast the close that follows the last row of ``close``.

    The window is scaled with the saved training scaler. It is not refit on
    the recent window.
    """
    series = coerce_close(close)
    if look_back < 1:
        raise ValueError("look_back must be at least 1.")
    if len(series) < look_back:
        raise ValueError(f"Need at least {look_back} closes to predict; got {len(series)}.")
    window = series.iloc[-look_back:]
    scaled = transform_series(scaler, window.to_numpy(dtype=float))
    predicted_scaled = forecaster.predict(scaled.reshape(1, look_back, 1))
    predicted = float(inverse_transform(scaler, predicted_scaled)[0])
    return {
        "predicted_close": predicted,
        "last_close": float(window.iloc[-1]),
        "last_date": date_label(window.index[-1]),
        "look_back": int(look_back),
        "history": [
            {"date": date_label(index), "close": float(price)}
            for index, price in window.items()
        ],
        "disclaimer": DISCLAIMER,
    }
