"""Chronological split, train-only scaling, and lag sequences.

The scaler is fit on closes whose timestamps fall in the training prefix.
Test closes never enter ``MinMaxScaler.fit``. A sequence that predicts day
``t`` contains closes from ``t - look_back`` through ``t - 1`` only.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def split_bounds(n_obs: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    """Return ``(train_end, val_end)`` as integer prefixes of a series.

    Rows ``[0, train_end)`` are train, ``[train_end, val_end)`` are validation,
    and ``[val_end, n_obs)`` are test. The cut is by row order, which is time
    order after the series has been sorted.
    """
    if n_obs < 3:
        raise ValueError("Need at least 3 observations to form train, validation, and test splits.")
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")
    train_end = int(n_obs * train_ratio)
    val_end = int(n_obs * (train_ratio + val_ratio))
    if val_end >= n_obs:
        val_end = n_obs - 1
    if not (0 < train_end < val_end < n_obs):
        raise ValueError(
            "Split ratios produced an empty train, validation, or test segment. "
            "Use a longer series or ratios that leave all three segments nonempty."
        )
    return train_end, val_end


def fit_scaler(train_values: np.ndarray) -> MinMaxScaler:
    """Fit a 0-1 scaler on training closes only."""
    values = np.asarray(train_values, dtype=float).reshape(-1, 1)
    if len(values) == 0:
        raise ValueError("Cannot fit a scaler on an empty training series.")
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(values)
    return scaler


def transform_series(scaler: MinMaxScaler, values: np.ndarray) -> np.ndarray:
    transformed = scaler.transform(np.asarray(values, dtype=float).reshape(-1, 1))
    return transformed.reshape(-1)


def inverse_transform(scaler: MinMaxScaler, values: np.ndarray) -> np.ndarray:
    restored = scaler.inverse_transform(np.asarray(values, dtype=float).reshape(-1, 1))
    return restored.reshape(-1)


def make_sequences(scaled: np.ndarray, look_back: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``X[t] = scaled[t-look_back:t]``, ``y[t] = scaled[t]``.

    The last observation is a target. The original notebook stopped one step
    early (``range(len - look_back - 1)``), so the final close was never used
    as a label.
    """
    series = np.asarray(scaled, dtype=float).reshape(-1)
    if look_back < 1:
        raise ValueError("look_back must be at least 1.")
    if len(series) <= look_back:
        raise ValueError(
            f"Need more than {look_back} closes to build one sequence; got {len(series)}."
        )
    windows = []
    targets = []
    indices = []
    for target_index in range(look_back, len(series)):
        windows.append(series[target_index - look_back : target_index])
        targets.append(series[target_index])
        indices.append(target_index)
    x = np.asarray(windows, dtype=float).reshape(-1, look_back, 1)
    y = np.asarray(targets, dtype=float).reshape(-1, 1)
    return x, y, np.asarray(indices, dtype=int)
