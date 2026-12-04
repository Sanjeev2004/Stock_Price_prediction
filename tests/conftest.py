"""Shared series for pipeline tests. No network and no TensorFlow."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def close_series() -> pd.Series:
    n = 400
    rng = np.random.default_rng(0)
    t = np.arange(n)
    prices = 50 + 0.05 * t + 2 * np.sin(t / 8) + rng.normal(0, 0.3, size=n)
    index = pd.bdate_range("2018-01-01", periods=n)
    return pd.Series(prices, index=index, name="Close")
