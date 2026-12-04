"""LSTM coverage that runs only when TensorFlow is installed.

CI installs requirements.txt and skips the training test. Install
requirements-lstm.txt to run it locally.
"""

import numpy as np
import pandas as pd
import pytest

from stock_prediction.models import LSTMForecaster, require_tensorflow
from stock_prediction.pipeline import run_experiment


def test_lstm_import_error_names_the_requirements_file(monkeypatch):
    real_import = __import__

    def blocked(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "tensorflow" or name.startswith("tensorflow."):
            raise ImportError("tensorflow is not installed")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", blocked)
    with pytest.raises(ImportError, match="requirements-lstm.txt"):
        require_tensorflow()


def test_lstm_holdout_reports_a_ridge_baseline(tmp_path):
    pytest.importorskip("tensorflow")
    n = 80
    prices = 20 + 0.1 * np.arange(n)
    series = pd.Series(prices, index=pd.bdate_range("2020-01-01", periods=n))
    result = run_experiment(
        series,
        look_back=5,
        model="lstm",
        epochs=1,
        units=4,
        ticker="DEMO",
    )
    assert result["model_type"] == "lstm"
    assert result["n_test"] > 0
    assert result["metrics"]["model"]["rmse"] > 0
    assert result["metrics"]["ridge_baseline"]["rmse"] > 0
    assert result["metrics"]["persistence"]["rmse"] > 0

    destination = tmp_path / "lstm"
    destination.mkdir()
    result["forecaster"].save(destination)
    loaded = LSTMForecaster.load(
        destination,
        {"look_back": 5, "units": 4, "epochs": 1, "batch_size": 32, "seed": 42},
    )
    predicted = loaded.predict(np.zeros((2, 5, 1)))
    assert predicted.shape == (2, 1)
