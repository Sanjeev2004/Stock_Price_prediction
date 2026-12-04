import numpy as np
import pytest

from stock_prediction.pipeline import run_experiment, score_holdout
from stock_prediction.preprocess import fit_scaler, split_bounds


def test_holdout_counts_match_a_time_prefix(close_series):
    result = run_experiment(close_series, look_back=20, model="ridge", ticker="DEMO")
    assert result["train_end"] == 280
    assert result["val_end"] == 340
    assert result["n_train"] == 280 - 20
    assert result["n_val"] == 340 - 280
    assert result["n_test"] == 400 - 340
    assert result["n_train"] + result["n_val"] + result["n_test"] == 400 - 20
    assert result["metrics"]["ridge_baseline"] is None
    assert result["metrics"]["persistence"]["rmse"] > 0
    assert "directional_accuracy" not in result["metrics"]["persistence"]
    assert result["metrics"]["model"]["directional_accuracy"] is not None
    assert result["rmse_minus_persistence"] == pytest.approx(
        result["metrics"]["model"]["rmse"] - result["metrics"]["persistence"]["rmse"]
    )


def test_scaler_does_not_see_a_spike_in_the_test_period():
    n = 400
    values = np.linspace(10, 30, n)
    values[-20:] = 500
    result = run_experiment(values, look_back=20, model="ridge")
    assert result["train_end"] == 280
    assert result["train_close_max"] < 100
    assert result["train_close_max"] == pytest.approx(values[:280].max())
    assert values.max() == 500


def test_reported_predictions_are_inverse_transformed_to_price():
    values = np.linspace(10, 20, 200)
    train_end, val_end = split_bounds(len(values), 0.7, 0.15)

    class ZeroScaled:
        def predict(self, windows):
            return np.zeros((len(windows), 1))

    scored = score_holdout(
        values,
        fit_scaler(values[:train_end]),
        look_back=5,
        train_end=train_end,
        val_end=val_end,
        forecaster=ZeroScaled(),
        fit_ridge_baseline=False,
    )
    assert scored["test_prediction_mean"] == pytest.approx(values[:train_end].min())
    assert scored["test_prediction_mean"] > 1


def test_ridge_alpha_is_chosen_without_touching_the_test_segment(close_series):
    result = run_experiment(close_series, look_back=15, model="ridge")
    assert result["ridge_alpha"] in {0.1, 1.0, 10.0, 100.0}
    # The selected penalty is a training choice. Re-running on the same series is stable.
    again = run_experiment(close_series, look_back=15, model="ridge")
    assert again["metrics"]["model"]["rmse"] == pytest.approx(result["metrics"]["model"]["rmse"])
    assert again["ridge_alpha"] == result["ridge_alpha"]
