import numpy as np
import pytest

from stock_prediction.metrics import directional_accuracy, mape_percent, regression_scores


def test_perfect_forecast_has_zero_error():
    actual = np.array([10.0, 20.0, 30.0])
    scores = regression_scores(actual, actual, previous=np.array([9.0, 19.0, 29.0]))
    assert scores["rmse"] == pytest.approx(0.0)
    assert scores["mae"] == pytest.approx(0.0)
    assert scores["mape_percent"] == pytest.approx(0.0)
    assert scores["directional_accuracy"] == pytest.approx(1.0)


def test_mape_is_reported_in_percent():
    assert mape_percent(np.array([100.0]), np.array([90.0])) == pytest.approx(10.0)


def test_mape_rejects_a_zero_close():
    with pytest.raises(ValueError):
        mape_percent(np.array([0.0, 10.0]), np.array([1.0, 10.0]))


def test_flat_forecast_does_not_get_credit_for_direction():
    accuracy = directional_accuracy(
        np.array([10.0, 12.0]),
        np.array([9.0, 10.0]),
        previous=np.array([9.0, 10.0]),
    )
    assert accuracy == pytest.approx(0.0)


def test_persistence_scores_omit_direction():
    actual = np.array([10.0, 12.0])
    previous = np.array([9.0, 10.0])
    scores = regression_scores(actual, previous, include_direction=False)
    assert "directional_accuracy" not in scores
    assert scores["mae"] == pytest.approx(1.5)
