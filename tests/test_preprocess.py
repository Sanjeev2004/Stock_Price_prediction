import numpy as np
import pandas as pd
import pytest

from stock_prediction.data import load_close_csv, prepare_close
from stock_prediction.preprocess import (
    fit_scaler,
    inverse_transform,
    make_sequences,
    split_bounds,
    transform_series,
)


def test_split_bounds_are_ordered_prefixes():
    train_end, val_end = split_bounds(400, 0.70, 0.15)
    assert train_end == 280
    assert val_end == 340
    assert 0 < train_end < val_end < 400


def test_split_bounds_reject_ratios_that_consume_the_series():
    with pytest.raises(ValueError):
        split_bounds(100, 0.8, 0.2)
    with pytest.raises(ValueError):
        split_bounds(100, 0.0, 0.2)


def test_sequences_use_only_past_closes_and_include_the_last_row():
    scaled = np.arange(10, dtype=float)
    windows, targets, indices = make_sequences(scaled, look_back=3)
    assert indices[-1] == 9
    assert targets[-1, 0] == 9
    assert list(windows[-1, :, 0]) == [6, 7, 8]
    assert 9 not in windows[-1, :, 0]
    assert len(windows) == len(scaled) - 3


def test_scaler_fit_ignores_a_future_spike():
    train = np.linspace(10, 20, 50)
    spiked = np.concatenate([train, np.array([1000.0])])
    scaler = fit_scaler(train)
    leaked = fit_scaler(spiked)
    assert scaler.data_max_[0] == pytest.approx(20)
    assert leaked.data_max_[0] == pytest.approx(1000)
    restored = inverse_transform(scaler, transform_series(scaler, np.array([15.0])))
    assert restored[0] == pytest.approx(15)


def test_prepare_close_flattens_yfinance_multiindex():
    index = pd.to_datetime(["2020-01-02", "2020-01-03"])
    frame = pd.DataFrame(
        [[10.0, 9.0], [11.0, 10.5]],
        index=index,
        columns=pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Open", "AAPL")]),
    )
    close = prepare_close(frame)
    assert list(close.to_numpy()) == [10.0, 11.0]
    assert close.index[0].tzinfo is None


def test_prepare_close_accepts_ticker_then_field_layout():
    index = pd.to_datetime(["2020-01-02"])
    frame = pd.DataFrame(
        [[12.5]],
        index=index,
        columns=pd.MultiIndex.from_tuples([("MSFT", "Close")]),
    )
    close = prepare_close(frame)
    assert close.iloc[0] == pytest.approx(12.5)


def test_load_close_csv_roundtrip(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("Date,Close\n2020-01-02,10\n2020-01-01,9\n2020-01-02,10.5\n")
    close = load_close_csv(path)
    assert list(close.to_numpy()) == [9.0, 10.5]
    assert str(close.index[0].date()) == "2020-01-01"


def test_prepare_close_rejects_non_positive_prices():
    frame = pd.DataFrame({"Close": [1.0, 0.0]})
    with pytest.raises(ValueError):
        prepare_close(frame)
