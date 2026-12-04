"""Load a daily close series from a CSV or Yahoo Finance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_DATE_COLUMNS = {"date", "datetime", "timestamp"}


def prepare_close(frame: pd.DataFrame) -> pd.Series:
    """Return a sorted, de-duplicated Close series.

    yfinance sometimes returns a MultiIndex (field, ticker). The level that
    contains ``Close`` is kept. Adjusted closes are expected when the caller
    downloaded with ``auto_adjust=True``.
    """
    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex):
        chosen = None
        for level in range(df.columns.nlevels):
            labels = {str(value) for value in df.columns.get_level_values(level)}
            if "Close" in labels or "Adj Close" in labels:
                chosen = level
                break
        if chosen is None:
            df.columns = ["_".join(str(part) for part in col).strip() for col in df.columns]
        else:
            df.columns = df.columns.get_level_values(chosen)
    if "Close" in df.columns:
        close = df["Close"]
    elif "Adj Close" in df.columns:
        close = df["Adj Close"]
    else:
        raise ValueError("Price frame has no Close column.")
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    series = pd.to_numeric(close, errors="coerce").dropna().astype(float)
    series = series.sort_index()
    if isinstance(series.index, pd.DatetimeIndex) and series.index.tz is not None:
        series.index = series.index.tz_localize(None)
    series = series[~series.index.duplicated(keep="last")]
    series.name = "Close"
    if series.empty:
        raise ValueError("Close series is empty after cleaning.")
    if np.any(series.to_numpy() <= 0):
        raise ValueError("Close prices must be positive.")
    return series


def load_close_csv(path: str | Path) -> pd.Series:
    """Load a close series from a CSV with a Close column and optional date."""
    csv_path = Path(path)
    frame = pd.read_csv(csv_path)
    date_col = next((col for col in frame.columns if col.lower() in _DATE_COLUMNS), None)
    if date_col is not None:
        frame[date_col] = pd.to_datetime(frame[date_col])
        frame = frame.set_index(date_col)
    return prepare_close(frame)


def fetch_close(ticker: str, start: str, end: str) -> pd.Series:
    """Download adjusted daily closes from Yahoo Finance.

    ``end`` is exclusive, matching yfinance. ``auto_adjust=True`` is set on
    purpose: the series the original notebook downloaded already used that
    library default, and adjusted closes avoid treating splits as crashes.
    """
    import yfinance as yf

    frame = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if frame is None or frame.empty:
        raise ValueError(f"No price history returned for {ticker} between {start} and {end}.")
    series = prepare_close(frame)
    series.name = ticker.upper()
    return series


def fetch_recent_close(ticker: str, years: int = 2) -> pd.Series:
    """Download enough recent history to build a look-back window."""
    end = pd.Timestamp.utcnow().tz_localize(None).normalize() + pd.Timedelta(days=1)
    start = end - pd.DateOffset(years=years)
    return fetch_close(ticker, start.date().isoformat(), end.date().isoformat())
