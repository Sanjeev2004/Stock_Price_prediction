"""Save and load a forecaster together with the scaler it was trained with.

The checked-in ``.keras`` files were removed because they had no saved scaler
and were fit on the full sample. A forecast needs both objects from the same run.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from stock_prediction.models import LSTMForecaster, RidgeForecaster


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot store {type(value)!r} in artifact metadata.")


def save_artifact(directory: Path, forecaster, scaler, metadata: dict) -> Path:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    for stale_name in ("model.joblib", "model.keras"):
        stale = path / stale_name
        if stale.exists():
            stale.unlink()
    if isinstance(forecaster, RidgeForecaster):
        joblib.dump(forecaster, path / "model.joblib")
    elif isinstance(forecaster, LSTMForecaster):
        forecaster.save(path)
    else:
        raise TypeError(f"Unsupported forecaster type: {type(forecaster)!r}")
    joblib.dump(scaler, path / "scaler.joblib")
    (path / "metadata.json").write_text(json.dumps(_jsonable(metadata), indent=2) + "\n")
    return path


def load_artifact(directory: Path) -> dict:
    path = Path(directory)
    meta_path = path / "metadata.json"
    scaler_path = path / "scaler.joblib"
    if not meta_path.is_file() or not scaler_path.is_file():
        raise FileNotFoundError(f"No trained artifact in {path}.")
    metadata = json.loads(meta_path.read_text())
    model_type = metadata.get("model_type")
    if model_type == "ridge":
        forecaster = joblib.load(path / "model.joblib")
    elif model_type == "lstm":
        forecaster = LSTMForecaster.load(path, metadata)
    else:
        raise ValueError(f"Unknown model_type in {meta_path}: {model_type!r}")
    scaler = joblib.load(scaler_path)
    return {"forecaster": forecaster, "scaler": scaler, "metadata": metadata}
