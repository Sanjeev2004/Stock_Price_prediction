"""Forecast models that share a fit/predict interface.

Both models consume windows of shape ``(samples, look_back, 1)`` in scaled
space and return scaled predictions of shape ``(samples, 1)``. Callers invert
the training scaler before scoring in price units.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge


def require_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "LSTM training needs TensorFlow. Install it with: pip install -r requirements-lstm.txt"
        ) from exc
    return tf


class RidgeForecaster:
    """Ridge regression on flattened lag windows.

    The penalty is chosen by validation MSE. The selected model is then fit
    on the training windows only. Validation rows are not part of that fit,
    and test rows are never seen here.
    """

    def __init__(
        self,
        look_back: int,
        alpha: float = 1.0,
        alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
    ):
        self.look_back = look_back
        self.alpha = float(alpha)
        self.alphas = tuple(float(value) for value in alphas)
        self.model: Ridge | None = None

    def _flat(self, x: np.ndarray) -> np.ndarray:
        array = np.asarray(x, dtype=float)
        return array.reshape(len(array), -1)

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        x_train_flat = self._flat(x_train)
        y_train_flat = np.asarray(y_train, dtype=float).reshape(-1)
        alpha = self.alpha
        if x_val is not None and y_val is not None and len(x_val) > 0:
            alpha = self._select_alpha(x_train_flat, y_train_flat, x_val, y_val)
        self.alpha = float(alpha)
        self.model = Ridge(alpha=self.alpha)
        self.model.fit(x_train_flat, y_train_flat)
        return self

    def _select_alpha(self, x_train, y_train, x_val, y_val) -> float:
        y_val_flat = np.asarray(y_val, dtype=float).reshape(-1)
        x_val_flat = self._flat(x_val)
        best_alpha = self.alphas[0]
        best_mse = np.inf
        for alpha in self.alphas:
            candidate = Ridge(alpha=alpha)
            candidate.fit(x_train, y_train)
            predicted = candidate.predict(x_val_flat)
            mse = float(np.mean((predicted - y_val_flat) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
        return best_alpha

    def predict(self, x) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("RidgeForecaster is not fit.")
        predicted = self.model.predict(self._flat(x))
        return np.asarray(predicted, dtype=float).reshape(-1, 1)


class LSTMForecaster:
    """One LSTM layer and a linear output. Same architecture as the notebook.

    The original notebook used 50 units, Adam, and mean squared error. Those
    are the defaults. Early stopping watches validation loss and restores the
    best weights. Training windows are not shuffled.
    """

    def __init__(
        self,
        look_back: int,
        units: int = 50,
        epochs: int = 10,
        batch_size: int = 32,
        seed: int = 42,
        patience: int = 3,
    ):
        self.look_back = look_back
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.patience = patience
        self.model = None

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        tf = require_tensorflow()
        tf.keras.utils.set_random_seed(self.seed)
        self.model = self._build()
        fit_kwargs = {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "shuffle": False,
            "verbose": 0,
        }
        callbacks = []
        if x_val is not None and y_val is not None and len(x_val) > 0:
            fit_kwargs["validation_data"] = (x_val, y_val)
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.patience,
                restore_best_weights=True,
            )
            callbacks.append(early_stopping)
        self.model.fit(x_train, y_train, callbacks=callbacks, **fit_kwargs)
        return self

    def _build(self):
        tf = require_tensorflow()
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(self.look_back, 1)),
                tf.keras.layers.LSTM(self.units),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mean_squared_error")
        return model

    def predict(self, x) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LSTMForecaster is not fit.")
        predicted = self.model.predict(np.asarray(x, dtype=float), verbose=0)
        return np.asarray(predicted, dtype=float).reshape(-1, 1)

    def save(self, directory: Path) -> None:
        if self.model is None:
            raise RuntimeError("LSTMForecaster is not fit.")
        self.model.save(str(Path(directory) / "model.keras"))

    @classmethod
    def load(cls, directory: Path, metadata: dict) -> "LSTMForecaster":
        tf = require_tensorflow()
        forecaster = cls(
            look_back=int(metadata["look_back"]),
            units=int(metadata.get("units", 50)),
            epochs=int(metadata.get("epochs", 10)),
            batch_size=int(metadata.get("batch_size", 32)),
            seed=int(metadata.get("seed", 42)),
        )
        forecaster.model = tf.keras.models.load_model(str(Path(directory) / "model.keras"))
        return forecaster


def build_forecaster(name: str, *, look_back: int, seed: int, epochs: int, units: int):
    if name == "ridge":
        return RidgeForecaster(look_back=look_back)
    if name == "lstm":
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")
        if units < 1:
            raise ValueError("units must be at least 1.")
        return LSTMForecaster(look_back=look_back, units=units, epochs=epochs, seed=seed)
    raise ValueError("model must be 'lstm' or 'ridge'.")
