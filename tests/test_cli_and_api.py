import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from stock_prediction.cli import main
from stock_prediction.pipeline import DISCLAIMER


def _write_csv(path: Path, prices: np.ndarray) -> None:
    index = pd.bdate_range("2018-01-01", periods=len(prices))
    frame = pd.DataFrame({"Date": index.strftime("%Y-%m-%d"), "Close": prices})
    frame.to_csv(path, index=False)


def _prices(n: int = 220) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(n)
    return 40 + 0.08 * t + np.sin(t / 6) + rng.normal(0, 0.2, size=n)


def test_cli_train_evaluate_predict_roundtrip(tmp_path, capsys):
    csv_path = tmp_path / "prices.csv"
    prices = _prices()
    _write_csv(csv_path, prices)
    artifacts = tmp_path / "artifacts"
    common = ["--csv", str(csv_path), "--artifacts", str(artifacts)]
    assert (
        main(["train", "--tickers", "demo", "--model", "ridge", "--look-back", "10", *common])
        == 0
    )
    training_log = capsys.readouterr().out
    assert "Test metrics" in training_log
    assert "Persistence baseline" in training_log
    assert DISCLAIMER in training_log

    metadata = json.loads((artifacts / "DEMO" / "metadata.json").read_text())
    train_end = int(len(prices) * 0.70)
    assert metadata["model_type"] == "ridge"
    assert metadata["ticker"] == "DEMO"
    assert metadata["train_end"] == train_end
    assert metadata["train_close_max"] == pytest.approx(float(prices[:train_end].max()))
    assert set(metadata["metrics"]["model"]) >= {"rmse", "mae", "mape_percent", "directional_accuracy"}
    assert "directional_accuracy" not in metadata["metrics"]["persistence"]

    assert main(["evaluate", "--ticker", "DEMO", *common]) == 0
    evaluation_log = capsys.readouterr().out
    assert "Recomputed on the saved model" in evaluation_log
    assert f"{metadata['metrics']['model']['rmse']:.4f}" in evaluation_log

    assert main(["predict", "--ticker", "DEMO", *common]) == 0
    prediction_log = capsys.readouterr().out
    assert "Predicted next close:" in prediction_log
    assert DISCLAIMER in prediction_log


def test_cli_rejects_a_different_series_for_evaluate(tmp_path):
    csv_path = tmp_path / "prices.csv"
    _write_csv(csv_path, _prices())
    artifacts = tmp_path / "artifacts"
    assert (
        main(
            [
                "train",
                "--tickers",
                "DEMO",
                "--model",
                "ridge",
                "--csv",
                str(csv_path),
                "--artifacts",
                str(artifacts),
                "--look-back",
                "8",
            ]
        )
        == 0
    )
    other = tmp_path / "other.csv"
    _write_csv(other, _prices(180))
    assert (
        main(
            [
                "evaluate",
                "--ticker",
                "DEMO",
                "--csv",
                str(other),
                "--artifacts",
                str(artifacts),
            ]
        )
        == 1
    )


def test_api_predicts_from_a_saved_artifact_and_does_not_invent_sentiment(tmp_path):
    csv_path = tmp_path / "prices.csv"
    prices = _prices()
    _write_csv(csv_path, prices)
    artifacts = tmp_path / "artifacts"
    assert (
        main(
            [
                "train",
                "--tickers",
                "AAPL",
                "--model",
                "ridge",
                "--csv",
                str(csv_path),
                "--artifacts",
                str(artifacts),
                "--look-back",
                "12",
            ]
        )
        == 0
    )
    series = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date")["Close"]

    def loader(ticker: str):
        assert ticker == "AAPL"
        return series

    with TestClient(create_app(artifacts_dir=artifacts, data_loader=loader)) as client:
        missing = client.post("/predict", json={"company": "MSFT"})
        assert missing.status_code == 503
        assert "No trained artifact" in missing.json()["detail"]

        response = client.post("/predict", json={"company": "aapl"})
        assert response.status_code == 200
        body = response.json()
        assert body["company"] == "AAPL"
        assert body["model_type"] == "ridge"
        assert body["disclaimer"] == DISCLAIMER
        assert body["predicted_close"] > 5
        assert len(body["history"]) == 12
        assert body["last_close"] == pytest.approx(float(prices[-1]))

        sentiment = client.get("/sentiment/AAPL")
        assert sentiment.status_code == 200
        payload = sentiment.json()
        assert payload["available"] is False
        assert payload["sentiment_score"] is None

        listed = client.get("/models")
        assert listed.json()["tickers"] == ["AAPL"]


def test_readme_and_notebook_do_not_reuse_old_notebook_scores():
    readme = Path("README.md").read_text()
    notebook = Path("Stock_Price_Prediction.ipynb").read_text()
    banned = [
        "1.7208306075541517",
        "3.324711770306784",
        "1.3197258426148917",
        "190.04237365722656",
        "372.2452392578125",
        "139.00982666015625",
        "{{evaluation_results",
    ]
    for snippet in banned:
        assert snippet not in readme
        assert snippet not in notebook
