"""HTTP API for a saved next-day close model.

Start it from the repository root:

    uvicorn backend.main:app --reload

Predictions need an artifact written by ``python -m stock_prediction.cli train``.
News sentiment is not implemented and is not filled in with a constant.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from stock_prediction.artifacts import load_artifact
from stock_prediction.data import fetch_recent_close
from stock_prediction.pipeline import DISCLAIMER
from stock_prediction.predict import predict_next_close

REPO_ROOT = Path(__file__).resolve().parents[1]
TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")


def artifacts_dir_from_env() -> Path:
    configured = os.environ.get("STOCK_ARTIFACTS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return REPO_ROOT / "artifacts"


class PredictRequest(BaseModel):
    company: str = Field(..., min_length=1, max_length=12, examples=["AAPL"])


def create_app(artifacts_dir: Path | None = None, data_loader=None) -> FastAPI:
    model_dir = Path(artifacts_dir) if artifacts_dir is not None else artifacts_dir_from_env()
    load_prices = data_loader or fetch_recent_close
    app = FastAPI(
        title="Stock close forecast",
        version="1.0.0",
        description=DISCLAIMER,
    )
    origins = [
        origin.strip()
        for origin in os.environ.get(
            "FRONTEND_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/ping")
    def ping():
        return {"status": "ok"}

    @app.get("/models")
    def list_models():
        tickers = []
        if model_dir.is_dir():
            for path in sorted(model_dir.iterdir()):
                if path.is_dir() and (path / "metadata.json").is_file():
                    tickers.append(path.name)
        return {"tickers": tickers}

    @app.post("/predict")
    def predict(body: PredictRequest):
        ticker = body.company.strip().upper()
        if not TICKER_PATTERN.fullmatch(ticker):
            raise HTTPException(status_code=400, detail="Invalid ticker symbol.")
        try:
            loaded = load_artifact(model_dir / ticker)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"No trained artifact for {ticker}. From the repo root run: "
                    f"python -m stock_prediction.cli train --tickers {ticker} --model ridge"
                ),
            ) from exc
        try:
            series = load_prices(ticker)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Could not download recent prices for {ticker}.",
            ) from exc
        try:
            forecast = predict_next_close(
                loaded["forecaster"],
                loaded["scaler"],
                series,
                int(loaded["metadata"]["look_back"]),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metadata = loaded["metadata"]
        return {
            "company": ticker,
            "model_type": metadata.get("model_type"),
            "training_end": metadata.get("end"),
            "last_date": forecast["last_date"],
            "last_close": forecast["last_close"],
            "predicted_close": forecast["predicted_close"],
            "look_back": forecast["look_back"],
            "history": forecast["history"],
            "disclaimer": DISCLAIMER,
        }

    @app.get("/sentiment/{company}")
    def sentiment(company: str):
        ticker = company.strip().upper()
        if not TICKER_PATTERN.fullmatch(ticker):
            raise HTTPException(status_code=400, detail="Invalid ticker symbol.")
        return {
            "company": ticker,
            "available": False,
            "sentiment_score": None,
            "detail": (
                "News sentiment is not implemented. "
                "This service does not return a placeholder score."
            ),
        }

    return app


app = create_app()
