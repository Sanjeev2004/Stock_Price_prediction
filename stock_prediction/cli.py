"""Command line for train, evaluate, and next-day predict."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stock_prediction.artifacts import load_artifact, save_artifact
from stock_prediction.data import fetch_close, fetch_recent_close, load_close_csv
from stock_prediction.pipeline import DISCLAIMER, run_experiment, score_holdout
from stock_prediction.predict import date_label, predict_next_close


def _print_block(title: str, scores: dict | None) -> None:
    if scores is None:
        return
    print(f"{title}:")
    print(f"  rmse: {scores['rmse']:.4f}")
    print(f"  mae: {scores['mae']:.4f}")
    print(f"  mape_percent: {scores['mape_percent']:.4f}")
    if "directional_accuracy" in scores and scores["directional_accuracy"] is not None:
        print(f"  directional_accuracy: {scores['directional_accuracy']:.4f}")


def print_result(result: dict) -> None:
    ticker = result.get("ticker") or "series"
    print(f"Ticker: {ticker}")
    print(f"Model: {result['model_type']}")
    print(
        f"Rows: {result['n_obs']}  train sequences: {result['n_train']}  "
        f"val sequences: {result['n_val']}  test sequences: {result['n_test']}"
    )
    print(
        "Split: chronological prefixes "
        f"[0, {result['train_end']}), [{result['train_end']}, {result['val_end']}), "
        f"[{result['val_end']}, {result['n_obs']})"
    )
    print(
        "Train close range used by the scaler: "
        f"[{result['train_close_min']:.4f}, {result['train_close_max']:.4f}]"
    )
    if result.get("ridge_alpha") is not None:
        print(f"Ridge alpha selected on validation: {result['ridge_alpha']}")
    _print_block("Test metrics (price units; MAPE is percent)", result["metrics"]["model"])
    _print_block("Persistence baseline (next close = last close)", result["metrics"]["persistence"])
    _print_block("Ridge baseline on the same lags", result["metrics"]["ridge_baseline"])
    print(
        "Test RMSE minus persistence RMSE: "
        f"{result['rmse_minus_persistence']:.4f} "
        "(negative means lower error than predicting no change)"
    )
    print(DISCLAIMER)


def _metadata_from_result(result: dict, *, source: str, start: str | None, end: str | None) -> dict:
    return {
        "ticker": result["ticker"],
        "model_type": result["model_type"],
        "feature": "Close",
        "auto_adjust": True,
        "source": source,
        "start": start,
        "end": end,
        "look_back": result["look_back"],
        "train_ratio": result["train_ratio"],
        "val_ratio": result["val_ratio"],
        "seed": result["seed"],
        "epochs": result["epochs"],
        "units": result["units"],
        "batch_size": result["batch_size"],
        "n_obs": result["n_obs"],
        "train_end": result["train_end"],
        "val_end": result["val_end"],
        "n_train": result["n_train"],
        "n_val": result["n_val"],
        "n_test": result["n_test"],
        "train_close_min": result["train_close_min"],
        "train_close_max": result["train_close_max"],
        "first_date": result.get("first_date"),
        "last_date": result.get("last_date"),
        "ridge_alpha": result["ridge_alpha"],
        "rmse_minus_persistence": result["rmse_minus_persistence"],
        "metrics": result["metrics"],
        "disclaimer": result["disclaimer"],
    }


def _endpoints(series) -> tuple[str, str]:
    return date_label(series.index[0]), date_label(series.index[-1])


def _require_same_series(series, metadata: dict) -> None:
    expected = int(metadata["n_obs"])
    if len(series) != expected:
        raise ValueError(
            f"Series has {len(series)} closes; the artifact was trained on {expected}. "
            "Pass the same CSV or the same start and end dates."
        )
    first, last = _endpoints(series)
    if metadata.get("first_date") and first != metadata["first_date"]:
        raise ValueError(
            f"Series starts on {first}; the artifact was trained from {metadata['first_date']}."
        )
    if metadata.get("last_date") and last != metadata["last_date"]:
        raise ValueError(
            f"Series ends on {last}; the artifact was trained through {metadata['last_date']}."
        )


def _artifact_dir(artifacts: str, ticker: str) -> Path:
    return Path(artifacts) / ticker.upper()


def command_train(args) -> int:
    if args.csv and len(args.tickers) != 1:
        raise ValueError("Training from one CSV supports exactly one --tickers value.")
    if args.model == "lstm":
        from stock_prediction.models import require_tensorflow

        require_tensorflow()
    for ticker in args.tickers:
        ticker = ticker.upper()
        if args.csv:
            series = load_close_csv(args.csv)
            source, start, end = "csv", None, None
        else:
            series = fetch_close(ticker, args.start, args.end)
            source, start, end = "yfinance", args.start, args.end
        first_date, last_date = _endpoints(series)
        print(f"Training {args.model} for {ticker} on {len(series)} closes.")
        result = run_experiment(
            series,
            look_back=args.look_back,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            model=args.model,
            seed=args.seed,
            epochs=args.epochs,
            units=args.units,
            ticker=ticker,
        )
        result["first_date"] = first_date
        result["last_date"] = last_date
        metadata = _metadata_from_result(result, source=source, start=start, end=end)
        destination = save_artifact(
            _artifact_dir(args.artifacts, ticker),
            result["forecaster"],
            result["scaler"],
            metadata,
        )
        print_result(result)
        print(f"Saved artifact to {destination}")
        print()
    return 0


def _series_for_saved(args, metadata: dict):
    if args.csv:
        return load_close_csv(args.csv)
    start = args.start or metadata.get("start")
    end = args.end or metadata.get("end")
    if args.command == "predict" and not args.start and not args.end and not args.csv:
        return fetch_recent_close(args.ticker)
    if not start or not end:
        raise ValueError("This artifact has no stored date range. Pass --csv or --start and --end.")
    return fetch_close(args.ticker, start, end)


def command_evaluate(args) -> int:
    loaded = load_artifact(_artifact_dir(args.artifacts, args.ticker))
    metadata = loaded["metadata"]
    series = _series_for_saved(args, metadata)
    _require_same_series(series, metadata)
    values = series.to_numpy(dtype=float)
    scored = score_holdout(
        values,
        loaded["scaler"],
        int(metadata["look_back"]),
        int(metadata["train_end"]),
        int(metadata["val_end"]),
        loaded["forecaster"],
        fit_ridge_baseline=metadata["model_type"] != "ridge",
    )
    result = {
        "ticker": args.ticker.upper(),
        "model_type": metadata["model_type"],
        "n_obs": int(len(values)),
        "train_end": int(metadata["train_end"]),
        "val_end": int(metadata["val_end"]),
        "train_close_min": float(metadata["train_close_min"]),
        "train_close_max": float(metadata["train_close_max"]),
        "ridge_alpha": scored["ridge_alpha"],
        **scored,
    }
    print("Recomputed on the saved model. These numbers are from this run, not a stored table.")
    print_result(result)
    return 0


def command_predict(args) -> int:
    loaded = load_artifact(_artifact_dir(args.artifacts, args.ticker))
    metadata = loaded["metadata"]
    series = _series_for_saved(args, metadata)
    forecast = predict_next_close(
        loaded["forecaster"],
        loaded["scaler"],
        series,
        int(metadata["look_back"]),
    )
    print(f"Ticker: {args.ticker.upper()}")
    print(f"Model: {metadata['model_type']}")
    print(f"Training range end stored with the artifact: {metadata.get('end')}")
    print(f"Last close date in the window: {forecast['last_date']}")
    print(f"Last close: {forecast['last_close']:.4f}")
    print(f"Predicted next close: {forecast['predicted_close']:.4f}")
    print(forecast["disclaimer"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m stock_prediction.cli",
        description=(
            "Train, evaluate, or predict a next-day stock close. "
            "Metrics are printed from the run. This is not financial advice."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Fit a model and save it with its scaler.")
    train.add_argument("--tickers", nargs="+", required=True)
    train.add_argument("--csv", default=None, help="CSV with Date and Close. Skips yfinance.")
    train.add_argument("--start", default="2010-01-01")
    train.add_argument("--end", default="2023-12-31")
    train.add_argument("--model", choices=("lstm", "ridge"), default="lstm")
    train.add_argument("--look-back", type=int, default=60)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--units", type=int, default=50)
    train.add_argument("--train-ratio", type=float, default=0.70)
    train.add_argument("--val-ratio", type=float, default=0.15)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--artifacts", default="artifacts")
    train.set_defaults(func=command_train)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Score a saved model on its chronological test split.",
    )
    evaluate.add_argument("--ticker", required=True)
    evaluate.add_argument("--csv", default=None)
    evaluate.add_argument("--start", default=None)
    evaluate.add_argument("--end", default=None)
    evaluate.add_argument("--artifacts", default="artifacts")
    evaluate.set_defaults(func=command_evaluate)

    predict = subparsers.add_parser("predict", help="Forecast the next close after the window.")
    predict.add_argument("--ticker", required=True)
    predict.add_argument("--csv", default=None)
    predict.add_argument("--start", default=None)
    predict.add_argument("--end", default=None)
    predict.add_argument("--artifacts", default="artifacts")
    predict.set_defaults(func=command_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        args.ticker = getattr(args, "ticker", None)
        if args.ticker:
            args.ticker = args.ticker.upper()
        return int(args.func(args))
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
