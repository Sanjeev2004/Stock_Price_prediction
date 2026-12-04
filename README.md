# Stock close forecast

Portfolio project by Sanjeev Kumar. It estimates the **next adjusted daily close** of a single ticker from that ticker's own recent closes.

This is a research demo, **not financial advice**. A lower error than a baseline is not a trading strategy, and nothing here is a recommendation to buy or sell.

The numbers you should trust are the ones the program prints for the run you just made. This README does not quote a score. Scores move when the downloaded history, the seed, or the epoch count changes.

## Problem

Daily closes are a noisy series. The task is one-step forecasting: given closes up to day `t`, estimate the close on day `t + 1`. Each model is fit on one company (the original notebook used AAPL, MSFT, and GOOGL). The model does not see other tickers, news, volume, or order-book data.

## Data

[Yahoo Finance](https://finance.yahoo.com/) daily bars, downloaded with [`yfinance`](https://pypi.org/project/yfinance/).

- Column used: `Close`
- `auto_adjust=True`, so the close is split- and dividend-adjusted. The original notebook already hit this library default (it warned that the default had changed to `True`).
- Default training window in the CLI: `2010-01-01` through `2023-12-31` (`end` is exclusive, matching yfinance)
- No price file is committed. Tests build a synthetic series. A local CSV with `Date` and `Close` columns can stand in for the download.

yfinance is a convenience source. It can miss sessions or revise history. It is not an exchange feed.

## Approach

The model is the same univariate LSTM as the original notebook: one LSTM layer with 50 units, a linear output, Adam, and mean squared error. The look-back is 60 closes. Two comparisons are always available:

- **Persistence.** Tomorrow's close is predicted to equal today's close.
- **Ridge regression** on the same 60 scaled lags. The penalty is chosen from `{0.1, 1, 10, 100}` by validation MSE, then the chosen model is fit on the training windows only.

The LSTM is trained on the training windows with `shuffle=False`. Early stopping watches validation loss (patience 3) and restores the best weights. The default epoch cap is **10**. The original notebook used 100. Pass `--epochs 100` to match that cap. Early stopping can still end the run sooner.

The ridge model is the path that runs without TensorFlow. Use it to check the pipeline. Use the LSTM when you want the network from the notebook.

### Time split and scaling

Rows stay in time order. There is no shuffle and no random split.

| Segment | Rows | Role |
| --- | --- | --- |
| Train | `[0, 70%)` | Fit the scaler and the model |
| Validation | `[70%, 85%)` | Choose the ridge penalty; early-stop the LSTM |
| Test | `[85%, end)` | Reported error, used once |

`MinMaxScaler` is fit on training closes only, then applied to the later rows. A window that predicts day `t` contains closes `[t - 60, t)`. It does not contain the label. Test inputs may include earlier true closes. That is a one-step evaluation with realized history, not a multi-day path that feeds predictions back in.

The previous notebook scaled the full sample, scored training rows, and the evaluation loop reused the last ticker's arrays for every ticker. Those printed RMSE figures are not holdout scores, so they are not repeated here. Simple moving averages were added to the frame and never passed into the network. This version does not list them as features.

## Pipeline

```mermaid
flowchart LR
  A[yfinance adjusted daily Close] --> B[Sort by date]
  B --> C[Chronological train / val / test]
  C --> D[MinMaxScaler fit on train only]
  D --> E[Lag windows of 60 closes]
  E --> F[LSTM or ridge]
  E --> G[Persistence baseline]
  E --> H[Ridge baseline when the model is an LSTM]
  F --> I[Inverse transform to price]
  G --> I
  H --> I
  I --> J[Test RMSE, MAE, MAPE, direction]
  F --> K[Save model and scaler]
  K --> L[Next close after the latest window]
```

## Metrics the code actually computes

On the test windows, after inverse transform, in price units:

| Metric | Meaning |
| --- | --- |
| `rmse` | Root mean squared error |
| `mae` | Mean absolute error |
| `mape_percent` | Mean absolute percentage error, in percent (`10` means 10%) |
| `directional_accuracy` | Share of test days where the sign of the close-to-close move matches. Reported for the trained model and, when the model is an LSTM, for the ridge baseline. Omitted for persistence, which predicts a zero change, so a direction is not defined. |
| `rmse_minus_persistence` | Model RMSE minus persistence RMSE. Negative means a lower error than predicting no change. |

The training command prints these from that run and writes the same values into `artifacts/<TICKER>/metadata.json`. `evaluate` loads the saved model and **recomputes** them. It does not echo a checked-in table.

## Tech stack

- Python 3.12, pandas, NumPy, scikit-learn, joblib
- TensorFlow / Keras for the LSTM only (`requirements-lstm.txt`)
- yfinance for prices
- FastAPI for the forecast API
- React, Chart.js for the demo UI
- pytest and GitHub Actions

## Project layout

```
stock_prediction/     library: data, split, models, metrics, CLI
Stock_Price_Prediction.ipynb   walkthrough that calls the library
backend/main.py       FastAPI app
frontend/             React demo
tests/                synthetic series, no network, no TensorFlow required
artifacts/            created by train; not committed
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

LSTM support, only when you want to train the network:

```bash
pip install -r requirements-lstm.txt
```

CI installs `requirements.txt` only. The LSTM training test is skipped there. A smaller test still checks that a missing TensorFlow install points at `requirements-lstm.txt`. The training test runs locally once TensorFlow imports.

## Train, evaluate, predict

Ridge, from a download, no TensorFlow:

```bash
python -m stock_prediction.cli train \
  --tickers AAPL \
  --start 2018-01-01 \
  --end 2023-12-31 \
  --model ridge \
  --artifacts artifacts
```

LSTM for the original three tickers. Epochs default to 10:

```bash
python -m stock_prediction.cli train \
  --tickers AAPL MSFT GOOGL \
  --start 2010-01-01 \
  --end 2023-12-31 \
  --model lstm \
  --epochs 10 \
  --artifacts artifacts
```

Recompute test metrics with the saved model. The series must have the same length and the same first and last dates as the training run. If Yahoo revises the file, the command stops instead of scoring a different sample.

```bash
python -m stock_prediction.cli evaluate \
  --ticker AAPL \
  --start 2010-01-01 \
  --end 2023-12-31 \
  --artifacts artifacts
```

Forecast the close after the latest window. With no dates and no CSV, this downloads about two years of recent bars, which can extend past the training end. The command prints that training end.

```bash
python -m stock_prediction.cli predict --ticker AAPL --artifacts artifacts
```

Train from a file instead of the network:

```bash
python -m stock_prediction.cli train \
  --tickers DEMO \
  --csv prices.csv \
  --model ridge \
  --artifacts artifacts
```

`prices.csv` needs a `Close` column and a `Date` column. One CSV is one ticker.

The notebook `Stock_Price_Prediction.ipynb` calls this same library. Run Jupyter from the repository root. It does not store a previous run's scores in the file.

## API and demo UI

Train an artifact first. The API will not forecast a ticker that has no saved model and scaler.

```bash
uvicorn backend.main:app --reload
```

- `GET /ping`
- `GET /models` lists tickers under `artifacts/`
- `POST /predict` with `{"company": "AAPL"}` downloads recent closes and returns the next-close forecast
- `GET /sentiment/{company}` returns `available: false`. News sentiment is not implemented. It does not return a stand-in score.

`STOCK_ARTIFACTS_DIR` overrides the artifact directory. `FRONTEND_ORIGINS` overrides CORS (default `http://localhost:3000` and `http://127.0.0.1:3000`).

```bash
cd frontend
npm ci
npm start
```

The page reads `REACT_APP_API_URL` (default `http://127.0.0.1:8000`). See `frontend/.env.example`.

## Tests

```bash
pytest
```

The tests check the time split, that the scaler ignores a spike placed in the test period, that windows exclude their label, that metrics are inverse-transformed back to price, the CLI round trip on a CSV, and that the sentiment endpoint does not invent a score. They do not download prices and they do not need TensorFlow.

## Limitations

- Not financial advice, and not a backtest of a trading system. There are no costs, positions, or portfolio rules.
- Evaluation is one step ahead using the true past closes. It is not a multi-day forecast that recycles its own predictions.
- Features are lagged adjusted closes only. The old moving-average columns were not model inputs, and they are not inputs now.
- A price outside the training range is an extrapolation of the training min and max.
- Persistence is a strong baseline for daily closes. Beating it on RMSE still does not imply a profitable rule.
- The saved LSTM can move slightly across machines because TensorFlow is not fully deterministic. The ridge path is deterministic for a fixed series.
- The web sentiment panel is an explicit "not implemented" state.

## License of the price data

Yahoo Finance terms apply to any series you download. Do not commit that download.
