# stock_price_forecast

A forecasting pipeline for US stock/ETF closing prices (SPY, QQQ, TSLA, NVDA, GOOG), built as a
candidate signal for real trading — not just a curve-fitting exercise.

## Design choices

- **Predicts next-day log return, not raw price.** Raw price is non-stationary; a model trained on
  it mostly learns "tomorrow ≈ today" and looks deceptively good while being useless.
- **Walk-forward validation only.** `stock_forecast/backtest.py` uses expanding-window splits — the
  model is always trained strictly on the past and evaluated on a future block it never saw.
- **Cost-aware backtest.** The backtest applies a transaction cost (`TRANSACTION_COST_BPS` in
  `config.py`) whenever the simulated position changes, so results reflect tradeable edge rather
  than paper-only accuracy.
- **Baseline is gradient boosting on engineered features**, not a deep sequence model. For this
  amount of tabular financial data, XGBoost on lagged returns/volatility/technical + cross-asset
  features (VIX, 10y yield) is a fair, fast-to-iterate baseline. Try LSTM/Transformer or
  ARIMA/GARCH only after this baseline has a documented number to beat.
- **Start with SPY/QQQ.** Index ETFs have far less idiosyncratic noise than single names — validate
  the pipeline there before trusting TSLA/NVDA/GOOG results.

## Project structure

```
stock_forecast/
  config.py         # tickers, macro symbols, transaction cost assumption
  data.py           # yfinance fetch + parquet cache (data/raw/)
  features.py       # next-day-return target + engineered features
  backtest.py        # walk-forward splits, metrics, cost-aware backtest sim
  models/baseline.py # XGBoost trained per walk-forward fold
scripts/
  fetch_data.py      # CLI: cache OHLCV for configured tickers
  train_baseline.py  # CLI: walk-forward train/evaluate the baseline
tests/               # leakage guards (target shift, split ordering)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Download + cache OHLCV for all configured tickers
python -m scripts.fetch_data

# Train the XGBoost baseline with walk-forward evaluation
python -m scripts.train_baseline --n-splits 5

# Just one or two tickers, saving out-of-sample predictions to data/predictions/
python -m scripts.train_baseline --tickers SPY QQQ --save-predictions
```

## Tests

```bash
pytest                       # whole suite
pytest tests/test_backtest.py::test_max_drawdown_on_known_series   # single test
```

Covers the two easiest ways this kind of project silently lies to you: the target leaking
same-day information, and walk-forward splits leaking future rows into training.

## Evaluation metrics

`train_baseline.py` reports, per ticker: directional accuracy, information coefficient (rank
correlation between predicted and realized return), cost-adjusted Sharpe ratio, max drawdown, and
cumulative return of the out-of-sample simulated strategy. A suspiciously high Sharpe (4-5+) is a
bug signal (look-ahead/overfitting), not a win.

Out of the box, expect directional accuracy near 50% and flat-to-negative Sharpe across most
tickers — that's the honest baseline for this feature set, not a bug. Real edge, if any, comes from
better features (cross-sectional ranking, earnings/sentiment data, regime detection), not from
tuning the model harder on the same weak inputs.

## Non-goals

This repo is a modeling/backtesting toolkit, not a source of investment advice, and it does not
place trades. Any real-money use is the user's own decision and responsibility.
