# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A forecasting pipeline for US stock/ETF closing prices (SPY, QQQ, TSLA, NVDA, GOOG), built as a
candidate signal for real trading, not a curve-fitting demo. See [README.md](README.md) for the
full rationale; the key design choices that shape the code (and that should carry into any new
work here) are:

- **Predict next-day log return, not raw price.** Raw price is non-stationary — a model trained on
  it mostly learns "tomorrow ≈ today" and looks deceptively good while being useless.
- **Walk-forward validation only, never a random/shuffled split.** Time order must never be broken.
- **Cost-aware backtesting.** Every simulated position change pays `TRANSACTION_COST_BPS`
  (`stock_forecast/config.py`) so results reflect tradeable edge, not paper accuracy.
- **Gradient boosting baseline before deep learning.** For this amount of tabular data, XGBoost on
  engineered features is the fair baseline to beat; only reach for LSTM/Transformer/ARIMA-GARCH
  after that baseline has a documented number.
- **SPY/QQQ before TSLA/NVDA/GOOG.** Index ETFs have far less idiosyncratic noise — trust pipeline
  changes there first.
- A suspiciously high backtest Sharpe (4-5+) is a look-ahead/overfitting bug signal, not a win —
  treat it as such before reading anything into it.

## Commands

```bash
# Setup (first time)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fetch + cache OHLCV data (writes to data/raw/, gitignored)
python -m scripts.fetch_data
python -m scripts.fetch_data --refresh   # force re-download

# Train/evaluate the baseline (walk-forward, prints metrics per ticker)
python -m scripts.train_baseline
python -m scripts.train_baseline --tickers SPY QQQ --n-splits 5 --save-predictions

# Tests
pytest                       # whole suite
pytest tests/test_backtest.py::test_max_drawdown_on_known_series   # single test
```

Scripts must be run as modules (`python -m scripts.foo`) from the repo root, not as bare scripts —
`scripts/` and `stock_forecast/` are both plain packages (no install step / `pyproject.toml`), and
`-m` is what puts the repo root on `sys.path` so `from stock_forecast import ...` resolves.
`pytest.ini` (`pythonpath = .`) does the same for the test suite.

## Architecture

Data flows through four stages, each owned by one module in `stock_forecast/`:

1. **`data.py`** — `fetch_ohlcv`/`load_all` pull daily OHLCV via `yfinance` and cache to
   `data/raw/*.parquet`. Ticker list and macro context tickers (`^VIX`, `^TNX`) live in
   `config.py`, not scattered through call sites.
2. **`features.py`** — `build_features` turns raw OHLCV (+ optional macro frames) into a
   stationary feature matrix and appends `target_next_return` (next-day log return, built via
   `shift(-1)`). Any new feature must be point-in-time-safe — it can only use information known as
   of the row's date, since the walk-forward split in `backtest.py` trusts that already-built
   feature rows contain no future leakage.
3. **`backtest.py`** — the evaluation core, independent of any specific model:
   - `walk_forward_splits` yields expanding-window (train, test) index pairs — train is always a
     strict prefix of test in time.
   - `run_backtest` turns a (dates, y_true, y_pred) triple into a `BacktestResult`: directional
     accuracy, information coefficient (Spearman), cost-adjusted Sharpe, max drawdown, cumulative
     return, and the equity curve. The position is `sign(y_pred)` (long/flat/short), and a cost is
     charged on every position change.
4. **`models/baseline.py`** — `run_walk_forward` is the glue: for each fold from
   `walk_forward_splits`, fits a fresh `XGBRegressor` on the training slice, predicts the test
   slice, and concatenates all out-of-sample predictions before scoring them once via
   `run_backtest`. A new model type should follow this same shape (fit-per-fold, score
   out-of-sample predictions once) rather than scoring per-fold and averaging, so metrics like
   Sharpe are computed over one continuous equity curve.

`scripts/fetch_data.py` and `scripts/train_baseline.py` are thin CLI wrappers over the above —
business logic belongs in `stock_forecast/`, not in the scripts.

`tests/` targets the two easiest ways this kind of project silently lies to you: the target
leaking same-day information (`test_features.py`), and walk-forward splits leaking future rows
into training (`test_backtest.py`). Any change to `features.py` or `backtest.py`'s splitting logic
should keep these guarantees covered.
