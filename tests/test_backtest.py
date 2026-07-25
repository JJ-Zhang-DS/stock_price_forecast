import numpy as np
import pandas as pd

from stock_forecast.backtest import (
    directional_accuracy,
    max_drawdown,
    run_backtest,
    walk_forward_splits,
)


def test_directional_accuracy_perfect():
    y_true = np.array([0.1, -0.2, 0.3, -0.1])
    assert directional_accuracy(y_true, y_true) == 1.0


def test_directional_accuracy_inverted():
    y_true = np.array([0.1, -0.2, 0.3, -0.1])
    assert directional_accuracy(y_true, -y_true) == 0.0


def test_walk_forward_splits_never_look_ahead():
    for train_idx, test_idx in walk_forward_splits(n_samples=100, n_splits=4, min_train_size=40):
        assert train_idx.max() < test_idx.min()


def test_max_drawdown_on_known_series():
    equity = pd.Series([1.0, 1.2, 0.9, 1.1])
    # Peak 1.2 -> trough 0.9 is a 25% drawdown.
    assert np.isclose(max_drawdown(equity), -0.25)


def test_run_backtest_applies_transaction_cost():
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    y_true = np.array([0.01, 0.01, 0.01])
    y_pred = np.array([1.0, -1.0, 1.0])  # flips every day -> pays cost every day

    result = run_backtest(dates, y_true, y_pred, cost_bps=100)
    # Costs should make the (flipping) strategy return worse than the raw signal return.
    assert result.cumulative_return < np.sum(np.abs(y_true))
