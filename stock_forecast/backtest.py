from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from stock_forecast.config import TRANSACTION_COST_BPS


def walk_forward_splits(n_samples: int, n_splits: int, min_train_size: int):
    """Expanding-window walk-forward splits: train on [0, t), test on the next block.

    Never shuffles time order, so a model can't see the future during validation.
    """
    test_size = (n_samples - min_train_size) // n_splits
    if test_size <= 0:
        raise ValueError("Not enough samples for the requested number of splits")

    for i in range(n_splits):
        train_end = min_train_size + i * test_size
        test_end = train_end + test_size
        if i == n_splits - 1:
            test_end = n_samples
        yield np.arange(0, train_end), np.arange(train_end, test_end)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def information_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    corr, _ = spearmanr(y_true, y_pred)
    return float(corr)


def max_drawdown(cumulative_returns: pd.Series) -> float:
    running_max = cumulative_returns.cummax()
    drawdown = cumulative_returns / running_max - 1
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(periods_per_year))


@dataclass
class BacktestResult:
    directional_accuracy: float
    information_coefficient: float
    sharpe: float
    max_drawdown: float
    cumulative_return: float
    equity_curve: pd.Series


def run_backtest(
    dates: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_bps: float = TRANSACTION_COST_BPS,
) -> BacktestResult:
    """Simulate a long/flat/short strategy that follows the sign of the prediction.

    Applies a transaction cost whenever the position changes, so the result
    reflects tradeable edge rather than paper-only accuracy.
    """
    position = np.sign(y_pred)
    position_change = np.abs(np.diff(position, prepend=0))
    cost = position_change * (cost_bps / 1e4)

    strategy_returns = pd.Series(position * y_true - cost, index=dates)
    equity_curve = (1 + strategy_returns).cumprod()

    return BacktestResult(
        directional_accuracy=directional_accuracy(y_true, y_pred),
        information_coefficient=information_coefficient(y_true, y_pred),
        sharpe=sharpe_ratio(strategy_returns),
        max_drawdown=max_drawdown(equity_curve),
        cumulative_return=float(equity_curve.iloc[-1] - 1),
        equity_curve=equity_curve,
    )
