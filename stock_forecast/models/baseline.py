import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from stock_forecast.backtest import BacktestResult, run_backtest, walk_forward_splits
from stock_forecast.features import feature_columns


def make_model() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
    )


def run_walk_forward(
    feature_df: pd.DataFrame,
    n_splits: int = 5,
    min_train_size: int = 500,
) -> tuple[BacktestResult, pd.DataFrame]:
    """Train/evaluate the baseline model across expanding walk-forward folds.

    Returns aggregated backtest metrics plus a frame of out-of-sample
    predictions (useful for later inspection/plotting).
    """
    cols = feature_columns(feature_df)
    X = feature_df[cols].to_numpy()
    y = feature_df["target_next_return"].to_numpy()
    dates = feature_df.index

    oos_dates, oos_true, oos_pred = [], [], []

    for train_idx, test_idx in walk_forward_splits(len(feature_df), n_splits, min_train_size):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[test_idx])

        oos_dates.append(dates[test_idx])
        oos_true.append(y[test_idx])
        oos_pred.append(preds)

    all_dates = pd.DatetimeIndex(np.concatenate(oos_dates))
    all_true = np.concatenate(oos_true)
    all_pred = np.concatenate(oos_pred)

    result = run_backtest(all_dates, all_true, all_pred)
    predictions = pd.DataFrame({"y_true": all_true, "y_pred": all_pred}, index=all_dates)
    return result, predictions
