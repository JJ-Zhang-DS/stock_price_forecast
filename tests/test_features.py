import numpy as np
import pandas as pd

from stock_forecast.features import build_features


def _fake_ohlcv(n=200):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    volume = rng.integers(1_000_000, 5_000_000, n)
    return pd.DataFrame({"close": price, "volume": volume}, index=dates)


def test_build_features_has_no_nans():
    df = build_features(_fake_ohlcv())
    assert not df.isna().any().any()


def test_target_is_next_day_return_not_current():
    df = _fake_ohlcv()
    features = build_features(df)
    log_return = np.log(df["close"]).diff()

    # The target at time t must equal the return realized at t+1, i.e. it
    # can't be reconstructed from data already known at time t.
    shifted = log_return.shift(-1).reindex(features.index)
    assert np.allclose(features["target_next_return"], shifted)
