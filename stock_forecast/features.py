import numpy as np
import pandas as pd

RETURN_WINDOWS = (5, 10, 20)


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame, macro: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Build a stationary feature matrix + next-day return target from raw OHLCV.

    The target is next-day log return, not raw price: raw price is
    non-stationary and a model trained on it mostly learns "tomorrow ~= today".
    """
    out = pd.DataFrame(index=df.index)
    out["log_return"] = np.log(df["close"]).diff()

    for w in RETURN_WINDOWS:
        out[f"return_mean_{w}d"] = out["log_return"].rolling(w).mean()
        out[f"return_vol_{w}d"] = out["log_return"].rolling(w).std()

    out["rsi_14"] = _rsi(df["close"], window=14)
    out["volume_z_20d"] = (df["volume"] - df["volume"].rolling(20).mean()) / df["volume"].rolling(20).std()
    out["price_to_sma_20d"] = df["close"] / df["close"].rolling(20).mean() - 1

    if macro:
        for name, macro_df in macro.items():
            macro_return = np.log(macro_df["close"]).diff()
            out[f"{name.lower().lstrip('^')}_return"] = macro_return.reindex(out.index)

    # Target: next-day return, only knowable in hindsight -> must be excluded
    # from any point-in-time feature to avoid look-ahead bias.
    out["target_next_return"] = out["log_return"].shift(-1)

    return out.dropna()


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "target_next_return"]
