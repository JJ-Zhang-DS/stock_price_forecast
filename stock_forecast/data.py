import pandas as pd
import yfinance as yf

from stock_forecast.config import RAW_DIR, START_DATE


def fetch_ohlcv(ticker: str, start: str = START_DATE, refresh: bool = False) -> pd.DataFrame:
    """Fetch daily OHLCV for a ticker, caching to a local parquet file."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"{ticker.replace('^', '_')}.parquet"

    if cache_path.exists() and not refresh:
        return pd.read_parquet(cache_path)

    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker {ticker!r}")

    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
    df.index.name = "date"
    df.to_parquet(cache_path)
    return df


def load_all(tickers: list[str], start: str = START_DATE, refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {ticker: fetch_ohlcv(ticker, start=start, refresh=refresh) for ticker in tickers}
