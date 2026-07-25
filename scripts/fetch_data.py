import argparse

from stock_forecast.config import MACRO_TICKERS, TICKERS
from stock_forecast.data import load_all


def main():
    parser = argparse.ArgumentParser(description="Fetch and cache OHLCV data for configured tickers.")
    parser.add_argument("--refresh", action="store_true", help="Re-download even if a cache file exists.")
    args = parser.parse_args()

    for ticker, df in load_all(TICKERS + MACRO_TICKERS, refresh=args.refresh).items():
        print(f"{ticker}: {len(df)} rows, {df.index.min().date()} -> {df.index.max().date()}")


if __name__ == "__main__":
    main()
