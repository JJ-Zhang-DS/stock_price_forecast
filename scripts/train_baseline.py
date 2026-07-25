import argparse

from stock_forecast.config import MACRO_TICKERS, PREDICTIONS_DIR, TICKERS
from stock_forecast.data import load_all
from stock_forecast.features import build_features
from stock_forecast.models.baseline import run_walk_forward


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate the XGBoost baseline per ticker.")
    parser.add_argument("--tickers", nargs="+", default=TICKERS)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    macro = load_all(MACRO_TICKERS)
    price_data = load_all(args.tickers)

    if args.save_predictions:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    for ticker in args.tickers:
        feature_df = build_features(price_data[ticker], macro=macro)
        result, predictions = run_walk_forward(feature_df, n_splits=args.n_splits)

        print(f"\n{ticker}")
        print(f"  directional accuracy: {result.directional_accuracy:.3f}")
        print(f"  information coefficient: {result.information_coefficient:.3f}")
        print(f"  sharpe (oos, cost-adjusted): {result.sharpe:.2f}")
        print(f"  max drawdown: {result.max_drawdown:.2%}")
        print(f"  cumulative return: {result.cumulative_return:.2%}")

        if args.save_predictions:
            predictions.to_csv(PREDICTIONS_DIR / f"{ticker}.csv")


if __name__ == "__main__":
    main()
