from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PREDICTIONS_DIR = DATA_DIR / "predictions"

# Index ETFs first: much lower idiosyncratic noise than single names,
# a better place to validate the pipeline before trusting TSLA/NVDA/GOOG results.
TICKERS = ["SPY", "QQQ", "TSLA", "NVDA", "GOOG"]

# Cross-asset context features: VIX (implied vol) and 10y treasury yield.
MACRO_TICKERS = ["^VIX", "^TNX"]

START_DATE = "2015-01-01"

# Round-trip transaction cost assumption for the backtest, in basis points.
TRANSACTION_COST_BPS = 5
