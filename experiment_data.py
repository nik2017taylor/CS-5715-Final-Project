"""Load historical quotes and prepare chronological modeling data."""

import os
import re

import numpy as np
import pandas as pd


def _standardise_price_frame(raw_prices: pd.DataFrame) -> pd.DataFrame:
    """Return prices and volumes indexed by normalized trading date.

    Accepts Yahoo Finance columns, local CSV columns, and the normalized
    schema written by the cache. Rows without valid prices or volumes are removed.
    """
    prices = raw_prices.copy()
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)

    columns = {name.lower().replace("_", " ").strip(): name for name in prices.columns}
    price_column = next(
        (columns[name] for name in ("adj close", "close", "price") if name in columns),
        None,
    )
    volume_column = columns.get("volume")
    if price_column is None or volume_column is None:
        raise ValueError(f"Expected Adj Close, Close, or price, and Volume. Found {list(prices.columns)}")

    date_column = columns.get("date")
    if date_column is not None:
        prices = prices.set_index(date_column)
    dates = pd.to_datetime(prices.index, utc=True).tz_localize(None).normalize()
    standardized = pd.DataFrame({
        "price": pd.to_numeric(prices[price_column], errors="coerce").to_numpy(),
        "volume": pd.to_numeric(prices[volume_column], errors="coerce").to_numpy(),
    }, index=dates)
    unique_prices = standardized.loc[~standardized.index.duplicated()].sort_index()
    complete_prices = unique_prices.dropna()
    return complete_prices.loc[complete_prices["price"] > 0]


def _make_synthetic(n_days=10_500, seed=0):
    """Generates synthetic prices for pipeline checks.

    Args:
        n_days: Number of synthetic trading dates.
        seed: Seed used to initialize random generators.

    Returns:
        A date-indexed price and volume frame.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1980-01-02", periods=n_days)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)) * 0.3)
    r = 0.0003 + vol * rng.standard_normal(n_days)
    price = 100 * np.exp(np.cumsum(r))
    volume = np.exp(17 + np.linspace(0, 3, n_days) + rng.normal(0, 0.3, n_days))
    return pd.DataFrame({"price": price, "volume": volume}, index=dates)


def _download_yahoo_prices(ticker: str, start_date: str, end_date: str | None) -> pd.DataFrame:
    import yfinance as yf

    quotes = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)
    if quotes is None or quotes.empty:
        raise RuntimeError("Yahoo Finance returned no rows")
    return _standardise_price_frame(quotes.reset_index())


def _download_stooq_sp500() -> pd.DataFrame:
    return _standardise_price_frame(pd.read_csv("https://stooq.com/q/d/l/?s=%5Espx&i=d"))


def _download_prices(ticker: str, start_date: str, end_date: str | None, log) -> pd.DataFrame:
    providers = [("Yahoo Finance", lambda: _download_yahoo_prices(ticker, start_date, end_date))]
    # This Stooq endpoint is specific to the S&P 500 and cannot substitute for another ticker.
    if ticker == "^GSPC":
        providers.append(("Stooq", _download_stooq_sp500))

    errors = []
    for provider, download in providers:
        try:
            prices = download()
        except Exception as error:
            errors.append(f"{provider}: {error}")
            continue
        row_count = len(prices)
        log(f"Downloaded {row_count} rows of {ticker} from {provider}")
        return prices

    details = "\n  ".join(errors)
    raise RuntimeError(
        f"Could not download price data:\n  {details}\n"
        "Install yfinance or set LOCAL_CSV to a CSV with Date, price, and Volume columns."
    )


def _load_cached_prices(directory: str, ticker: str, start_date: str,
                        end_date: str | None, log) -> pd.DataFrame:
    os.makedirs(directory, exist_ok=True)
    ticker_tag = re.sub(r"[^A-Za-z0-9]", "", ticker)
    cache_name = f"{ticker_tag}_{start_date}_{end_date or 'latest'}.csv"
    cache_path = os.path.join(directory, cache_name)
    if os.path.exists(cache_path):
        log(f"Loading cached data from {cache_path}")
        return _standardise_price_frame(pd.read_csv(cache_path))

    prices = _download_prices(ticker, start_date, end_date, log)
    prices.to_csv(cache_path, index_label="Date")
    log(f"Cached to {cache_path}")
    return prices


def load_prices(
    *, ticker: str, start_date: str, end_date: str | None, data_dir: str,
    local_csv: str | None, synthetic: bool, log,
) -> pd.DataFrame:
    """Load prices for the configured date range.

    A local CSV takes priority over the cache. A cache miss can trigger a
    download and write. Synthetic data uses its own date range.
    """
    if synthetic:
        log("!! Using SYNTHETIC random-walk data (pipeline check only) !!")
        return _make_synthetic()

    if local_csv:
        prices = _standardise_price_frame(pd.read_csv(local_csv))
    else:
        prices = _load_cached_prices(data_dir, ticker, start_date, end_date, log)

    prices = prices.loc[pd.Timestamp(start_date):]
    if not end_date:
        return prices
    return prices.loc[prices.index < pd.Timestamp(end_date)]


def build_dataset(
    prices: pd.DataFrame, *, window_weeks: list[int], days_per_week: int, horizon: int,
) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """Builds rolling features and forward-return labels.

    Args:
        prices: Historical prices and volumes indexed by date.

    Returns:
        The labeled dataset and a mapping from feature-set IDs to column names.
    """
    price = prices["price"]
    volume = prices["volume"].astype(float)
    daily_log_return = np.log(price).diff()
    rolling_features = {}

    for weeks in window_weeks:
        trading_days = weeks * days_per_week
        return_window = daily_log_return.rolling(trading_days)
        rolling_features[f"vol_{weeks}w"] = return_window.std(ddof=0) * np.sqrt(trading_days)
        rolling_features[f"ret_{weeks}w"] = return_window.sum()
        rolling_features[f"volume_{weeks}w"] = volume.rolling(trading_days).mean()

    features = pd.DataFrame(rolling_features, index=prices.index)
    forward_log_return = np.log(price.shift(-horizon) / price)
    is_up = np.where(forward_log_return > 0, 1.0, 0.0)
    labels = pd.Series(is_up, index=price.index).where(forward_log_return.notna())
    dataset = features.join(labels.rename("y")).dropna()

    columns_by_feature_set = {
        1: [column for column in features if column.startswith("vol_")],
        2: [column for column in features if column.startswith("ret_")],
        3: [column for column in features if column.startswith("volume_")],
    }
    return dataset, columns_by_feature_set


def make_splits(
    n: int, n_folds: int, *, test_fraction: float, validation_fraction: float, purge_gap: int,
) -> tuple[int, list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Builds chronological validation folds and a held-out test split.

    Args:
        n: Number of observations.
        n_folds: Number of expanding-window validation folds.
        test_fraction: Fraction reserved for final testing.
        validation_fraction: Fraction of development data in each validation block.
        purge_gap: Number of observations excluded before each evaluation block.

    Returns:
        The exclusive end of development data, training and validation indices for each fold, and test indices.
    """
    test_size = int(round(test_fraction * n))
    test_start = n - test_size
    test_indices = np.arange(test_start, n)
    # Forward-looking training labels must finish before the held-out period.
    development_end = test_start - purge_gap
    validation_size = int(round(validation_fraction * development_end))

    folds = []
    first_validation_start = development_end - n_folds * validation_size
    for fold_number in range(n_folds):
        validation_start = first_validation_start + fold_number * validation_size
        validation_end = validation_start + validation_size
        training_indices = np.arange(0, validation_start - purge_gap)
        validation_indices = np.arange(validation_start, validation_end)
        folds.append((training_indices, validation_indices))

    return development_end, folds, test_indices
