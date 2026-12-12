"""Load historical quotes, build features and labels, and split the data chronologically."""

import os
import re

import numpy as np
import pandas as pd

from experiment_config import FEATURE_SET_SHORT, MODEL_DEFS, ExperimentSettings, log


def standardise_price_frame(raw_prices: pd.DataFrame) -> pd.DataFrame:
    """Returns prices and volumes indexed by normalised trading date.

    Accepts Yahoo Finance columns, local CSV columns and the cache's own schema.
    Rows without a valid positive price or a volume are removed.
    """
    df = raw_prices
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = {str(c).lower().replace("_", " ").strip(): c for c in df.columns}
    if "date" in cols:
        df = df.set_index(cols["date"])
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
    price_col = cols.get("price", cols.get("adj close", cols.get("close")))
    vol_col = cols.get("volume")
    if price_col is None or vol_col is None:
        raise ValueError(f"Need Close/Adj Close and Volume columns, got {list(df.columns)}")
    out = pd.DataFrame({"price": pd.to_numeric(df[price_col], errors="coerce"),
                        "volume": pd.to_numeric(df[vol_col], errors="coerce")})
    out = out[~out.index.duplicated()].sort_index().dropna()
    return out[out["price"] > 0]


def make_synthetic_prices(n_days: int = 10_500, seed: int = 0) -> pd.DataFrame:
    """Random-walk prices and volumes with changing volatility, for pipeline checks only."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1980-01-02", periods=n_days)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)) * 0.3)
    r = 0.0003 + vol * rng.standard_normal(n_days)
    volume = np.exp(17 + np.linspace(0, 3, n_days) + rng.normal(0, 0.3, n_days))
    return pd.DataFrame({"price": 100 * np.exp(np.cumsum(r)), "volume": volume}, index=dates)


def _download_prices(settings: ExperimentSettings) -> pd.DataFrame:
    """Downloads quotes from Yahoo Finance, falling back to Stooq."""
    errors = []
    try:
        import yfinance as yf
        raw = yf.download(settings.ticker, start=settings.start_date, end=settings.end_date,
                          auto_adjust=False, progress=False)
        if raw is None or len(raw) == 0:
            raise RuntimeError("yfinance returned no rows")
        df = standardise_price_frame(raw.reset_index())
        log(f"Downloaded {len(df)} rows of {settings.ticker} from Yahoo Finance")
        return df
    except Exception as e:                                       # noqa: BLE001
        errors.append(f"yfinance: {e}")
    try:
        df = standardise_price_frame(pd.read_csv("https://stooq.com/q/d/l/?s=%5Espx&i=d"))
        log(f"Downloaded {len(df)} rows from Stooq (fallback)")
        return df
    except Exception as e:                                       # noqa: BLE001
        errors.append(f"stooq: {e}")
    raise RuntimeError("Could not download price data:\n  " + "\n  ".join(errors) +
                       "\nInstall yfinance or set LOCAL_CSV.")


def price_cache_path(settings: ExperimentSettings) -> str:
    """Path of the cached price CSV, e.g. data/GSPC_1980-01-01_2019-12-01.csv."""
    tag = re.sub(r"[^A-Za-z0-9]", "", settings.ticker)
    return os.path.join(settings.data_dir, f"{tag}_{settings.start_date}_{settings.end_date or 'latest'}.csv")


def load_prices(settings: ExperimentSettings) -> pd.DataFrame:
    """Loads daily prices and volumes from a local CSV, the cache, or a download.

    Returns:
        A frame with ``price`` and ``volume`` columns, from ``start_date`` up to the day
        before ``end_date``.
    """
    if settings.use_synthetic_data:
        log("!! Using SYNTHETIC random-walk data (pipeline check only) !!")
        return make_synthetic_prices()
    if settings.local_csv:
        df = standardise_price_frame(pd.read_csv(settings.local_csv))
    else:
        os.makedirs(settings.data_dir, exist_ok=True)
        cache = price_cache_path(settings)
        if os.path.exists(cache):
            log(f"Loading cached data from {cache}")
            df = standardise_price_frame(pd.read_csv(cache))
        else:
            df = _download_prices(settings)
            df.to_csv(cache, index_label="Date")
            log(f"Cached to {cache}")
    df = df.loc[pd.Timestamp(settings.start_date):]
    if settings.end_date:
        df = df.loc[:pd.Timestamp(settings.end_date) - pd.Timedelta(days=1)]
    return df


def build_dataset(
    prices: pd.DataFrame,
    *,
    window_weeks: list[int],
    days_per_week: int,
    horizon: int,
    volume_feature: str,
) -> tuple[pd.DataFrame, dict, dict]:
    """Builds the summary features, the Transformer's daily channels and the labels.

    Every feature at date t uses prices and volumes up to and including t. The label
    at t is 1 when log(P[t + horizon] / P[t]) > 0. Rows whose features need more history
    than is available, or whose label lies beyond the data, are dropped.

    Returns:
        ``data`` (one row per usable date with every feature, channel and ``y``),
        the summary-feature columns of each family (1 volatility, 2 return, 3 volume),
        and the daily-channel columns of each family.
    """
    p = prices["price"]
    v = prices["volume"].astype(float).replace(0, np.nan)
    r = np.log(p).diff()
    feats = {}
    v_year = v.rolling(252, min_periods=200).mean()
    for w in window_weeks:
        d = w * days_per_week
        feats[f"vol_{w}w"] = r.rolling(d).std(ddof=0) * np.sqrt(d)
        feats[f"ret_{w}w"] = r.rolling(d).sum()
        if volume_feature == "raw":
            feats[f"volume_{w}w"] = v.rolling(d).mean()
        else:                                   # comparable across decades
            feats[f"volume_{w}w"] = np.log(v.rolling(d).mean() / v_year)
    F = pd.DataFrame(feats, index=prices.index)
    daily = pd.DataFrame({"d_ret": r,
                          "d_absret": r.abs(),
                          "d_vol21": np.log(v / v.rolling(21).mean()),
                          "d_vol252": np.log(v / v_year)}, index=prices.index)
    fwd = np.log(p.shift(-horizon) / p)
    y = pd.Series(np.where(fwd > 0, 1.0, 0.0), index=p.index).where(fwd.notna())
    data = F.join(daily).join(y.rename("y")).replace([np.inf, -np.inf], np.nan).dropna()
    fs_cols = {1: [c for c in F.columns if c.startswith("vol_")],
               2: [c for c in F.columns if c.startswith("ret_")],
               3: [c for c in F.columns if c.startswith("volume_")]}
    daily_cols = {1: ["d_absret"], 2: ["d_ret"], 3: ["d_vol21", "d_vol252"]}
    return data, fs_cols, daily_cols


def make_splits(
    n: int,
    n_folds: int,
    *,
    test_frac: float,
    dev_frac: float,
    purge_gap: int,
) -> tuple[int, list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Splits n chronological rows into walk-forward folds and a final test block.

    The test set is the last ``round(test_frac * n)`` rows. The development rows end
    ``purge_gap`` rows before it. Each fold validates on a block of
    ``round(dev_frac * n_dev)`` rows and trains on every row from the start up to
    ``purge_gap`` rows before that block (an expanding window).

    Returns:
        ``n_dev`` (exclusive end of the development rows), the list of
        (training rows, validation rows) per fold, and the test rows.
    """
    n_test = int(round(test_frac * n))
    test_idx = np.arange(n - n_test, n)
    n_dev = n - n_test - purge_gap
    v = int(round(dev_frac * n_dev))
    folds = []
    for k in range(n_folds):
        vs = n_dev - (n_folds - k) * v
        folds.append((np.arange(0, vs - purge_gap), np.arange(vs, vs + v)))
    return n_dev, folds, test_idx


def feature_set_inputs(data: pd.DataFrame, fs_cols: dict, daily_cols: dict, model_id: int):
    """Returns one feature-set model's inputs and labels.

    Returns:
        Summary features ``X``, daily channels ``Xd`` (both float64), the long
        description (e.g. "Feature Sets 1 + 3") and the short one ("Volat.+Volume").
    """
    sets = MODEL_DEFS[model_id]
    X = data[[c for s in sets for c in fs_cols[s]]].values.astype(np.float64)
    Xd = data[[c for s in sets for c in daily_cols[s]]].values.astype(np.float64)
    description = "Feature Set" + ("s " if len(sets) > 1 else " ") + " + ".join(map(str, sets))
    short = "+".join(FEATURE_SET_SHORT[s] for s in sets)
    return X, Xd, description, short


def pad_daily_channels(Xd: np.ndarray, seq_len: int) -> np.ndarray:
    """Prepends ``seq_len - 1`` rows of zeros so every day has a full window.

    Day t's window is rows ``t .. t + seq_len - 1`` of the padded array, which are the
    original days ``t - seq_len + 1 .. t``: it ends on the forecast date and never
    reaches past it.
    """
    return np.vstack([np.zeros((seq_len - 1, Xd.shape[1]), dtype=np.float32), Xd.astype(np.float32)])


def window_rows(idx: np.ndarray, seq_len: int) -> np.ndarray:
    """Rows of the padded array that form each day's window, shape (len(idx), seq_len)."""
    return np.asarray(idx)[:, None] + np.arange(seq_len)
