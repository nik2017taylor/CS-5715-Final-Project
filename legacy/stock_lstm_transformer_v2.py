# -*- coding: utf-8 -*-
"""
stock_lstm_transformer_v2.py
============================

Version 2 of the CS 5715 project: replicate Duemig, "Predicting stock prices with LSTM
Networks" (Stanford CS230), compare it with a Transformer, and test the results more
strictly. One script, run with F5 in Spyder.

What changed from version 1
---------------------------
1. A more trustworthy evaluation
   * Every neural model is trained with several random seeds (N_SEEDS). Results are
     reported per seed (mean and spread) and for the average of the seeds.
   * More walk-forward folds, and hyper-parameters are chosen by
     "mean validation AUC minus half its spread across folds", which favours settings
     that work consistently rather than once.
   * Random-signal check: each trading strategy is compared with thousands of random
     long/cash signals that are invested the same share of the time and switch as often.
   * A classic trend rule (hold the index only above its 10-month moving average) is
     added to the backtest as a second benchmark, and costs of 5 and 10 basis points
     are tested as well as 2.
2. Better inputs
   * Volume features are made comparable over time: log of average volume relative to
     its trailing one-year average (VOLUME_FEATURE = "relative"). "raw" restores the
     paper's original features.
   * The Transformer now reads raw daily channels (daily return, absolute return, and
     two volume ratios) as its tokens, plus one context token built from the 69 summary
     features, instead of 20-60 near-identical copies of the summary features.
   * The Transformer trains on every 5th day per epoch (a different offset each
     epoch), which cuts the redundancy of overlapping 21-day labels and speeds training.
3. A Transformer sized and trained for small, noisy data (mostly from Vaswani et al., 2017)
   * Label smoothing (0.1), learning-rate warmup followed by inverse-square-root decay,
     averaging the weights of the last 3 epochs, sinusoidal position encodings, and a
     smaller search space (1 layer, d_model 16-32, stronger weight decay).
   * Temperature scaling, fitted on the validation folds, calibrates the probabilities
     of both networks. Log loss, Brier score and calibration error are reported.

The LSTM stays the paper's stateful LSTM (the replication); it uses the same improved
volume features as every other model.

Outputs (in ./results_v2)
-------------------------
results_table.csv, seed_results.csv, test_predictions.csv, test_predictions_by_seed.csv,
chosen_hyperparameters.csv, calibration.csv, backtest_metrics.csv, backtest_seeds.csv,
backtest_differences.csv, random_signal_test.csv, and figures (.png).

Set ANALYSIS_ONLY = True to redo the backtest, calibration and figures from
./results_v2 without retraining.

Requirements
------------
Needed:   numpy, pandas, matplotlib, torch (without torch only the baseline runs),
          yfinance (only to download prices the first time; later runs use ./data).
Optional: scipy and scikit-learn. If they are missing, the script uses built-in NumPy
          versions of the few pieces it needs (logistic regression with the same
          elastic-net objective, scalers, ROC curve, ranks, 1-D minimiser), so it runs
          either way. With scikit-learn installed the baseline matches earlier runs exactly.
          pip install numpy pandas matplotlib yfinance torch scipy scikit-learn

Run time and efficiency
-----------------------
Every stage and every model fit is timed. The run writes computational_cost.csv
(per feature set and model: parameters, tuning time, training time per seed, seconds
per epoch, samples per second, prediction time), stage_timings.csv, run_info.txt
(hardware and library versions) and computational_cost.png.
"""

# =============================================================================
# 0. SETTINGS
# =============================================================================
import os

TICKER = "^GSPC"
START_DATE = "1980-01-01"
END_DATE = "2019-12-01"          # matches the paper's ~10,000 rows; None = up to today

DATA_DIR = "data"
OUTPUT_DIR = "results_v2"        # version 1 results in ./results are left untouched
LOCAL_CSV = None                 # optional CSV with Date, Close (or Adj Close), Volume
USE_SYNTHETIC_DATA = os.environ.get("REPLICATE_SYNTHETIC", "0") == "1"   # pipeline check only

HORIZON = 21                     # label: sign of the return over the next 21 trading days
DAYS_PER_WEEK = 5
WINDOW_WEEKS = [1, 2, 3] + [4 * k for k in range(1, 21)]   # 23 look-back windows
VOLUME_FEATURE = "relative"      # "relative" (new) or "raw" (the paper's original)

TEST_FRAC = 0.10                 # last 10% of days = test set, used once
DEV_FRAC = 0.10                  # size of each walk-forward validation block
PURGE_GAP = HORIZON              # days dropped between training and evaluation data

SELECT_METRIC = "auc"            # "auc" or "acc"
SELECT_STD_PENALTY = 0.5         # choose by mean - 0.5 x spread across folds
FEATURE_SETS_TO_RUN = [1, 2, 3, 4, 5, 6, 7]
RUN_LSTM = True
RUN_TRANSFORMER = True
SEED = 42
N_BOOTSTRAP = 1000               # bootstrap replicates for the AUC intervals

# "quick" checks that everything works; "standard" is the main run; "full" is slow.
RUN_MODE = "quick"
MODE_PRESETS = {
    "quick":    dict(n_folds=3, lstm_trials=2, lstm_epochs=8,  tf_trials=3,  tf_epochs=15, n_seeds=3,
                     n_random=500),
    "standard": dict(n_folds=4, lstm_trials=3, lstm_epochs=15, tf_trials=4,  tf_epochs=20, n_seeds=5,
                     n_random=2000),
    "full":     dict(n_folds=5, lstm_trials=8, lstm_epochs=30, tf_trials=12, tf_epochs=40, n_seeds=10,
                     n_random=5000),
}

# ---- Transformer training (recommendation 3) ------------------------------------
TF_TRAIN_STRIDE = 5              # train on every 5th day per epoch (random offset each epoch)
LABEL_SMOOTHING = 0.1            # as in Vaswani et al. (2017)
WARMUP_EPOCHS = 1                # linear warmup, then inverse-square-root decay
CKPT_AVERAGE = 3                 # average the weights of the last 3 epochs
USE_CONTEXT_TOKEN = True         # add one token built from the summary features

# ---- search spaces ---------------------------------------------------------------
LOGREG_SCALERS = ["standard", "minmax"]
LOGREG_C = [0.001, 0.01, 0.1, 1.0, 10.0]
LOGREG_L1_RATIO = [0.0, 0.5, 1.0]          # Ridge, Elastic Net, Lasso
LSTM_SPACE = dict(hidden=[8, 16, 32, 64], dropout=[0.0, 0.2, 0.4], lr=[1e-3, 3e-3], tbptt=[21])
TF_SPACE = dict(seq_len=[20, 60], d_model=[16, 32], n_heads=[2, 4], n_layers=[1],
                dropout=[0.1, 0.3], lr=[1e-3, 3e-3], weight_decay=[0.01, 0.05], batch_size=[64])

# ---- analysis ----------------------------------------------------------------------
ANALYSIS_ONLY = False            # True: skip training, re-run the analysis from OUTPUT_DIR
USE_SKLEARN = True               # False forces the built-in NumPy versions even if scikit-learn is installed
THRESHOLD_MODE = "rolling_median"   # or "fixed"
FIXED_THRESHOLD = 0.5
LOOKBACK = 252                   # days of past predictions for the rolling median
MIN_HISTORY = 21                 # before this many past predictions exist, stay invested
COST_BPS = 2.0                   # main cost per switch, basis points
COST_LEVELS = [5.0, 10.0]        # extra cost levels to test
TREND_MA_DAYS = 210              # trend rule: ~10-month moving average
BACKTEST_BOOTSTRAP = 2000
ARCH_MODEL_ID = 7                # which feature-set model's architectures to draw

PAPER_TABLE = {  # model: (LSTM dev acc, LSTM test acc, base dev acc, base test acc, LSTM AUC, base AUC)
    1: (61.02, 64.38, 54.48, 65.01, 0.52, 0.52), 2: (55.62, 65.01, 55.44, 66.07, 0.52, 0.54),
    3: (56.49, 65.12, 55.21, 63.95, 0.54, 0.48), 4: (54.42, 63.32, 52.06, 60.04, 0.52, 0.54),
    5: (59.34, 65.96, 55.52, 59.09, 0.46, 0.53), 6: (49.56, 63.85, 54.19, 65.54, 0.55, 0.55),
    7: (53.13, 65.54, 52.28, 66.17, 0.53, 0.50),
}

# =============================================================================
# 1. IMPORTS
# =============================================================================
import re
import sys
import copy
import time
import platform
import random
import warnings
from collections import deque
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from scipy.stats import rankdata
    from scipy.optimize import minimize_scalar
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

# =============================================================================
# 1b. NUMPY FALLBACKS (used when scipy / scikit-learn are not installed)
# =============================================================================
if not HAVE_SCIPY:
    def rankdata(a):
        """Ranks starting at 1, ties get their average rank (as scipy.stats.rankdata)."""
        a = np.asarray(a)
        order = np.argsort(a, kind="mergesort")
        _, inv, counts = np.unique(a[order], return_inverse=True, return_counts=True)
        avg = np.cumsum(counts) - (counts - 1) / 2.0
        ranks = np.empty(len(a))
        ranks[order] = avg[inv]
        return ranks

    class _MinResult:
        def __init__(self, x):
            self.x = x

    def minimize_scalar(f, bounds, method="bounded", tol=1e-7):
        """Golden-section search on [bounds]; enough for the 1-D temperature fit."""
        a, b = bounds
        g = (np.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = f(c), f(d)
        for _ in range(300):
            if abs(b - a) < tol:
                break
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = f(d)
        return _MinResult((a + b) / 2)


class NumpyStandardScaler:
    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_


class NumpyMinMaxScaler:
    def fit(self, X):
        X = np.asarray(X, float)
        self.min_ = X.min(axis=0)
        rng = X.max(axis=0) - self.min_
        self.range_ = np.where(rng > 0, rng, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.min_) / self.range_


class NumpyLogisticRegression:
    """
    Elastic-net logistic regression with scikit-learn's objective,
        C * sum(log loss) + (1 - l1_ratio) / 2 * ||w||^2 + l1_ratio * ||w||_1
    (intercept not penalised), solved by accelerated proximal gradient (FISTA).
    """

    def __init__(self, C=1.0, l1_ratio=0.0, max_iter=3000, tol=1e-6):
        self.C, self.l1_ratio, self.max_iter, self.tol = C, l1_ratio, max_iter, tol

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, p = X.shape
        alpha = 1.0 / (self.C * n)                       # objective divided by C * n
        lam2, lam1 = alpha * (1 - self.l1_ratio), alpha * self.l1_ratio
        Xa = np.column_stack([X, np.ones(n)])
        L = 0.25 * np.linalg.eigvalsh(Xa.T @ Xa / n).max() + lam2
        step = 1.0 / L
        ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        w, b = np.zeros(p), np.log(ybar / (1 - ybar))
        wz, bz, t = w.copy(), b, 1.0
        for it in range(self.max_iter):
            g = self._sigmoid(X @ wz + bz) - y
            gw = X.T @ g / n + lam2 * wz
            u = wz - step * gw
            w_new = np.sign(u) * np.maximum(np.abs(u) - step * lam1, 0.0)
            b_new = bz - step * g.mean()
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            wz = w_new + ((t - 1) / t_new) * (w_new - w)
            bz = b_new + ((t - 1) / t_new) * (b_new - b)
            change = max(np.max(np.abs(w_new - w)) if p else 0.0, abs(b_new - b))
            w, b, t = w_new, b_new, t_new
            if change < self.tol:
                break
        self.coef_, self.intercept_, self.n_iter_ = w[None, :], np.array([b]), it + 1
        return self

    def predict_proba(self, X):
        p = self._sigmoid(np.asarray(X, float) @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1 - p, p])


def roc_curve(y, score):
    """False and true positive rates at every distinct threshold (as sklearn.metrics.roc_curve)."""
    y = np.asarray(y, float)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    distinct = np.r_[np.where(np.diff(score))[0], len(score) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    return fpr, tpr, np.r_[np.inf, score[distinct]]


# =============================================================================
# 1c. TIMING
# =============================================================================
STAGES = []          # (stage, seconds)
COST = []            # one row per feature set and model
LAST_FIT = {}        # filled by the training functions


class Stage:
    """with Stage("name"): ...  records the wall-clock time of a block."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        STAGES.append(dict(stage=self.name, seconds=round(time.perf_counter() - self.t0, 3)))
        return False


def peak_memory_mb():
    try:
        import resource                                  # Linux / macOS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1024 if sys.platform != "darwin" else peak / 1024 ** 2
    except Exception:                                    # noqa: BLE001
        pass
    try:
        import psutil                                    # Windows, if psutil is installed
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1024 ** 2
    except Exception:                                    # noqa: BLE001
        return None


FEATURE_SET_NAMES = {1: "Volatility", 2: "Return", 3: "Volume"}
FEATURE_SET_SHORT = {1: "Volat.", 2: "Ret.", 3: "Volume"}
MODEL_DEFS = {1: [1], 2: [2], 3: [3], 4: [1, 2], 5: [1, 3], 6: [2, 3], 7: [1, 2, 3]}
LEARNERS = ["Baseline", "LSTM", "Transformer"]
COLORS = {"Buy & hold": "#8a8a8a", "Trend rule": "#4d4d4d", "Baseline": "#257de0",
          "LSTM": "#f47230", "Transformer": "#00b894"}
FILLS = {"LSTM": "#fde3d5", "Transformer": "#d4f3ec", "io": "#efefef"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                     "ytick.color": INK_2, "text.color": INK, "font.size": 10})


def log(msg=""):
    print(msg, flush=True)


def style(ax, grid_axis="y"):
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


# =============================================================================
# 2. DATA
# =============================================================================
def _standardise_price_frame(df):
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


def _make_synthetic(n_days=10_500, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1980-01-02", periods=n_days)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)) * 0.3)
    r = 0.0003 + vol * rng.standard_normal(n_days)
    volume = np.exp(17 + np.linspace(0, 3, n_days) + rng.normal(0, 0.3, n_days))
    return pd.DataFrame({"price": 100 * np.exp(np.cumsum(r)), "volume": volume}, index=dates)


def load_prices():
    if USE_SYNTHETIC_DATA:
        log("!! Using SYNTHETIC random-walk data (pipeline check only) !!")
        return _make_synthetic()
    if LOCAL_CSV:
        df = _standardise_price_frame(pd.read_csv(LOCAL_CSV))
    else:
        os.makedirs(DATA_DIR, exist_ok=True)
        tag = re.sub(r"[^A-Za-z0-9]", "", TICKER)
        cache = os.path.join(DATA_DIR, f"{tag}_{START_DATE}_{END_DATE or 'latest'}.csv")
        if os.path.exists(cache):
            log(f"Loading cached data from {cache}")
            df = _standardise_price_frame(pd.read_csv(cache))
        else:
            df, errors = None, []
            try:
                import yfinance as yf
                raw = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False)
                if raw is None or len(raw) == 0:
                    raise RuntimeError("yfinance returned no rows")
                df = _standardise_price_frame(raw.reset_index())
                log(f"Downloaded {len(df)} rows of {TICKER} from Yahoo Finance")
            except Exception as e:                                       # noqa: BLE001
                errors.append(f"yfinance: {e}")
            if df is None:
                try:
                    df = _standardise_price_frame(pd.read_csv("https://stooq.com/q/d/l/?s=%5Espx&i=d"))
                    log(f"Downloaded {len(df)} rows from Stooq (fallback)")
                except Exception as e:                                   # noqa: BLE001
                    errors.append(f"stooq: {e}")
            if df is None:
                raise RuntimeError("Could not download price data:\n  " + "\n  ".join(errors) +
                                   "\nInstall yfinance or set LOCAL_CSV.")
            df.to_csv(cache, index_label="Date")
            log(f"Cached to {cache}")
    df = df.loc[pd.Timestamp(START_DATE):]
    if END_DATE:
        df = df.loc[:pd.Timestamp(END_DATE) - pd.Timedelta(days=1)]
    return df


# =============================================================================
# 3. FEATURES AND LABELS
# =============================================================================
def build_dataset(prices):
    """Summary features (paper), daily channels (Transformer tokens) and labels."""
    p = prices["price"]
    v = prices["volume"].astype(float).replace(0, np.nan)
    r = np.log(p).diff()
    feats = {}
    v_year = v.rolling(252, min_periods=200).mean()
    for w in WINDOW_WEEKS:
        d = w * DAYS_PER_WEEK
        feats[f"vol_{w}w"] = r.rolling(d).std(ddof=0) * np.sqrt(d)
        feats[f"ret_{w}w"] = r.rolling(d).sum()
        if VOLUME_FEATURE == "raw":
            feats[f"volume_{w}w"] = v.rolling(d).mean()
        else:                                   # comparable across decades
            feats[f"volume_{w}w"] = np.log(v.rolling(d).mean() / v_year)
    F = pd.DataFrame(feats, index=prices.index)
    daily = pd.DataFrame({"d_ret": r,
                          "d_absret": r.abs(),
                          "d_vol21": np.log(v / v.rolling(21).mean()),
                          "d_vol252": np.log(v / v_year)}, index=prices.index)
    fwd = np.log(p.shift(-HORIZON) / p)
    y = pd.Series(np.where(fwd > 0, 1.0, 0.0), index=p.index).where(fwd.notna())
    data = F.join(daily).join(y.rename("y")).replace([np.inf, -np.inf], np.nan).dropna()
    fs_cols = {1: [c for c in F.columns if c.startswith("vol_")],
               2: [c for c in F.columns if c.startswith("ret_")],
               3: [c for c in F.columns if c.startswith("volume_")]}
    daily_cols = {1: ["d_absret"], 2: ["d_ret"], 3: ["d_vol21", "d_vol252"]}
    return data, fs_cols, daily_cols


def make_splits(n, n_folds):
    n_test = int(round(TEST_FRAC * n))
    test_idx = np.arange(n - n_test, n)
    n_dev = n - n_test - PURGE_GAP
    v = int(round(DEV_FRAC * n_dev))
    folds = []
    for k in range(n_folds):
        vs = n_dev - (n_folds - k) * v
        folds.append((np.arange(0, vs - PURGE_GAP), np.arange(vs, vs + v)))
    return n_dev, folds, test_idx


# =============================================================================
# 4. METRICS
# =============================================================================
def auc_score(y, p):
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(p)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def acc_score(y, p):
    return float(np.mean((np.asarray(p) >= 0.5) == (np.asarray(y) == 1)))


def log_loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_error(y, p, bins=10):
    """Expected calibration error: average gap between predicted and observed Up share."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def fit_temperature(logits, y):
    """Temperature T that minimises log loss of sigmoid(logits / T)."""
    logits, y = np.asarray(logits, float), np.asarray(y, float)

    def nll(log_t):
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def block_bootstrap_indices(n, block, n_boot, rng):
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


# =============================================================================
# 5. BASELINE: LOGISTIC REGRESSION
# =============================================================================
_SK = HAVE_SKLEARN and USE_SKLEARN
_SK_VER = tuple(int(x) for x in re.findall(r"\d+", sklearn.__version__)[:2]) if _SK else (0, 0)


def make_logreg(C, l1_ratio):
    if not _SK:
        return NumpyLogisticRegression(C=C, l1_ratio=l1_ratio)
    kw = dict(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=2000, tol=1e-3)
    if _SK_VER < (1, 8):
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def make_scaler(name):
    if not _SK:
        return NumpyStandardScaler() if name == "standard" else NumpyMinMaxScaler()
    return StandardScaler() if name == "standard" else MinMaxScaler()


def selection_score(per_fold):
    """per_fold: array (..., n_folds). Mean minus SELECT_STD_PENALTY x spread."""
    return np.nanmean(per_fold, axis=-1) - SELECT_STD_PENALTY * np.nanstd(per_fold, axis=-1)


def run_baseline(X, y, folds, n_dev, test_idx):
    rows = []
    mcol = 1 if SELECT_METRIC == "auc" else 0
    t_tune = time.perf_counter()
    n_fits = 0
    for scaler, C, l1 in product(LOGREG_SCALERS, LOGREG_C, LOGREG_L1_RATIO):
        res = np.full((len(folds), 2), np.nan)
        for f, (tr, va) in enumerate(folds):
            sc = make_scaler(scaler).fit(X[tr])
            m = make_logreg(C, l1).fit(sc.transform(X[tr]), y[tr])
            n_fits += 1
            pv = m.predict_proba(sc.transform(X[va]))[:, 1]
            res[f] = acc_score(y[va], pv), auc_score(y[va], pv)
        rows.append(dict(scaler=scaler, C=C, l1_ratio=l1, dev_acc=np.nanmean(res[:, 0]),
                         dev_auc=np.nanmean(res[:, 1]), dev_auc_sd=np.nanstd(res[:, 1]),
                         score=selection_score(res[:, mcol])))
    best = pd.DataFrame(rows).sort_values(["score", "dev_acc"], ascending=False).iloc[0]
    tune_s = time.perf_counter() - t_tune
    dev = np.arange(n_dev)
    t0 = time.perf_counter()
    sc = make_scaler(best["scaler"]).fit(X[dev])
    m = make_logreg(best["C"], best["l1_ratio"]).fit(sc.transform(X[dev]), y[dev])
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_test = m.predict_proba(sc.transform(X[test_idx]))[:, 1]
    pred_s = time.perf_counter() - t0
    cost = dict(parameters=X.shape[1] + 1, tuning_seconds=tune_s, tuning_fits=n_fits, tuning_epochs=np.nan,
                final_seeds=1, final_epochs=np.nan, final_train_seconds_per_seed=train_s, seconds_per_epoch=np.nan,
                train_samples_per_second=n_dev / train_s if train_s > 0 else np.nan,
                inference_seconds=pred_s, total_seconds=tune_s + train_s + pred_s)
    return dict(dev_acc=best["dev_acc"], dev_auc=best["dev_auc"], dev_auc_sd=best["dev_auc_sd"],
                p_test=p_test, p_test_seeds=p_test[None, :], cost=cost,
                params=dict(scaler=best["scaler"], C=float(best["C"]), l1_ratio=float(best["l1_ratio"])))


# =============================================================================
# 6. NEURAL NETWORKS (PyTorch)
# =============================================================================
if HAVE_TORCH:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _sync():
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

    def n_params(model):
        return int(sum(p.numel() for p in model.parameters()))

    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ---- 6a. Stateful LSTM: the paper's model (replication) -------------------
    class StatefulLSTM(nn.Module):
        def __init__(self, n_features, hidden, dropout):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x, state=None):
            out, state = self.lstm(x, state)
            return self.head(self.drop(out)).squeeze(-1), state

    def train_lstm(data, y, train_idx, eval_sets, cfg, epochs, seed, record_every_epoch=True):
        """
        One sequence, one time step per trading day, hidden state carried across the
        whole training period (gradients truncated every cfg['tbptt'] days). For
        prediction a fresh state runs from the first day forward. Returns logits.
        """
        Xs = data["X"]
        assert train_idx[0] == 0 and np.all(np.diff(train_idx) == 1)
        set_seed(seed)
        train_end = int(train_idx[-1]) + 1
        eval_end = int(max(e.max() for e in eval_sets)) + 1
        X_t = torch.tensor(Xs[:eval_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        y_t = torch.tensor(y[:train_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        model = StatefulLSTM(Xs.shape[1], int(cfg["hidden"]), float(cfg["dropout"])).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
        loss_fn = nn.BCEWithLogitsLoss()
        T = int(cfg["tbptt"])
        history = []
        train_s = eval_s = 0.0
        steps = 0
        for ep in range(epochs):
            _sync()
            t0 = time.perf_counter()
            model.train()
            state = None
            for s in range(0, train_end, T):
                e = min(s + T, train_end)
                logits, state = model(X_t[:, s:e], state)
                loss = loss_fn(logits, y_t[:, s:e])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                steps += 1
                state = tuple(h.detach() for h in state)
            _sync()
            train_s += time.perf_counter() - t0
            if record_every_epoch or ep == epochs - 1:
                t0 = time.perf_counter()
                model.eval()
                with torch.no_grad():
                    logits, _ = model(X_t)
                    z = logits[0].cpu().numpy()
                history.append([z[idx] for idx in eval_sets])
                eval_s += time.perf_counter() - t0
        LAST_FIT.clear()
        LAST_FIT.update(train_seconds=train_s, eval_seconds=eval_s, epochs=epochs, steps=steps,
                        samples=epochs * train_end, parameters=n_params(model))
        return history

    # ---- 6b. Transformer v2 ------------------------------------------------
    class SinusoidalPositions(nn.Module):
        """Fixed sine/cosine position encodings from Vaswani et al. (2017), section 3.5."""

        def __init__(self, d_model, max_len):
            super().__init__()
            pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, :x.size(1)]

    class TransformerV2(nn.Module):
        """
        Tokens: the last L days of raw daily channels, each projected to d_model and
        given a sinusoidal position. One extra context token, projected from today's
        summary features, is appended; after a pre-norm encoder, the context token's
        output gives the prediction.
        """

        def __init__(self, n_daily, n_ctx, d_model, n_heads, n_layers, dropout, seq_len):
            super().__init__()
            self.tok = nn.Linear(n_daily, d_model)
            self.pos = SinusoidalPositions(d_model, seq_len)
            if n_ctx > 0:
                self.ctx = nn.Linear(n_ctx, d_model)
                self.cls = None
            else:
                self.ctx = None
                self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            self.drop = nn.Dropout(dropout)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                               batch_first=True, norm_first=True)
            try:
                self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            except TypeError:
                self.encoder = nn.TransformerEncoder(layer, n_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

        def forward(self, x_daily, x_ctx=None):
            z = self.pos(self.tok(x_daily))
            if self.ctx is not None:
                c = self.ctx(x_ctx).unsqueeze(1)
            else:
                c = self.cls.expand(z.size(0), -1, -1)
            z = self.drop(torch.cat([z, c], dim=1))
            z = self.norm(self.encoder(z))
            return self.head(z[:, -1]).squeeze(-1)

    def _average_state(states):
        return {k: torch.stack([s[k].float() for s in states]).mean(0).to(states[-1][k].dtype)
                for k in states[-1]}

    def train_transformer(data, y, train_idx, eval_sets, cfg, epochs, seed, record_every_epoch=True):
        set_seed(seed)
        rng = np.random.default_rng(seed)
        Xd, Xc = data["Xd"], data["X"]
        L = int(cfg["seq_len"])
        n_ctx = Xc.shape[1] if USE_CONTEXT_TOKEN else 0
        Xpad = torch.tensor(np.vstack([np.zeros((L - 1, Xd.shape[1]), dtype=np.float32),
                                       Xd.astype(np.float32)]), device=DEVICE)
        Xc_t = torch.tensor(Xc.astype(np.float32), device=DEVICE)
        offsets = torch.arange(L, device=DEVICE)
        y_smooth = torch.tensor(np.nan_to_num(y) * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING,
                                dtype=torch.float32, device=DEVICE)

        def batch(idx_t):
            return Xpad[idx_t[:, None] + offsets], (Xc_t[idx_t] if n_ctx else None)

        model = TransformerV2(Xd.shape[1], n_ctx, int(cfg["d_model"]), int(cfg["n_heads"]),
                              int(cfg["n_layers"]), float(cfg["dropout"]), L).to(DEVICE)
        eval_model = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
        bs = int(cfg["batch_size"])
        steps_per_epoch = int(np.ceil(len(train_idx) / TF_TRAIN_STRIDE / bs))
        warmup = max(1, WARMUP_EPOCHS * steps_per_epoch)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: min((step + 1) / warmup, (warmup / (step + 1)) ** 0.5))
        loss_fn = nn.BCEWithLogitsLoss()
        eval_t = [torch.tensor(e, dtype=torch.long, device=DEVICE) for e in eval_sets]
        recent = deque(maxlen=CKPT_AVERAGE)
        history = []
        train_s = eval_s = 0.0
        steps = samples = 0
        for ep in range(epochs):
            _sync()
            t0 = time.perf_counter()
            model.train()
            sub = train_idx[rng.integers(TF_TRAIN_STRIDE)::TF_TRAIN_STRIDE]
            samples += len(sub)
            perm = torch.tensor(rng.permutation(sub), dtype=torch.long, device=DEVICE)
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                xd, xc = batch(b)
                loss = loss_fn(model(xd, xc), y_smooth[b])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                steps += 1
            recent.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            _sync()
            train_s += time.perf_counter() - t0
            if record_every_epoch or ep == epochs - 1:
                t0 = time.perf_counter()
                eval_model.load_state_dict(_average_state(list(recent)))
                eval_model.eval()
                out = []
                with torch.no_grad():
                    for e in eval_t:
                        z = [eval_model(*batch(e[s:s + 1024])).cpu().numpy() for s in range(0, len(e), 1024)]
                        out.append(np.concatenate(z))
                history.append(out)
                eval_s += time.perf_counter() - t0
        LAST_FIT.clear()
        LAST_FIT.update(train_seconds=train_s, eval_seconds=eval_s, epochs=epochs, steps=steps,
                        samples=samples, parameters=n_params(model))
        return history

    # ---- 6c. Tuning, temperature scaling and multi-seed final fits -----------
    def sample_configs(space, n, rng):
        grid = [dict(zip(space, vals)) for vals in product(*space.values())]
        grid = [g for g in grid if "d_model" not in g or g["d_model"] % g["n_heads"] == 0]
        idx = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
        return [grid[i] for i in idx]

    def scale_on(arr, fit_idx):
        return make_scaler("standard").fit(arr[fit_idx]).transform(arr).astype(np.float32)

    def run_nn(kind, X, Xd, y, folds, n_dev, test_idx, preset, rng):
        train_fn = train_lstm if kind == "LSTM" else train_transformer
        space = LSTM_SPACE if kind == "LSTM" else TF_SPACE
        n_trials = preset["lstm_trials" if kind == "LSTM" else "tf_trials"]
        max_epochs = preset["lstm_epochs" if kind == "LSTM" else "tf_epochs"]
        mcol = 1 if SELECT_METRIC == "auc" else 0
        best = None
        t_tune = time.perf_counter()
        tune_fits = tune_epochs = 0
        for t, cfg in enumerate(sample_configs(space, n_trials, rng)):
            t0 = time.time()
            m = np.full((max_epochs, len(folds), 2), np.nan)
            val_logits = []
            for f, (tr, va) in enumerate(folds):
                data = dict(X=scale_on(X, tr), Xd=scale_on(Xd, tr))
                hist = train_fn(data, y, tr, [va], cfg, max_epochs, seed=SEED + 101 * f)
                tune_fits += 1
                tune_epochs += LAST_FIT["epochs"]
                val_logits.append(np.stack([h[0] for h in hist]))           # (epochs, len(va))
                for ep, (z,) in enumerate(hist):
                    pv = sigmoid(z)
                    m[ep, f] = acc_score(y[va], pv), auc_score(y[va], pv)
            score = pd.Series(selection_score(m[:, :, mcol])).rolling(3, center=True, min_periods=1).mean().values
            ep_best = int(np.nanargmax(score))
            log(f"      {kind} trial {t + 1}/{n_trials} {cfg} -> epoch {ep_best + 1}: dev AUC "
                f"{np.nanmean(m[ep_best, :, 1]):.3f} ± {np.nanstd(m[ep_best, :, 1]):.3f} "
                f"({time.time() - t0:.0f}s)")
            if best is None or score[ep_best] > best["score"]:
                best = dict(score=score[ep_best], cfg=cfg, epochs=ep_best + 1,
                            dev_acc=np.nanmean(m[ep_best, :, 0]), dev_auc=np.nanmean(m[ep_best, :, 1]),
                            dev_auc_sd=np.nanstd(m[ep_best, :, 1]),
                            val_z=np.concatenate([vl[ep_best] for vl in val_logits]),
                            val_y=np.concatenate([y[va] for _, va in folds]))
        tune_s = time.perf_counter() - t_tune
        temperature = fit_temperature(best["val_z"], best["val_y"])
        dev = np.arange(n_dev)
        data = dict(X=scale_on(X, dev), Xd=scale_on(Xd, dev))
        p_seeds, fits = [], []
        for s in range(preset["n_seeds"]):
            z = train_fn(data, y, dev, [test_idx], best["cfg"], best["epochs"], seed=SEED + 7 * s,
                         record_every_epoch=False)[-1][0]
            fits.append(dict(LAST_FIT))
            p_seeds.append(sigmoid(z / temperature))
        p_seeds = np.vstack(p_seeds)
        train_s = float(np.mean([f["train_seconds"] for f in fits]))
        eval_s = float(np.mean([f["eval_seconds"] for f in fits]))
        cost = dict(parameters=fits[0]["parameters"], tuning_seconds=tune_s, tuning_fits=tune_fits,
                    tuning_epochs=tune_epochs, final_seeds=len(fits), final_epochs=best["epochs"],
                    final_train_seconds_per_seed=train_s, seconds_per_epoch=train_s / best["epochs"],
                    train_samples_per_second=fits[0]["samples"] / train_s if train_s > 0 else np.nan,
                    inference_seconds=eval_s,
                    total_seconds=tune_s + sum(f["train_seconds"] + f["eval_seconds"] for f in fits))
        params = dict(best["cfg"], epochs=best["epochs"], temperature=round(temperature, 4))
        return dict(dev_acc=best["dev_acc"], dev_auc=best["dev_auc"], dev_auc_sd=best["dev_auc_sd"],
                    p_test=p_seeds.mean(axis=0), p_test_seeds=p_seeds, params=params, cost=cost)


# =============================================================================
# 7. REPORTING OF THE CLASSIFICATION RESULTS
# =============================================================================
def pct(x):
    return "   n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:6.2f}%"


def print_tables(res_df, ci, y_test, y_dev_majority, models):
    log("\n" + "=" * 110)
    log("RESULTS  (Dev = mean over walk-forward folds; test = average of the seeds' probabilities)")
    log("=" * 110)
    log(f"{'Model':<6}{'Description':<24}" + "".join(f"{'Dev/Test Acc ' + m:>28}" for m in models)
        + "".join(f"{'AUC ' + m:>20}" for m in models))
    for mid, r in res_df.iterrows():
        line = f"{mid:<6}{r['description']:<24}"
        for m in models:
            line += f"{pct(r[f'{m}_dev_acc']) + ' / ' + pct(r[f'{m}_test_acc']):>28}"
        for m in models:
            lo, hi = ci[(mid, m)]
            line += f"   {r[f'{m}_test_auc']:.3f} [{lo:.2f},{hi:.2f}]"
        log(line)
    log(f"\nAlways-'Up' accuracy: dev {pct(y_dev_majority)} / test {pct(float(np.mean(y_test)))}")
    log("AUC brackets: 95% moving-block bootstrap interval (21-day blocks).")
    nn_models = [m for m in models if m != "Baseline"]
    if nn_models:
        log("\nTEST AUC ACROSS SEEDS (mean ± spread; one value per seed)")
        for mid, r in res_df.iterrows():
            log(f"  Model {mid}: " + "   ".join(
                f"{m} {r[f'{m}_test_auc_seed_mean']:.3f} ± {r[f'{m}_test_auc_seed_sd']:.3f}" for m in nn_models))
    log("\nPAPER'S TABLE 1: model, LSTM dev/test acc, baseline dev/test acc, LSTM AUC, baseline AUC")
    for mid in res_df.index:
        a = PAPER_TABLE[mid]
        log(f"  {mid}   {a[0]:.2f}% / {a[1]:.2f}%   {a[2]:.2f}% / {a[3]:.2f}%   {a[4]:.2f}   {a[5]:.2f}")


def plot_classification(res_df, ci, preds, seed_auc, y_test, models):
    ids = list(res_df.index)
    x = np.arange(len(ids))
    w = 0.8 / len(models)
    labels = [f"{i}\n{res_df.loc[i, 'short']}" for i in ids]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for k, m in enumerate(models):
        xs = x + (k - (len(models) - 1) / 2) * w
        vals = res_df[f"{m}_test_auc"].values
        lo = np.array([ci[(i, m)][0] for i in ids])
        hi = np.array([ci[(i, m)][1] for i in ids])
        ax.bar(xs, vals - 0.5, w * 0.9, bottom=0.5, color=COLORS[m], label=m, edgecolor="white", linewidth=1)
        ax.errorbar(xs, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
        for j, i in enumerate(ids):
            pts = seed_auc.get((i, m), [])
            if len(pts) > 1:
                ax.scatter(np.full(len(pts), xs[j]), pts, s=9, color=INK, zorder=3, linewidths=0)
    all_lo = min(ci[(i, m)][0] for i in ids for m in models)
    all_hi = max(ci[(i, m)][1] for i in ids for m in models)
    ax.set_ylim(min(all_lo, 0.45) - 0.03, max(all_hi, 0.55) + 0.06)
    ax.axhline(0.5, color=INK_2, lw=1, ls="--")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Test AUC")
    ax.set_title("Test AUC (bars: seed average; dots: single seeds; whiskers: 95% CI)", loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=len(models), loc="lower right", bbox_to_anchor=(1, 1))
    ax = axes[1]
    for k, m in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * w, 100 * res_df[f"{m}_test_acc"].values, w * 0.9,
               color=COLORS[m], label=m, edgecolor="white", linewidth=1)
    maj = 100 * float(np.mean(y_test))
    ax.axhline(maj, color=INK_2, lw=1, ls="--", label=f"Always 'Up' ({maj:.1f}%)")
    ax.set_ylim(min(40, 100 * min(res_df[f"{m}_test_acc"].min() for m in models) - 5), max(75, maj + 8))
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy", loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=len(models) + 1, loc="lower right", bbox_to_anchor=(1, 1), fontsize=8)
    for a in axes:
        style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "test_auc_and_accuracy.png"), dpi=150)

    mid = 7 if 7 in ids else ids[-1]
    fig2, ax = plt.subplots(figsize=(5.2, 5))
    for m in models:
        fpr, tpr, _ = roc_curve(y_test, preds[(mid, m)])
        ax.plot(fpr, tpr, color=COLORS[m], lw=2, label=f"{m} (AUC {res_df.loc[mid, f'{m}_test_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Test ROC, model {mid} ({res_df.loc[mid, 'description']})", loc="left")
    ax.legend(frameon=False, loc="lower right")
    style(ax, grid_axis="both")
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, f"roc_model_{mid}.png"), dpi=150)


# =============================================================================
# 8. ANALYSIS: CALIBRATION, BACKTEST, RANDOM-SIGNAL CHECK, TREND BENCHMARK
# =============================================================================
def model_columns(pred):
    cols = [c for c in pred.columns if re.fullmatch(r"model\d+_(Baseline|LSTM|Transformer)", c)]
    ids = sorted({int(c.split("_")[0][5:]) for c in cols})
    learners = [m for m in LEARNERS if any(c.endswith("_" + m) for c in cols)]
    return ids, learners


def run_calibration(pred, model_ids, learners):
    y = pred["y"].values
    rows = []
    for mid in model_ids:
        for m in learners:
            p = pred[f"model{mid}_{m}"].values
            rows.append(dict(model=mid, learner=m, log_loss=log_loss(y, p), brier=brier(y, p),
                             calibration_error=calibration_error(y, p), mean_prob=float(p.mean()),
                             min_prob=float(p.min()), max_prob=float(p.max())))
    cal = pd.DataFrame(rows)
    cal.to_csv(os.path.join(OUTPUT_DIR, "calibration.csv"), index=False)
    base_rate = float(y.mean())
    log("\n" + "=" * 92)
    log(f"CALIBRATION ON THE TEST SET (lower is better; always predicting {base_rate:.3f}: "
        f"log loss {log_loss(y, np.full(len(y), base_rate)):.3f}, Brier {brier(y, np.full(len(y), base_rate)):.3f})")
    log("=" * 92)
    log(cal.round(3).to_string(index=False))
    mid = ARCH_MODEL_ID if ARCH_MODEL_ID in model_ids else model_ids[-1]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--", label="Perfect calibration")
    for m in [l for l in learners if l != "Baseline"]:
        p = pred[f"model{mid}_{m}"].values
        edges = np.linspace(0, 1, 11)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
            if sel.sum() >= 10:
                xs.append(p[sel].mean())
                ys.append(y[sel].mean())
        ax.plot(xs, ys, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
    ax.set_xlabel("Predicted P(Up)")
    ax.set_ylabel("Observed share of Up")
    ax.set_title(f"Calibration, model {mid} (bins with 10+ days)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    style(ax, grid_axis="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "calibration.png"), dpi=150)
    return cal


def positions_from_probs(p):
    p = pd.Series(p)
    if THRESHOLD_MODE == "fixed":
        thr = pd.Series(FIXED_THRESHOLD, index=p.index)
    else:
        thr = p.shift(1).rolling(LOOKBACK, min_periods=MIN_HISTORY).median()
    pos = (p >= thr).astype(float)          # ">=": a constant forecast stays invested
    pos[thr.isna()] = 1.0
    return pos


def strategy_returns(pos, next_ret, cost_bps):
    trades = pos.diff().abs().fillna(abs(pos.iloc[0] - 1.0))
    return pos * next_ret - trades * cost_bps / 1e4, trades


def sharpe(r):
    r = np.asarray(r, float)
    sd = r.std()
    return r.mean() / sd * np.sqrt(252) if sd > 0 else np.nan


def metrics(r, pos, trades):
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 252
    return {"Total return": eq.iloc[-1] - 1, "CAGR": eq.iloc[-1] ** (1 / years) - 1,
            "Ann. volatility": r.std() * np.sqrt(252), "Sharpe (rf=0)": sharpe(r),
            "Max drawdown": (eq / eq.cummax() - 1).min(), "Time invested": pos.mean(), "Trades": int(trades.sum())}


def random_signal_sharpes(invested, switches, next_ret, n_sims, rng):
    """Sharpe ratios of random long/cash signals with the same time invested and number of switches."""
    r = np.asarray(next_ret, float)
    n = len(r)
    if invested >= 0.999 or invested <= 0.001 or switches == 0:
        return None
    p_out = min(1.0, (switches / 2) / (invested * n))           # invested -> cash
    p_in = min(1.0, (switches / 2) / ((1 - invested) * n))      # cash -> invested
    state = rng.random(n_sims) < invested
    u = rng.random((n_sims, n))
    pos = np.empty((n_sims, n))
    for t in range(n):
        if t > 0:
            state = state ^ np.where(state, u[:, t] < p_out, u[:, t] < p_in)
        pos[:, t] = state
    trades = np.abs(np.diff(pos, axis=1, prepend=1.0))
    rets = pos * r - trades * COST_BPS / 1e4
    sd = rets.std(axis=1)
    return np.where(sd > 0, rets.mean(axis=1) / sd * np.sqrt(252), np.nan)


def run_backtest(pred, pred_seeds, price, model_ids, learners, n_random):
    price = price.astype(float)
    next_ret_all = price.pct_change().shift(-1)
    next_ret = next_ret_all.reindex(pred.index)
    keep = next_ret.notna()
    pred, next_ret = pred[keep], next_ret[keep]
    trend_pos = (price > price.rolling(TREND_MA_DAYS).mean()).astype(float).reindex(pred.index)
    strategies = {"Buy & hold": pd.Series(1.0, index=pred.index), "Trend rule": trend_pos}
    for mid in model_ids:
        for m in learners:
            strategies[(mid, m)] = positions_from_probs(pred[f"model{mid}_{m}"]).set_axis(pred.index)

    rows, rets, curves = [], {}, {}
    for key, pos in strategies.items():
        r, trades = strategy_returns(pos, next_ret, COST_BPS)
        rets[key], curves[key] = r, (1 + r).cumprod()
        mid, m = (key if isinstance(key, tuple) else ("-", key))
        row = dict(model=mid, learner=m, **metrics(r, pos, trades))
        for c in COST_LEVELS:
            row[f"Sharpe @{c:g}bp"] = sharpe(strategy_returns(pos, next_ret, c)[0])
        rows.append(row)
    table = pd.DataFrame(rows)

    # random-signal check (same time invested and number of switches)
    rng = np.random.default_rng(SEED)
    rand_rows, rand_draws = [], {}
    for key, pos in strategies.items():
        if key == "Buy & hold":
            continue
        mid, m = (key if isinstance(key, tuple) else ("-", key))
        row = table[(table.model == mid) & (table.learner == m)].iloc[0]
        sims = random_signal_sharpes(row["Time invested"], row["Trades"], next_ret.values, n_random, rng)
        if sims is None:
            continue
        sims = sims[~np.isnan(sims)]
        rand_draws[key] = sims
        rand_rows.append(dict(model=mid, learner=m, sharpe=row["Sharpe (rf=0)"],
                              random_median=float(np.median(sims)), random_95th=float(np.percentile(sims, 95)),
                              share_random_at_least_as_good=float((np.sum(sims >= row["Sharpe (rf=0)"]) + 1) /
                                                                  (len(sims) + 1))))
    rand = pd.DataFrame(rand_rows, columns=["model", "learner", "sharpe", "random_median", "random_95th",
                                            "share_random_at_least_as_good"])
    table = table.merge(rand[["model", "learner", "share_random_at_least_as_good"]], on=["model", "learner"],
                        how="left")

    # per-seed Sharpe ratios
    seed_rows = []
    if pred_seeds is not None:
        for mid in model_ids:
            for m in learners:
                cols = [c for c in pred_seeds.columns if c.startswith(f"model{mid}_{m}_seed")]
                for c in cols:
                    pos = positions_from_probs(pred_seeds.loc[pred.index, c]).set_axis(pred.index)
                    r, _ = strategy_returns(pos, next_ret, COST_BPS)
                    seed_rows.append(dict(model=mid, learner=m, seed=int(c.rsplit("seed", 1)[1]), sharpe=sharpe(r),
                                          time_invested=pos.mean()))
    seeds_bt = pd.DataFrame(seed_rows)
    if len(seeds_bt):
        agg = seeds_bt.groupby(["model", "learner"])["sharpe"].agg(seed_sharpe_mean="mean", seed_sharpe_sd="std",
                                                                   seed_sharpe_min="min", seed_sharpe_max="max")
        table = table.merge(agg.reset_index(), on=["model", "learner"], how="left")

    # bootstrap intervals for annualised return differences
    brng = np.random.default_rng(SEED)
    n = len(next_ret)
    boot = block_bootstrap_indices(n, HORIZON, BACKTEST_BOOTSTRAP, brng)
    diff_rows = []
    for mid in model_ids:
        for a, b in [("Transformer", "LSTM"), ("LSTM", "Buy & hold"), ("Transformer", "Buy & hold"),
                     ("LSTM", "Trend rule"), ("Transformer", "Trend rule")]:
            ka = (mid, a)
            kb = b if b in ("Buy & hold", "Trend rule") else (mid, b)
            if ka not in rets or kb not in rets:
                continue
            d = (rets[ka] - rets[kb]).values
            means = d[boot].mean(axis=1) * 252
            diff_rows.append(dict(model=mid, comparison=f"{a} - {b}", annual_diff=252 * d.mean(),
                                  ci_low=np.percentile(means, 2.5), ci_high=np.percentile(means, 97.5),
                                  share_positive=float(np.mean(means > 0))))
    diffs = pd.DataFrame(diff_rows)

    # ---- print
    log("\n" + "=" * 110)
    log(f"BACKTEST ON THE TEST PERIOD (long/cash S&P 500, threshold = {THRESHOLD_MODE}, cost {COST_BPS:g} bp "
        f"per switch; trend rule = {TREND_MA_DAYS}-day moving average)")
    log("=" * 110)
    fmt = table.copy()
    for c in ["Total return", "CAGR", "Ann. volatility", "Max drawdown", "Time invested"]:
        fmt[c] = fmt[c].map(lambda v: f"{100 * v:6.1f}%")
    for c in [c for c in fmt.columns if c.startswith("Sharpe") or c.startswith("seed_sharpe")]:
        fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:5.2f}")
    fmt["share_random_at_least_as_good"] = fmt["share_random_at_least_as_good"].map(
        lambda v: "" if pd.isna(v) else f"{100 * v:4.1f}%")
    log(fmt.rename(columns={"share_random_at_least_as_good": "Random >= it"}).to_string(index=False))
    log("\n'Random >= it': share of random signals (same time invested and switches) with a Sharpe at least as "
        f"high.\nBelow 5% suggests the timing is better than luck; with {len(rand)} strategies tested, expect "
        f"about {max(1, round(0.05 * len(rand)))} below 5% by chance alone.")
    if len(diffs):
        log("\nAnnualised return differences, 95% block-bootstrap intervals (an interval containing 0 = no "
            "reliable difference)")
        for _, d in diffs.iterrows():
            log(f"  Model {d['model']}  {d['comparison']:<26}: {d['annual_diff']:+6.1%}  "
                f"[{d['ci_low']:+6.1%}, {d['ci_high']:+6.1%}]  share > 0: {d['share_positive']:4.0%}")

    table.to_csv(os.path.join(OUTPUT_DIR, "backtest_metrics.csv"), index=False)
    rand.to_csv(os.path.join(OUTPUT_DIR, "random_signal_test.csv"), index=False)
    diffs.to_csv(os.path.join(OUTPUT_DIR, "backtest_differences.csv"), index=False)
    if len(seeds_bt):
        seeds_bt.to_csv(os.path.join(OUTPUT_DIR, "backtest_seeds.csv"), index=False)
    return table, curves, rand_draws


def plot_backtest(table, curves, rand_draws, model_ids, learners):
    show = [m for m in learners if m != "Baseline"] or learners
    n = len(model_ids)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.4 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, mid in zip(axes, model_ids):
        for key, ls in [("Buy & hold", "-"), ("Trend rule", "--")]:
            c = curves[key]
            ax.plot(c.index, c.values, color=COLORS[key], lw=1.3, ls=ls, label=key)
        for m in show:
            c = curves[(mid, m)]
            ax.plot(c.index, c.values, color=COLORS[m], lw=1.5, label=m)
        ax.set_title(f"Model {mid}", loc="left", fontsize=10)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        style(ax)
    for ax in axes[n:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
    fig.suptitle("Growth of $1 on the test period: long when bullish, cash otherwise", x=0.01, ha="left", fontsize=12)
    for ax in axes[::ncol]:
        ax.set_ylabel("Value of $1")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUTPUT_DIR, "backtest_equity_curves.png"), dpi=150)

    fig2, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(model_ids))
    w = 0.8 / len(show)
    has_seed = "seed_sharpe_sd" in table.columns
    for k, m in enumerate(show):
        sub = table[table.learner == m].set_index("model")
        vals = np.array([sub.loc[mid, "Sharpe (rf=0)"] for mid in model_ids])
        err = np.array([sub.loc[mid, "seed_sharpe_sd"] for mid in model_ids]) if has_seed else None
        ax.bar(x + (k - (len(show) - 1) / 2) * w, vals, w * 0.9, color=COLORS[m], label=m, edgecolor="white",
               linewidth=1, yerr=err, error_kw=dict(ecolor=INK_2, elinewidth=1, capsize=2))
    for key, ls in [("Buy & hold", "--"), ("Trend rule", ":")]:
        v = table[table.learner == key]["Sharpe (rf=0)"].iloc[0]
        ax.axhline(v, color=COLORS[key], ls=ls, lw=1.2, label=f"{key} ({v:.2f})")
    ax.set_xticks(x, [f"Model {i}" for i in model_ids])
    ax.set_ylabel("Sharpe ratio (annualised)")
    ax.set_title("Sharpe ratio of each strategy" + (" (whiskers: spread across seeds)" if has_seed else ""),
                 loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(show) + 2, fontsize=8)
    style(ax)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, "backtest_sharpe.png"), dpi=150)

    model_keys = [k for k in rand_draws if isinstance(k, tuple) and k[1] in show]
    if model_keys:
        top = max(model_keys, key=lambda k: table[(table.model == k[0]) &
                                                  (table.learner == k[1])]["Sharpe (rf=0)"].iloc[0])
        row = table[(table.model == top[0]) & (table.learner == top[1])].iloc[0]
        fig3, ax = plt.subplots(figsize=(7, 4))
        ax.hist(rand_draws[top], bins=50, color="#cfcfcf", edgecolor="white")
        ax.axvline(row["Sharpe (rf=0)"], color=COLORS[top[1]], lw=2.5,
                   label=f"{top[1]}, model {top[0]}: {row['Sharpe (rf=0)']:.2f}")
        ax.set_xlabel("Sharpe ratio of random long/cash signals (same time invested and switches)")
        ax.set_ylabel("Number of random signals")
        ax.set_title(f"Random-signal check for the best strategy: {100 * row['share_random_at_least_as_good']:.1f}% "
                     "of random signals do at least as well", loc="left", fontsize=10)
        ax.legend(frameon=False, loc="upper left")
        style(ax)
        fig3.tight_layout()
        fig3.savefig(os.path.join(OUTPUT_DIR, "random_signal_check.png"), dpi=150)


# =============================================================================
# 9. ARCHITECTURE DIAGRAMS
# =============================================================================
def lstm_params(F, h):
    return {"LSTM layer": 4 * (F * h + h * h + 2 * h), "Dense(1)": h + 1}


def transformer_params(n_daily, n_ctx, d, n_layers):
    per_layer = (3 * d * d + 3 * d) + (d * d + d) + (d * 2 * d + 2 * d) + (2 * d * d + d) + 4 * d
    return {"Daily projection": n_daily * d + d, "Context projection": (n_ctx * d + d) if n_ctx else d,
            "Encoder": n_layers * per_layer, "Final LayerNorm": 2 * d, "Dense(1)": d + 1}


def get_configs(hp, mid):
    lc = dict(hidden=32, dropout=0.2, lr=0.001, tbptt=21, epochs=5, temperature=1.0)
    tc = dict(seq_len=20, d_model=32, n_heads=4, n_layers=1, dropout=0.1, epochs=10, temperature=1.0)
    if hp is None:
        return lc, tc

    def row(name, default):
        r = hp[(hp["model"].astype(str) == str(mid)) & (hp["learner"] == name)]
        if r.empty:
            return default
        out = dict(default)
        for k, v in r.iloc[0].dropna().to_dict().items():
            out[k] = int(v) if isinstance(v, (int, float)) and float(v).is_integer() and k not in (
                "dropout", "lr", "temperature", "weight_decay") else v
        return out
    return row("LSTM", lc), row("Transformer", tc)


def box(ax, x, y, w, h, text, fill, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=INK_2, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color=INK_2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))


def plot_architectures(hp, mid, fs_cols, daily_cols):
    sets = MODEL_DEFS[mid]
    F = sum(len(fs_cols[s]) for s in sets)
    n_daily = sum(len(daily_cols[s]) for s in sets)
    n_ctx = F if USE_CONTEXT_TOKEN else 0
    lc, tc = get_configs(hp, mid)
    d, L, H, N = int(tc["d_model"]), int(tc["seq_len"]), int(tc["n_heads"]), int(tc["n_layers"])
    lp, tp = lstm_params(F, int(lc["hidden"])), transformer_params(n_daily, n_ctx, d, N)
    l_total, t_total = sum(lp.values()), sum(tp.values())
    if HAVE_TORCH:
        lm = StatefulLSTM(F, int(lc["hidden"]), float(lc["dropout"]))
        tm = TransformerV2(n_daily, n_ctx, d, H, N, float(tc["dropout"]), L)
        l_total = sum(p.numel() for p in lm.parameters())
        t_total = sum(p.numel() for p in tm.parameters())
    channels = ", ".join({"d_ret": "return", "d_absret": "|return|", "d_vol21": "vol/21-day avg",
                          "d_vol252": "vol/1-year avg"}[c] for s in sets for c in daily_cols[s])

    fig, (axl, axt) = plt.subplots(1, 2, figsize=(14, 8.8))
    for ax in (axl, axt):
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.8, 12)
        ax.axis("off")
    axl.set_title(f"LSTM (replication of the paper)  -  {l_total:,} parameters", loc="left", fontsize=12)
    ys = [1.0, 3.6, 6.6, 8.6, 10.6]
    box(axl, 4.2, ys[0], 6.4, 1.3, f"Input: today's {F} summary features\n(1 time step, standardised)", FILLS["io"])
    box(axl, 4.2, ys[1], 6.4, 2.4, f"LSTM layer, {int(lc['hidden'])} hidden units\nforget / update / output gates"
        f" + cell state\n{lp['LSTM layer']:,} parameters", FILLS["LSTM"])
    box(axl, 4.2, ys[2], 6.4, 1.0, f"Dropout  p = {float(lc['dropout']):.1f}", FILLS["LSTM"])
    box(axl, 4.2, ys[3], 6.4, 1.0, f"Dense(1), sigmoid(z / T), T = {float(lc['temperature']):.2f}", FILLS["LSTM"])
    box(axl, 4.2, ys[4], 6.4, 1.0, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for a, b, ha, hb in [(ys[0], ys[1], 0.65, 1.2), (ys[1], ys[2], 1.2, 0.5), (ys[2], ys[3], 0.5, 0.5),
                         (ys[3], ys[4], 0.5, 0.5)]:
        arrow(axl, 4.2, a + ha, 4.2, b - hb)
    axl.add_patch(FancyArrowPatch((7.4, ys[1] + 0.6), (7.4, ys[1] - 0.6), connectionstyle="arc3,rad=-1.6",
                                  arrowstyle="-|>", mutation_scale=12, color=COLORS["LSTM"], lw=1.6))
    axl.text(8.85, ys[1], "state (h, c)\ncarried to\ntomorrow", fontsize=8.5, color=INK_2, va="center")
    axl.text(0.2, -0.7, f"Stateful, as in the paper. Trained {lc.get('epochs', '?')} epoch(s); "
             "T = temperature fitted on validation folds.", fontsize=8.5, color=INK_2)

    axt.set_title(f"Transformer v2  -  {t_total:,} parameters", loc="left", fontsize=12)
    box(axt, 3.0, 0.8, 5.4, 1.2, f"Daily tokens: last {L} days\n{n_daily} channel(s): {channels}", FILLS["io"], size=8.5)
    box(axt, 8.0, 0.8, 3.6, 1.2, f"Context token:\ntoday's {F} summary\nfeatures", FILLS["io"], size=8.5)
    box(axt, 3.0, 2.4, 5.4, 1.2, f"Linear {n_daily} -> {d}  +  sinusoidal\npositions (no parameters)",
        FILLS["Transformer"], size=8.5)
    box(axt, 8.0, 2.4, 3.6, 1.2, f"Linear {F} -> {d}", FILLS["Transformer"], size=8.5)
    arrow(axt, 3.0, 1.4, 3.0, 1.8)
    arrow(axt, 8.0, 1.4, 8.0, 1.8)
    axt.add_patch(FancyBboxPatch((0.4, 3.5), 9.4, 4.2, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white",
                                 ec=COLORS["Transformer"], lw=1.6, ls="--"))
    axt.text(0.55, 7.5, f"Encoder layer x {N}  ({tp['Encoder']:,} parameters), {L} + 1 tokens", fontsize=9, va="top")
    box(axt, 5, 4.4, 7.6, 1.0, f"LayerNorm -> multi-head self-attention ({H} heads)\nthe context token attends to "
        "every day in the window", FILLS["Transformer"], size=9)
    box(axt, 5, 6.2, 7.6, 1.0, f"LayerNorm -> feed-forward {d} -> {2 * d} -> {d}   (+ residual connections)",
        FILLS["Transformer"], size=9)
    arrow(axt, 3.0, 3.0, 3.6, 3.9)
    arrow(axt, 8.0, 3.0, 7.0, 3.9)
    arrow(axt, 5, 4.9, 5, 5.7)
    box(axt, 5, 8.6, 8.6, 1.0, "LayerNorm, read the context token's output", FILLS["Transformer"])
    box(axt, 5, 9.95, 8.6, 0.9, f"Dropout {float(tc['dropout']):.1f} + Dense(1), sigmoid(z / T), "
        f"T = {float(tc['temperature']):.2f}", FILLS["Transformer"])
    box(axt, 5, 11.2, 8.6, 0.9, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for a, b in [(7.75, 8.1), (9.1, 9.5), (10.4, 10.75)]:
        arrow(axt, 5, a, 5, b)
    axt.text(0.2, -0.7, f"Trained {tc.get('epochs', '?')} epoch(s) on every {TF_TRAIN_STRIDE}th day, label "
             f"smoothing {LABEL_SMOOTHING}, warmup + inverse-sqrt learning rate,\naverage of the last "
             f"{CKPT_AVERAGE} epochs' weights.", fontsize=8.5, color=INK_2)
    fig.suptitle(f"Chosen architectures for model {mid} ({F} summary features)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(os.path.join(OUTPUT_DIR, "architecture_comparison.png"), dpi=150)

    fig2, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.4))
    n_show = min(L, 20)
    xs = np.arange(n_show)
    for ax in (a1, a2):
        ax.set_xlim(-0.8, n_show + 1.0)
        ax.axis("off")
    a1.set_ylim(-1, 1.6)
    a2.set_ylim(-1, 2.6)
    a1.set_title("LSTM: reads one day's summary features at a time; the past survives only in its memory state",
                 loc="left", fontsize=10.5)
    for i in xs:
        a1.add_patch(FancyBboxPatch((i - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02", fc=FILLS["LSTM"],
                                    ec=COLORS["LSTM"], lw=1.2))
        if i < n_show - 1:
            arrow(a1, i + 0.37, 0, i + 0.63, 0)
    a1.text(-0.75, 0.75, "... since 1980", fontsize=9, color=INK_2)
    a1.text(n_show - 1, 0.75, "today", ha="center", fontsize=9, color=INK_2)
    a2.set_title(f"Transformer v2: a context token (today's summary features) attends to the last {L} days of "
                 "raw daily data", loc="left", fontsize=10.5)
    for i in xs:
        a2.add_patch(FancyBboxPatch((i - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02", fc=FILLS["Transformer"],
                                    ec=COLORS["Transformer"], lw=1.2))
    cx = n_show + 0.3
    a2.add_patch(FancyBboxPatch((cx - 0.4, -0.4), 0.8, 0.8, boxstyle="round,pad=0.02", fc=COLORS["Transformer"],
                                ec=INK, lw=1.2))
    for i in xs:
        a2.add_patch(FancyArrowPatch((cx, 0.45), (i, 0.4), connectionstyle="arc3,rad=0.12", arrowstyle="-",
                                     color=COLORS["Transformer"], lw=0.6 + 1.4 * (i / n_show), alpha=0.8))
    a2.text(cx, -0.85, "context", ha="center", fontsize=9, color=INK_2)
    a2.text(-0.75, -0.85, f"day t-{L - 1}" if n_show == L else f"... back to day t-{L - 1}", fontsize=9, color=INK_2)
    a2.text(n_show - 1, -0.85, "today", ha="center", fontsize=9, color=INK_2)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, "how_models_read_time.png"), dpi=150)


# =============================================================================
# 10. MAIN
# =============================================================================
def run_analysis(pred, pred_seeds, price, hp, fs_cols, daily_cols, n_random):
    model_ids, learners = model_columns(pred)
    log(f"\nAnalysis: {len(pred)} test days ({pred.index[0].date()} to {pred.index[-1].date()})")
    with Stage("Calibration"):
        run_calibration(pred, model_ids, learners)
    with Stage("Backtest, bootstrap and random-signal check"):
        table, curves, rand_draws = run_backtest(pred, pred_seeds, price, model_ids, learners, n_random)
    with Stage("Backtest figures"):
        plot_backtest(table, curves, rand_draws, model_ids, learners)
    if hp is not None and {"LSTM", "Transformer"} <= set(learners):
        with Stage("Architecture figures"):
            plot_architectures(hp, ARCH_MODEL_ID if ARCH_MODEL_ID in model_ids else model_ids[-1], fs_cols,
                               daily_cols)
    else:
        log("Architecture figures skipped: they need results from both the LSTM and the Transformer.")
    return table


def write_run_info(preset):
    info = {"Python": sys.version.split()[0], "Platform": platform.platform(),
            "Processor": platform.processor() or platform.machine(), "Logical CPUs": os.cpu_count(),
            "NumPy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": (sklearn.__version__ + (" (used)" if _SK else " (not used)")) if HAVE_SKLEARN
            else "not installed (built-in NumPy versions used)",
            "SciPy": "installed" if HAVE_SCIPY else "not installed (built-in versions used)",
            "PyTorch": torch.__version__ if HAVE_TORCH else "not installed",
            "Device": (str(DEVICE) + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
            if HAVE_TORCH else "n/a",
            "PyTorch CPU threads": torch.get_num_threads() if HAVE_TORCH else "n/a",
            "Run mode": f"{RUN_MODE} {preset}", "Feature sets": FEATURE_SETS_TO_RUN}
    with open(os.path.join(OUTPUT_DIR, "run_info.txt"), "w", encoding="utf-8") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")
    return info


def report_cost(total_seconds):
    peak = peak_memory_mb()
    STAGES.append(dict(stage="Total run", seconds=round(total_seconds, 3)))
    stages = pd.DataFrame(STAGES)
    stages.to_csv(os.path.join(OUTPUT_DIR, "stage_timings.csv"), index=False)
    if not COST:
        return
    cost = pd.DataFrame(COST)
    cost["inference_ms_per_test_day"] = 1000 * cost["inference_seconds"] / cost["test_days"]
    cost.to_csv(os.path.join(OUTPUT_DIR, "computational_cost.csv"), index=False)

    log("\n" + "=" * 110)
    log("COMPUTATIONAL COST (seconds of wall-clock time on this machine)")
    log("=" * 110)
    show = cost[["model", "learner", "parameters", "tuning_fits", "tuning_seconds", "final_epochs",
                 "final_train_seconds_per_seed", "seconds_per_epoch", "train_samples_per_second",
                 "inference_seconds", "total_seconds"]].copy()
    log(show.rename(columns={"tuning_fits": "fits", "final_epochs": "epochs",
                             "final_train_seconds_per_seed": "train_s/seed", "seconds_per_epoch": "s/epoch",
                             "train_samples_per_second": "samples/s", "inference_seconds": "predict_s",
                             "tuning_seconds": "tuning_s", "total_seconds": "total_s"}).round(3).to_string(index=False))
    tot = cost.groupby("learner")[["tuning_seconds", "total_seconds"]].sum()
    log("\nTotals by model (all feature sets):")
    for learner, r in tot.iterrows():
        log(f"  {learner:<12} tuning {r.tuning_seconds:8.1f} s   total {r.total_seconds:8.1f} s "
            f"({100 * r.total_seconds / total_seconds:4.1f}% of the run)")
    log("\nStages:")
    for _, r in stages.iterrows():
        log(f"  {r.stage:<45} {r.seconds:9.1f} s")
    if peak:
        log(f"\nPeak memory of this Python process: about {peak:,.0f} MB")

    learners = [m for m in LEARNERS if m in set(cost.learner)]
    ids = sorted(cost.model.unique())
    x = np.arange(len(ids))
    w = 0.8 / len(learners)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for k, m in enumerate(learners):
        sub = cost[cost.learner == m].set_index("model")
        axes[0].bar(x + (k - (len(learners) - 1) / 2) * w, [sub.loc[i, "total_seconds"] / 60 for i in ids], w * 0.9,
                    color=COLORS[m], label=m, edgecolor="white", linewidth=1)
    axes[0].set_ylabel("Minutes (tuning + final training + prediction)")
    axes[0].set_title("Total compute time per feature set", loc="left", fontsize=10)
    nn_learners = [m for m in learners if m != "Baseline"]
    w2 = 0.8 / max(len(nn_learners), 1)
    for k, m in enumerate(nn_learners):
        sub = cost[cost.learner == m].set_index("model")
        axes[1].bar(x + (k - (len(nn_learners) - 1) / 2) * w2, [sub.loc[i, "seconds_per_epoch"] for i in ids],
                    w2 * 0.9, color=COLORS[m], label=f"{m} ({int(sub.parameters.median()):,} parameters, median)",
                    edgecolor="white", linewidth=1)
    axes[1].set_ylabel("Seconds per training epoch (final model)")
    axes[1].set_title("Training speed", loc="left", fontsize=10)
    if not nn_learners:
        axes[1].text(0.5, 0.5, "No neural networks in this run", ha="center", va="center", color=INK_2,
                     transform=axes[1].transAxes)
    for a in axes:
        a.set_xticks(x, [f"Model {i}" for i in ids], fontsize=8)
        if a.get_legend_handles_labels()[0]:
            a.legend(frameon=False, fontsize=8, loc="upper left")
        style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "computational_cost.png"), dpi=150)


def main():
    t_start = time.time()
    preset = MODE_PRESETS[RUN_MODE]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    np.random.seed(SEED)
    run_lstm = RUN_LSTM and HAVE_TORCH
    run_tf = RUN_TRANSFORMER and HAVE_TORCH
    if (RUN_LSTM or RUN_TRANSFORMER) and not HAVE_TORCH:
        log("PyTorch is not installed: running the logistic baseline only (pip install torch).")
    if HAVE_TORCH:
        log(f"PyTorch {torch.__version__} on {DEVICE}")
    log(f"Run mode: {RUN_MODE} {preset};  volume features: {VOLUME_FEATURE}")
    log("Logistic regression and scalers: " + (f"scikit-learn {sklearn.__version__}" if _SK
                                               else "built-in NumPy versions (scikit-learn not used)"))
    write_run_info(preset)

    with Stage("Load prices"):
        prices = load_prices()
    with Stage("Build features and labels"):
        data, fs_cols, daily_cols = build_dataset(prices)
    y = data["y"].values.astype(float)
    n = len(data)
    n_dev, folds, test_idx = make_splits(n, preset["n_folds"])
    dates = data.index
    log(f"\nRaw rows: {len(prices)} ({prices.index[0].date()} to {prices.index[-1].date()}); usable rows: {n}")
    log(f"Development rows: {n_dev} ({dates[0].date()} to {dates[n_dev - 1].date()}), Up share "
        f"{100 * y[:n_dev].mean():.1f}%")
    log(f"Test rows: {len(test_idx)} ({dates[test_idx[0]].date()} to {dates[test_idx[-1]].date()}), Up share "
        f"{100 * y[test_idx].mean():.1f}%")
    for k, (tr, va) in enumerate(folds):
        log(f"  Fold {k + 1}: train to {dates[tr[-1]].date()} ({len(tr)}), validate {dates[va[0]].date()} to "
            f"{dates[va[-1]].date()} ({len(va)})")
    y_dev_majority = np.mean([y[va].mean() for _, va in folds])

    records, preds, seed_preds, params = [], {}, {}, {}
    for mid in FEATURE_SETS_TO_RUN:
        sets = MODEL_DEFS[mid]
        X = data[[c for s in sets for c in fs_cols[s]]].values.astype(np.float64)
        Xd = data[[c for s in sets for c in daily_cols[s]]].values.astype(np.float64)
        desc = "Feature Set" + ("s " if len(sets) > 1 else " ") + " + ".join(map(str, sets))
        short = "+".join(FEATURE_SET_SHORT[s] for s in sets)
        log(f"\n=== Model {mid}: {desc} ({short}): {X.shape[1]} summary features, {Xd.shape[1]} daily channel(s) "
            f"[{time.time() - t_start:.0f}s elapsed] ===")
        rec = dict(model=mid, description=desc, short=short)

        def store(name, out):
            yt = y[test_idx]
            rec[f"{name}_dev_acc"], rec[f"{name}_dev_auc"] = out["dev_acc"], out["dev_auc"]
            rec[f"{name}_dev_auc_sd"] = out["dev_auc_sd"]
            rec[f"{name}_test_acc"] = acc_score(yt, out["p_test"])
            rec[f"{name}_test_auc"] = auc_score(yt, out["p_test"])
            seed_aucs = [auc_score(yt, p) for p in out["p_test_seeds"]]
            rec[f"{name}_test_auc_seed_mean"] = float(np.nanmean(seed_aucs))
            rec[f"{name}_test_auc_seed_sd"] = float(np.nanstd(seed_aucs)) if len(seed_aucs) > 1 else 0.0
            rec[f"{name}_test_log_loss"] = log_loss(yt, out["p_test"])
            preds[(mid, name)] = out["p_test"]
            seed_preds[(mid, name)] = out["p_test_seeds"]
            params[(mid, name)] = out["params"]
            COST.append(dict(model=mid, learner=name, test_days=len(test_idx), **out["cost"]))
            log(f"   {name:<12} [{out['cost']['total_seconds']:.0f}s] dev AUC {out['dev_auc']:.3f} ± {out['dev_auc_sd']:.3f} | test AUC "
                f"{rec[f'{name}_test_auc']:.3f} (seeds {rec[f'{name}_test_auc_seed_mean']:.3f} ± "
                f"{rec[f'{name}_test_auc_seed_sd']:.3f}) | test acc {pct(rec[f'{name}_test_acc'])} | {out['params']}")

        with Stage(f"Model {mid}: baseline"):
            store("Baseline", run_baseline(X, y, folds, n_dev, test_idx))
        if run_lstm:
            with Stage(f"Model {mid}: LSTM"):
                store("LSTM", run_nn("LSTM", X, Xd, y, folds, n_dev, test_idx, preset, rng))
        if run_tf:
            with Stage(f"Model {mid}: Transformer"):
                store("Transformer", run_nn("Transformer", X, Xd, y, folds, n_dev, test_idx, preset, rng))
        records.append(rec)

    res_df = pd.DataFrame(records).set_index("model")
    models = [m for m in LEARNERS if f"{m}_test_auc" in res_df]
    y_test = y[test_idx]
    stage = Stage("Bootstrap AUC intervals").__enter__()
    boot = block_bootstrap_indices(len(test_idx), HORIZON, N_BOOTSTRAP, np.random.default_rng(SEED))
    ci, boot_vals = {}, {}
    for mid in res_df.index:
        for m in models:
            b = np.array([auc_score(y_test[bi], preds[(mid, m)][bi]) for bi in boot])
            boot_vals[(mid, m)] = b
            ok = b[~np.isnan(b)]
            ci[(mid, m)] = (np.percentile(ok, 2.5), np.percentile(ok, 97.5))
            res_df.loc[mid, f"{m}_auc_ci_low"], res_df.loc[mid, f"{m}_auc_ci_high"] = ci[(mid, m)]
    stage.__exit__()
    print_tables(res_df, ci, y_test, y_dev_majority, models)

    if "Transformer" in models:
        log("\nTRANSFORMER vs OTHER MODELS: test AUC difference, paired block bootstrap")
        for other in [m for m in models if m != "Transformer"]:
            for mid in res_df.index:
                d = boot_vals[(mid, "Transformer")] - boot_vals[(mid, other)]
                d = d[~np.isnan(d)]
                diff = res_df.loc[mid, "Transformer_test_auc"] - res_df.loc[mid, f"{other}_test_auc"]
                log(f"  Model {mid} vs {other:<9}: {diff:+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, "
                    f"{np.percentile(d, 97.5):+.3f}]  share > 0: {100 * np.mean(d > 0):.0f}%")

    seed_auc = {}
    seed_rows = []
    for (mid, m), mat in seed_preds.items():
        seed_auc[(mid, m)] = [auc_score(y_test, p) for p in mat]
        for s, p in enumerate(mat):
            seed_rows.append(dict(model=mid, learner=m, seed=s, test_auc=auc_score(y_test, p),
                                  test_acc=acc_score(y_test, p)))
    res_df.to_csv(os.path.join(OUTPUT_DIR, "results_table.csv"))
    pd.DataFrame(seed_rows).to_csv(os.path.join(OUTPUT_DIR, "seed_results.csv"), index=False)
    pred_df = pd.DataFrame({"date": dates[test_idx], "y": y_test})
    seed_df = pd.DataFrame({"date": dates[test_idx]})
    for (mid, m), p in preds.items():
        pred_df[f"model{mid}_{m}"] = p
        for s, ps in enumerate(seed_preds[(mid, m)]):
            seed_df[f"model{mid}_{m}_seed{s}"] = ps
    pred_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    seed_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions_by_seed.csv"), index=False)
    hp_df = pd.DataFrame([dict(model=k[0], learner=k[1], **v) for k, v in params.items()])
    hp_df.to_csv(os.path.join(OUTPUT_DIR, "chosen_hyperparameters.csv"), index=False)
    with Stage("Classification figures"):
        plot_classification(res_df, ci, preds, seed_auc, y_test, models)

    run_analysis(pred_df.set_index("date"), seed_df.set_index("date"), prices["price"], hp_df, fs_cols, daily_cols,
                 preset["n_random"])
    report_cost(time.time() - t_start)
    log(f"\nAll results and figures are in ./{OUTPUT_DIR}  (total {time.time() - t_start:.0f}s)")
    log("For the presentation, send: all .csv files and run_info.txt from this folder, and this console output.")


def analysis_only():
    t_start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pred = pd.read_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), parse_dates=["date"]).set_index("date")
    seeds_path = os.path.join(OUTPUT_DIR, "test_predictions_by_seed.csv")
    pred_seeds = pd.read_csv(seeds_path, parse_dates=["date"]).set_index("date") if os.path.exists(seeds_path) else None
    hp_path = os.path.join(OUTPUT_DIR, "chosen_hyperparameters.csv")
    hp = pd.read_csv(hp_path) if os.path.exists(hp_path) else None
    prices = load_prices()
    _, fs_cols, daily_cols = build_dataset(prices)
    run_analysis(pred.sort_index(), pred_seeds, prices["price"], hp, fs_cols, daily_cols,
                 MODE_PRESETS[RUN_MODE]["n_random"])
    STAGES.append(dict(stage="Total (analysis only)", seconds=round(time.time() - t_start, 3)))
    pd.DataFrame(STAGES).to_csv(os.path.join(OUTPUT_DIR, "stage_timings_analysis_only.csv"), index=False)


if __name__ == "__main__":
    if ANALYSIS_ONLY:
        analysis_only()
    else:
        main()
    plt.show()
