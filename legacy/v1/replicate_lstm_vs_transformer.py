# -*- coding: utf-8 -*-
"""
replicate_lstm_vs_transformer.py
================================

End-to-end replication of

    Duemig, D. "Predicting stock prices with LSTM Networks", Stanford CS230.

and an extension that adds a Transformer encoder as a third model.

What the script does (in order)
-------------------------------
1.  Downloads daily S&P 500 (^GSPC) quotes from 1980 with yfinance (cached to ./data).
2.  Builds the paper's 69 features: rolling log-returns, volatilities and average
    volumes over i in {1, 2, 3, 4k | 1 <= k <= 20} trading weeks (23 windows x 3).
3.  Labels each day Up/Down by the sign of the log return over the next trading
    month (21 trading days).
4.  Holds out the last 10% of days as a test set; tunes on the first 90% with
    expanding-window walk-forward cross-validation (validation blocks of 10%).
5.  For each of the paper's 7 feature-set combinations, fits
      * Baseline   : logistic regression (Ridge / Lasso / Elastic Net, tuned C),
                     standardisation vs. min-max scaling tuned as well
      * LSTM       : stateful LSTM, batch size 1 (state carried across the whole
                     series, as in the paper), 1 LSTM layer + Dense(1, sigmoid)
      * Transformer: encoder over the last L days of the same 69 features
6.  Prints the results in the layout of the paper's Table 1, next to the paper's
    own numbers, with 95% block-bootstrap confidence intervals for test AUC.
7.  Saves tables, predictions and figures to ./results and shows the figures.

Requirements
------------
    pip install numpy pandas scipy scikit-learn matplotlib yfinance torch

Run it in Spyder with F5 (Run file). Start with RUN_MODE = "quick" to check that
everything works, then switch to "standard" or "full".
If PyTorch is missing, only the data pipeline and the logistic baseline run.
"""

# =============================================================================
# 0. SETTINGS - edit these
# =============================================================================
import os

TICKER = "^GSPC"
START_DATE = "1980-01-01"
# The paper does not state its end date. "Approximately 10,000 rows" since 1980
# implies late 2019 (CS230, 2019). Set to None to use all data up to today.
END_DATE = "2019-12-01"

DATA_DIR = "data"
OUTPUT_DIR = "results"
LOCAL_CSV = None            # optional path to your own CSV (Date, ..., Close/Adj Close, Volume)
# Synthetic random-walk data, only for checking that the pipeline runs end to end.
USE_SYNTHETIC_DATA = os.environ.get("REPLICATE_SYNTHETIC", "0") == "1"

HORIZON = 21                # label: sign of the return over the next 21 trading days
DAYS_PER_WEEK = 5
WINDOW_WEEKS = [1, 2, 3] + [4 * k for k in range(1, 21)]   # 23 windows

TEST_FRAC = 0.10            # last 10% of days = test set (used once)
DEV_FRAC = 0.10             # size of each walk-forward validation block
# Days dropped between training and validation/test data, so that no training
# label (which looks 21 days ahead) overlaps the evaluation period. The paper
# does not mention this; set to 0 to reproduce that setup exactly.
PURGE_GAP = HORIZON

SELECT_METRIC = "auc"       # "auc" or "acc": what hyper-parameter tuning maximises
FEATURE_SETS_TO_RUN = [1, 2, 3, 4, 5, 6, 7]
RUN_LSTM = True
RUN_TRANSFORMER = True
SEED = 42
N_BOOTSTRAP = 1000          # block-bootstrap replicates for the AUC confidence intervals

# "quick" ~ a check that everything works, "standard" ~ the main run,
# "full" ~ a wider random search and more seeds (slow on a CPU).
RUN_MODE = "quick"
MODE_PRESETS = {
    #            folds  LSTM trials/epochs   Transformer trials/epochs   seeds for final model
    "quick":    dict(n_folds=2, lstm_trials=2, lstm_epochs=8,  tf_trials=2,  tf_epochs=10, final_seeds=1),
    "standard": dict(n_folds=3, lstm_trials=4, lstm_epochs=20, tf_trials=4,  tf_epochs=25, final_seeds=3),
    "full":     dict(n_folds=3, lstm_trials=8, lstm_epochs=30, tf_trials=10, tf_epochs=40, final_seeds=5),
}

# ---- hyper-parameter search spaces --------------------------------------------
LOGREG_SCALERS = ["standard", "minmax"]
LOGREG_C = [0.001, 0.01, 0.1, 1.0, 10.0]          # inverse regularisation strength
LOGREG_L1_RATIO = [0.0, 0.5, 1.0]                  # 0 = Ridge, 0.5 = Elastic Net, 1 = Lasso

LSTM_SPACE = dict(hidden=[8, 16, 32, 64], dropout=[0.0, 0.2, 0.4], lr=[1e-3, 3e-3],
                  tbptt=[21])   # state is carried over; gradients truncated every 21 steps
TF_SPACE = dict(seq_len=[20, 60], d_model=[32, 64], n_heads=[4], n_layers=[1, 2],
                dropout=[0.1, 0.3], lr=[3e-4, 1e-3], weight_decay=[1e-2], batch_size=[128])

# The paper's Table 1, for side-by-side comparison
PAPER_TABLE = {  # model: (LSTM dev acc, LSTM test acc, base dev acc, base test acc, LSTM AUC, base AUC)
    1: (61.02, 64.38, 54.48, 65.01, 0.52, 0.52),
    2: (55.62, 65.01, 55.44, 66.07, 0.52, 0.54),
    3: (56.49, 65.12, 55.21, 63.95, 0.54, 0.48),
    4: (54.42, 63.32, 52.06, 60.04, 0.52, 0.54),
    5: (59.34, 65.96, 55.52, 59.09, 0.46, 0.53),
    6: (49.56, 63.85, 54.19, 65.54, 0.55, 0.55),
    7: (53.13, 65.54, 52.28, 66.17, 0.53, 0.50),
}

# =============================================================================
# 1. IMPORTS
# =============================================================================
import re
import sys
import time
import math
import random
import warnings
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import roc_curve
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

FEATURE_SET_NAMES = {1: "Volatility", 2: "Return", 3: "Volume"}
FEATURE_SET_SHORT = {1: "Volat.", 2: "Ret.", 3: "Volume"}
MODEL_DEFS = {  # paper's 7 models: feature-set combinations
    1: [1], 2: [2], 3: [3], 4: [1, 2], 5: [1, 3], 6: [2, 3], 7: [1, 2, 3],
}
COLORS = {"Baseline": "#257de0", "LSTM": "#f47230", "Transformer": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def log(msg=""):
    print(msg, flush=True)


# =============================================================================
# 2. DATA
# =============================================================================
def _standardise_price_frame(df):
    """Return a frame with columns price, volume and a sorted DatetimeIndex."""
    if isinstance(df.columns, pd.MultiIndex):      # newer yfinance: (Price, Ticker)
        df.columns = df.columns.get_level_values(0)
    cols = {c.lower().replace("_", " ").strip(): c for c in df.columns}
    if "date" in cols:
        df = df.set_index(cols["date"])
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
    price_col = cols.get("adj close", cols.get("close"))
    vol_col = cols.get("volume")
    if price_col is None or vol_col is None:
        raise ValueError(f"Need Close/Adj Close and Volume columns, got {list(df.columns)}")
    out = pd.DataFrame({"price": pd.to_numeric(df[price_col], errors="coerce"),
                        "volume": pd.to_numeric(df[vol_col], errors="coerce")})
    out = out[~out.index.duplicated()].sort_index()
    out = out.dropna()
    out = out[out["price"] > 0]
    return out


def _make_synthetic(n_days=10_500, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1980-01-02", periods=n_days)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)) * 0.3)
    r = 0.0003 + vol * rng.standard_normal(n_days)
    price = 100 * np.exp(np.cumsum(r))
    volume = np.exp(17 + np.linspace(0, 3, n_days) + rng.normal(0, 0.3, n_days))
    return pd.DataFrame({"price": price, "volume": volume}, index=dates)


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
                raw = yf.download(TICKER, start=START_DATE, end=END_DATE,
                                  auto_adjust=False, progress=False)
                if raw is None or len(raw) == 0:
                    raise RuntimeError("yfinance returned no rows")
                df = _standardise_price_frame(raw.reset_index())
                log(f"Downloaded {len(df)} rows of {TICKER} from Yahoo Finance")
            except Exception as e:                           # noqa: BLE001
                errors.append(f"yfinance: {e}")
            if df is None:
                try:   # fallback: Stooq daily CSV for the S&P 500 index
                    raw = pd.read_csv("https://stooq.com/q/d/l/?s=%5Espx&i=d")
                    df = _standardise_price_frame(raw)
                    log(f"Downloaded {len(df)} rows from Stooq (fallback)")
                except Exception as e:                       # noqa: BLE001
                    errors.append(f"stooq: {e}")
            if df is None:
                raise RuntimeError(
                    "Could not download price data:\n  " + "\n  ".join(errors) +
                    "\nInstall yfinance (pip install yfinance) or set LOCAL_CSV to a CSV "
                    "with Date, Close (or Adj Close) and Volume columns.")
            df.to_csv(cache, index_label="Date")
            log(f"Cached to {cache}")

    df = df.loc[pd.Timestamp(START_DATE):]
    if END_DATE:
        df = df.loc[:pd.Timestamp(END_DATE) - pd.Timedelta(days=1)]
    return df


# =============================================================================
# 3. FEATURES AND LABELS (paper section 3.2)
# =============================================================================
def build_dataset(prices):
    p, v = prices["price"], prices["volume"].astype(float)
    r = np.log(p).diff()                                     # eq. (1): daily log return
    feats = {}
    for w in WINDOW_WEEKS:
        d = w * DAYS_PER_WEEK
        feats[f"vol_{w}w"] = r.rolling(d).std(ddof=0) * np.sqrt(d)   # eq. (2)
        feats[f"ret_{w}w"] = r.rolling(d).sum()                       # summed log returns
        feats[f"volume_{w}w"] = v.rolling(d).mean()                   # average volume
    F = pd.DataFrame(feats, index=prices.index)
    fwd = np.log(p.shift(-HORIZON) / p)
    y = pd.Series(np.where(fwd > 0, 1.0, 0.0), index=p.index).where(fwd.notna())
    data = F.join(y.rename("y")).dropna()
    fs_cols = {1: [c for c in F.columns if c.startswith("vol_")],
               2: [c for c in F.columns if c.startswith("ret_")],
               3: [c for c in F.columns if c.startswith("volume_")]}
    return data, fs_cols


def make_splits(n, n_folds):
    """Chronological test hold-out + expanding-window walk-forward folds."""
    n_test = int(round(TEST_FRAC * n))
    test_idx = np.arange(n - n_test, n)
    n_dev = n - n_test - PURGE_GAP                  # rows usable for training the final model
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


def metric(y, p, name):
    return auc_score(y, p) if name == "auc" else acc_score(y, p)


def block_bootstrap_indices(n, block, n_boot, rng):
    """Moving-block bootstrap: keeps the overlap between neighbouring 21-day labels."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


# =============================================================================
# 5. BASELINE: LOGISTIC REGRESSION (paper section 4.1)
# =============================================================================
_SK_VER = tuple(int(x) for x in re.findall(r"\d+", sklearn.__version__)[:2])


def make_logreg(C, l1_ratio):
    kw = dict(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=2000, tol=1e-3)
    if _SK_VER < (1, 8):                 # older scikit-learn needs the penalty argument
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def make_scaler(name):
    return StandardScaler() if name == "standard" else MinMaxScaler()


def run_baseline(X, y, folds, n_dev, test_idx):
    rows = []
    for scaler, C, l1 in product(LOGREG_SCALERS, LOGREG_C, LOGREG_L1_RATIO):
        accs, aucs = [], []
        for tr, va in folds:
            sc = make_scaler(scaler).fit(X[tr])
            m = make_logreg(C, l1).fit(sc.transform(X[tr]), y[tr])
            pv = m.predict_proba(sc.transform(X[va]))[:, 1]
            accs.append(acc_score(y[va], pv))
            aucs.append(auc_score(y[va], pv))
        rows.append(dict(scaler=scaler, C=C, l1_ratio=l1,
                         dev_acc=np.mean(accs), dev_auc=np.nanmean(aucs)))
    res = pd.DataFrame(rows)
    key = "dev_auc" if SELECT_METRIC == "auc" else "dev_acc"
    best = res.sort_values([key, "dev_acc"], ascending=False).iloc[0]
    dev = np.arange(n_dev)
    sc = make_scaler(best["scaler"]).fit(X[dev])
    m = make_logreg(best["C"], best["l1_ratio"]).fit(sc.transform(X[dev]), y[dev])
    p_test = m.predict_proba(sc.transform(X[test_idx]))[:, 1]
    params = dict(scaler=best["scaler"], C=float(best["C"]), l1_ratio=float(best["l1_ratio"]))
    return dict(dev_acc=best["dev_acc"], dev_auc=best["dev_auc"], p_test=p_test, params=params)


# =============================================================================
# 6. NEURAL NETWORKS (PyTorch)
# =============================================================================
if HAVE_TORCH:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ---- 6a. Stateful LSTM (paper section 4.2 / 4.3) --------------------------
    class StatefulLSTM(nn.Module):
        """Input -> LSTM -> Dense(1) with sigmoid (applied in the loss)."""

        def __init__(self, n_features, hidden, dropout):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x, state=None):
            out, state = self.lstm(x, state)
            return self.head(self.drop(out)).squeeze(-1), state

    def train_lstm(Xs, y, train_idx, eval_sets, cfg, epochs, seed, record_every_epoch=True):
        """
        Stateful training as in the paper: one sequence (batch size 1), one time
        step per trading day, hidden state carried from day to day across the whole
        training period. Gradients are truncated every cfg['tbptt'] days (the
        paper's Keras setup truncates after every step) to keep training fast.
        Prediction: a fresh state runs from the first day forward, so the state at
        each evaluation day has seen all prior days, as the paper's footnote 2 describes.
        """
        assert train_idx[0] == 0 and np.all(np.diff(train_idx) == 1)
        set_seed(seed)
        train_end = int(train_idx[-1]) + 1
        eval_end = int(max(e.max() for e in eval_sets)) + 1
        X_t = torch.tensor(Xs[:eval_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        y_t = torch.tensor(y[:train_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        model = StatefulLSTM(Xs.shape[1], cfg["hidden"], cfg["dropout"]).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        loss_fn = nn.BCEWithLogitsLoss()
        T = cfg["tbptt"]
        history = []
        for ep in range(epochs):
            model.train()
            state = None                                   # reset at the start of each epoch
            for s in range(0, train_end, T):
                e = min(s + T, train_end)
                logits, state = model(X_t[:, s:e], state)
                loss = loss_fn(logits, y_t[:, s:e])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                state = tuple(h.detach() for h in state)
            if record_every_epoch or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    logits, _ = model(X_t)
                    prob = torch.sigmoid(logits)[0].cpu().numpy()
                history.append([prob[idx] for idx in eval_sets])
        return history

    # ---- 6b. Transformer encoder (extension) ---------------------------------
    class TransformerClassifier(nn.Module):
        """
        Each sample is the last L days of the 69 features. Linear projection +
        learned positional embedding -> pre-norm Transformer encoder -> pooled
        representation (most recent day concatenated with the mean over the window)
        -> Dense(1).
        """

        def __init__(self, n_features, seq_len, d_model, n_heads, n_layers, dropout):
            super().__init__()
            self.inp = nn.Linear(n_features, d_model)
            self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
            nn.init.normal_(self.pos, std=0.02)
            self.in_drop = nn.Dropout(dropout)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                               dropout=dropout, batch_first=True, norm_first=True)
            try:
                self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            except TypeError:                                   # older PyTorch
                self.encoder = nn.TransformerEncoder(layer, n_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, 1))

        def forward(self, x):
            z = self.in_drop(self.inp(x) + self.pos)
            z = self.norm(self.encoder(z))
            pooled = torch.cat([z[:, -1], z.mean(dim=1)], dim=-1)
            return self.head(pooled).squeeze(-1)

    def train_transformer(Xs, y, train_idx, eval_sets, cfg, epochs, seed, record_every_epoch=True):
        set_seed(seed)
        L = cfg["seq_len"]
        # zero rows (= feature mean after standardisation) in front, so that every
        # day has a full window of the L most recent days
        Xpad = torch.tensor(np.vstack([np.zeros((L - 1, Xs.shape[1]), dtype=np.float32),
                                       Xs.astype(np.float32)]), device=DEVICE)
        offsets = torch.arange(L, device=DEVICE)
        y_t = torch.tensor(np.nan_to_num(y), dtype=torch.float32, device=DEVICE)

        def windows(idx_t):              # rows t-L+1 ... t of the original data
            return Xpad[idx_t[:, None] + offsets]

        model = TransformerClassifier(Xs.shape[1], L, cfg["d_model"], cfg["n_heads"],
                                      cfg["n_layers"], cfg["dropout"]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        tr_t = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
        eval_t = [torch.tensor(e, dtype=torch.long, device=DEVICE) for e in eval_sets]
        bs = cfg["batch_size"]
        gen = torch.Generator(device="cpu").manual_seed(seed)
        history = []
        for ep in range(epochs):
            model.train()
            perm = tr_t[torch.randperm(len(tr_t), generator=gen).to(DEVICE)]
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                loss = loss_fn(model(windows(b)), y_t[b])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if record_every_epoch or ep == epochs - 1:
                model.eval()
                out = []
                with torch.no_grad():
                    for e in eval_t:
                        probs = [torch.sigmoid(model(windows(e[s:s + 1024]))).cpu().numpy()
                                 for s in range(0, len(e), 1024)]
                        out.append(np.concatenate(probs))
                history.append(out)
        return history

    # ---- 6c. Shared tuning / final-fit loop ---------------------------------
    def sample_configs(space, n, rng):
        grid = [dict(zip(space, vals)) for vals in product(*space.values())]
        idx = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
        return [grid[i] for i in idx]

    def scale_on(X, fit_idx):
        sc = StandardScaler().fit(X[fit_idx])      # paper: standardisation worked best
        return sc.transform(X).astype(np.float32)

    def run_nn(kind, X, y, folds, n_dev, test_idx, n_trials, max_epochs, n_seeds, rng):
        train_fn = train_lstm if kind == "LSTM" else train_transformer
        space = LSTM_SPACE if kind == "LSTM" else TF_SPACE
        mcol = 1 if SELECT_METRIC == "auc" else 0
        best = None
        for t, cfg in enumerate(sample_configs(space, n_trials, rng)):
            t0 = time.time()
            m = np.full((max_epochs, len(folds), 2), np.nan)       # [epoch, fold, (acc, auc)]
            for f, (tr, va) in enumerate(folds):
                Xs = scale_on(X, tr)
                hist = train_fn(Xs, y, tr, [va], cfg, max_epochs, seed=SEED + 101 * f)
                for ep, (pv,) in enumerate(hist):
                    m[ep, f] = acc_score(y[va], pv), auc_score(y[va], pv)
            mean = np.nanmean(m, axis=1)
            # pick the stopping epoch on a 3-epoch moving average (validation AUC is noisy)
            smooth = pd.Series(mean[:, mcol]).rolling(3, center=True, min_periods=1).mean().values
            ep_best = int(np.nanargmax(smooth))
            score = smooth[ep_best]
            log(f"      {kind} trial {t + 1}/{n_trials} {cfg} -> best epoch {ep_best + 1}: "
                f"dev acc {mean[ep_best, 0]:.3f}, dev AUC {mean[ep_best, 1]:.3f} "
                f"({time.time() - t0:.0f}s)")
            if best is None or score > best["score"]:
                best = dict(score=score, cfg=cfg, epochs=ep_best + 1,
                            dev_acc=mean[ep_best, 0], dev_auc=mean[ep_best, 1])
        # final model: train on all development data (train + validation), average seeds
        dev = np.arange(n_dev)
        Xs = scale_on(X, dev)
        probs = [train_fn(Xs, y, dev, [test_idx], best["cfg"], best["epochs"],
                          seed=SEED + 7 * s, record_every_epoch=False)[-1][0]
                 for s in range(n_seeds)]
        params = dict(best["cfg"], epochs=best["epochs"])
        return dict(dev_acc=best["dev_acc"], dev_auc=best["dev_auc"],
                    p_test=np.mean(probs, axis=0), params=params)


# =============================================================================
# 7. REPORTING
# =============================================================================
def pct(x):
    return "   n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:6.2f}%"


def print_tables(res_df, ci, y_test, y_dev_majority):
    models = [m for m in ["Baseline", "LSTM", "Transformer"] if f"{m}_test_auc" in res_df]
    log("\n" + "=" * 100)
    log("OUR RESULTS  (layout of the paper's Table 1; Dev = mean over walk-forward folds)")
    log("=" * 100)
    hdr = f"{'Model':<6}{'Description':<26}" + "".join(f"{'Dev/Test Acc ' + m:>28}" for m in models) \
        + "".join(f"{'AUC ' + m:>18}" for m in models)
    log(hdr)
    for mid, r in res_df.iterrows():
        line = f"{mid:<6}{r['description']:<26}"
        for m in models:
            line += f"{pct(r[f'{m}_dev_acc']) + ' / ' + pct(r[f'{m}_test_acc']):>28}"
        for m in models:
            lo, hi = ci[(mid, m)]
            line += f"{r[f'{m}_test_auc']:>7.3f} [{lo:.2f},{hi:.2f}]"
        log(line)
    log(f"\nAlways-'Up' accuracy: dev {pct(y_dev_majority)} / test {pct(float(np.mean(y_test)))} "
        "(any accuracy near this is no better than always predicting Up)")
    log("AUC brackets: 95% moving-block bootstrap (21-day blocks) confidence interval on the test set.")

    log("\n" + "-" * 100)
    log("PAPER'S TABLE 1 (for comparison)")
    log("-" * 100)
    log(f"{'Model':<6}{'Dev/Test Acc LSTM':>24}{'Dev/Test Acc Baseline':>26}"
        f"{'AUC LSTM':>12}{'AUC Baseline':>14}")
    for mid in res_df.index:
        a = PAPER_TABLE[mid]
        log(f"{mid:<6}{f'{a[0]:.2f}% / {a[1]:.2f}%':>24}{f'{a[2]:.2f}% / {a[3]:.2f}%':>26}"
            f"{a[4]:>12.2f}{a[5]:>14.2f}")


def make_figures(res_df, ci, preds, y_test):
    models = [m for m in ["Baseline", "LSTM", "Transformer"] if f"{m}_test_auc" in res_df]
    plt.rcParams.update({"axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "text.color": INK, "font.size": 10})
    ids = list(res_df.index)
    x = np.arange(len(ids))
    w = 0.8 / len(models)

    fig1, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for k, m in enumerate(models):
        vals = res_df[f"{m}_test_auc"].values
        lo = np.array([ci[(i, m)][0] for i in ids])
        hi = np.array([ci[(i, m)][1] for i in ids])
        ax.bar(x + (k - (len(models) - 1) / 2) * w, vals - 0.5, w * 0.9, bottom=0.5,
               color=COLORS[m], label=m, edgecolor="white", linewidth=1)
        ax.errorbar(x + (k - (len(models) - 1) / 2) * w, vals, yerr=[vals - lo, hi - vals],
                    fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
    all_lo = min(ci[(i, m)][0] for i in ids for m in models)
    all_hi = max(ci[(i, m)][1] for i in ids for m in models)
    ax.set_ylim(min(all_lo, 0.45) - 0.03, max(all_hi, 0.55) + 0.06)
    ax.axhline(0.5, color=INK_2, lw=1, ls="--")
    ax.text(len(ids) - 0.5, 0.503, "coin flip", ha="right", va="bottom", color=INK_2, fontsize=9)
    ax.set_xticks(x, [f"{i}\n{res_df.loc[i, 'short']}" for i in ids], fontsize=8)
    ax.set_ylabel("Test AUC")
    ax.set_title("Test AUC by feature set (95% block-bootstrap CI)", loc="left")
    ax.legend(frameon=False, ncol=len(models), loc="upper left", bbox_to_anchor=(0, 1))

    ax = axes[1]
    for k, m in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * w, 100 * res_df[f"{m}_test_acc"].values,
               w * 0.9, color=COLORS[m], label=m, edgecolor="white", linewidth=1)
    maj = 100 * float(np.mean(y_test))
    ax.axhline(maj, color=INK_2, lw=1, ls="--")
    ax.text(len(ids) - 0.5, maj + 0.3, f"always 'Up' = {maj:.1f}%", ha="right", va="bottom",
            color=INK_2, fontsize=9)
    lo_lim = min(40, 100 * min(res_df[f"{m}_test_acc"].min() for m in models) - 5)
    ax.set_ylim(lo_lim, max(75, maj + 8))
    ax.set_xticks(x, [f"{i}\n{res_df.loc[i, 'short']}" for i in ids], fontsize=8)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy by feature set", loc="left")
    ax.legend(frameon=False, ncol=len(models), loc="upper left")
    for a in axes:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, "test_auc_and_accuracy.png"), dpi=150)

    # ROC curves for the model with all features (or the last one run)
    mid = 7 if 7 in ids else ids[-1]
    fig2, ax = plt.subplots(figsize=(5.2, 5))
    for m in models:
        fpr, tpr, _ = roc_curve(y_test, preds[(mid, m)])
        ax.plot(fpr, tpr, color=COLORS[m], lw=2,
                label=f"{m} (AUC {res_df.loc[mid, f'{m}_test_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Test ROC, model {mid} ({res_df.loc[mid, 'description']})", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(color=GRID, lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, f"roc_model_{mid}.png"), dpi=150)
    plt.show()


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    t_start = time.time()
    preset = MODE_PRESETS[RUN_MODE]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    np.random.seed(SEED)

    run_lstm = RUN_LSTM and HAVE_TORCH
    run_tf = RUN_TRANSFORMER and HAVE_TORCH
    if (RUN_LSTM or RUN_TRANSFORMER) and not HAVE_TORCH:
        log("PyTorch is not installed: running the logistic baseline only "
            "(pip install torch for the LSTM and the Transformer).")
    if HAVE_TORCH:
        log(f"PyTorch {torch.__version__} on {DEVICE}")
    log(f"Run mode: {RUN_MODE} {preset}")

    # ---- data ----
    prices = load_prices()
    data, fs_cols = build_dataset(prices)
    y = data["y"].values.astype(float)
    n = len(data)
    n_dev, folds, test_idx = make_splits(n, preset["n_folds"])
    dates = data.index
    log(f"\nRaw rows: {len(prices)}  ({prices.index[0].date()} to {prices.index[-1].date()})")
    log(f"Usable rows after 400-day feature warm-up and {HORIZON}-day label horizon: {n}")
    log(f"Features: {sum(len(c) for c in fs_cols.values())} "
        f"({', '.join(f'{len(c)} {FEATURE_SET_NAMES[k].lower()}' for k, c in fs_cols.items())})")
    log(f"Development rows: {n_dev} ({dates[0].date()} to {dates[n_dev - 1].date()}), "
        f"Up share {100 * y[:n_dev].mean():.1f}%   [paper: 62%]")
    log(f"Test rows: {len(test_idx)} ({dates[test_idx[0]].date()} to {dates[test_idx[-1]].date()}), "
        f"Up share {100 * y[test_idx].mean():.1f}%   [paper: 64%]")
    for k, (tr, va) in enumerate(folds):
        log(f"  Fold {k + 1}: train {dates[tr[0]].date()} to {dates[tr[-1]].date()} "
            f"({len(tr)}), validate {dates[va[0]].date()} to {dates[va[-1]].date()} ({len(va)})")
    y_dev_majority = np.mean([y[va].mean() for _, va in folds])

    # ---- models ----
    records, preds, params = [], {}, {}
    for mid in FEATURE_SETS_TO_RUN:
        sets = MODEL_DEFS[mid]
        cols = [c for s in sets for c in fs_cols[s]]
        X = data[cols].values.astype(np.float64)
        desc = "Feature Set" + ("s " if len(sets) > 1 else " ") + " + ".join(map(str, sets))
        short = "+".join(FEATURE_SET_SHORT[s] for s in sets)
        log(f"\n=== Model {mid}: {desc} ({short}), {X.shape[1]} features "
            f"[{time.time() - t_start:.0f}s elapsed] ===")
        rec = dict(model=mid, description=desc, short=short)

        def store(name, out):
            rec[f"{name}_dev_acc"] = out["dev_acc"]
            rec[f"{name}_dev_auc"] = out["dev_auc"]
            rec[f"{name}_test_acc"] = acc_score(y[test_idx], out["p_test"])
            rec[f"{name}_test_auc"] = auc_score(y[test_idx], out["p_test"])
            preds[(mid, name)] = out["p_test"]
            params[(mid, name)] = out["params"]
            log(f"   {name:<12} dev acc {pct(out['dev_acc'])} | test acc "
                f"{pct(rec[f'{name}_test_acc'])} | test AUC {rec[f'{name}_test_auc']:.3f} "
                f"| {out['params']}")

        store("Baseline", run_baseline(X, y, folds, n_dev, test_idx))
        if run_lstm:
            store("LSTM", run_nn("LSTM", X, y, folds, n_dev, test_idx, preset["lstm_trials"],
                                 preset["lstm_epochs"], preset["final_seeds"], rng))
        if run_tf:
            store("Transformer", run_nn("Transformer", X, y, folds, n_dev, test_idx,
                                        preset["tf_trials"], preset["tf_epochs"],
                                        preset["final_seeds"], rng))
        records.append(rec)

    res_df = pd.DataFrame(records).set_index("model")
    models = [m for m in ["Baseline", "LSTM", "Transformer"] if f"{m}_test_auc" in res_df]

    # ---- bootstrap confidence intervals (same resamples for every model -> paired) ----
    y_test = y[test_idx]
    boot = block_bootstrap_indices(len(test_idx), HORIZON, N_BOOTSTRAP, np.random.default_rng(SEED))
    ci, boot_vals = {}, {}
    for mid in res_df.index:
        for m in models:
            b = np.array([auc_score(y_test[bi], preds[(mid, m)][bi]) for bi in boot])
            boot_vals[(mid, m)] = b
            ok = b[~np.isnan(b)]
            ci[(mid, m)] = (np.percentile(ok, 2.5), np.percentile(ok, 97.5))
            res_df.loc[mid, f"{m}_auc_ci_low"] = ci[(mid, m)][0]
            res_df.loc[mid, f"{m}_auc_ci_high"] = ci[(mid, m)][1]

    print_tables(res_df, ci, y_test, y_dev_majority)

    # ---- did the Transformer improve? paired bootstrap of the AUC difference ----
    if "Transformer" in models:
        log("\n" + "-" * 100)
        log("TRANSFORMER vs OTHER MODELS: test AUC difference, paired block bootstrap")
        log("-" * 100)
        for other in [m for m in models if m != "Transformer"]:
            for mid in res_df.index:
                d = boot_vals[(mid, "Transformer")] - boot_vals[(mid, other)]
                d = d[~np.isnan(d)]
                diff = res_df.loc[mid, "Transformer_test_auc"] - res_df.loc[mid, f"{other}_test_auc"]
                log(f"  Model {mid} vs {other:<9}: {diff:+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, "
                    f"{np.percentile(d, 97.5):+.3f}]  share of resamples > 0: {100 * np.mean(d > 0):.0f}%")
        log("  A difference whose interval includes 0 is not a reliable improvement.")

    # ---- save ----
    res_df.to_csv(os.path.join(OUTPUT_DIR, "results_table.csv"))
    pred_df = pd.DataFrame({"date": dates[test_idx], "y": y_test})
    for (mid, m), p in preds.items():
        pred_df[f"model{mid}_{m}"] = p
    pred_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    pd.DataFrame([dict(model=k[0], learner=k[1], **v) for k, v in params.items()]) \
        .to_csv(os.path.join(OUTPUT_DIR, "chosen_hyperparameters.csv"), index=False)
    log(f"\nSaved results, predictions and figures to ./{OUTPUT_DIR}  "
        f"(total {time.time() - t_start:.0f}s)")

    make_figures(res_df, ci, preds, y_test)
    return res_df


if __name__ == "__main__":
    results = main()
