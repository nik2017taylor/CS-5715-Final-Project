"""Data-leakage tests: nothing a model or a trading rule uses at date t depends on data after t.

The main technique is perturbation: change the data after some point and check that
everything that should only use earlier data is unchanged.
"""

import numpy as np
import pandas as pd
import pytest

import experiment_backtest as bt
from experiment_config import ExperimentSettings
from experiment_data import build_dataset, feature_set_inputs, make_splits, pad_daily_channels, window_rows
from experiment_models import run_baseline, scale_on
from torch_runtime import HAVE_TORCH

HORIZON = 21
WEEKS = [1, 2, 3] + [4 * k for k in range(1, 21)]
FEATURE_SETS = [1, 2, 3, 4, 5, 6, 7]


def dataset(prices, volume_feature="relative"):
    return build_dataset(prices, window_weeks=WEEKS, days_per_week=5, horizon=HORIZON,
                         volume_feature=volume_feature)


def perturb_after(prices, cut, seed=0):
    """Copy of the prices with every price and volume after row ``cut`` changed at random."""
    rng = np.random.default_rng(seed)
    out = prices.copy()
    tail = len(out) - cut - 1
    out.iloc[cut + 1:, out.columns.get_loc("price")] *= np.exp(rng.normal(0, 0.05, tail))
    out.iloc[cut + 1:, out.columns.get_loc("volume")] *= np.exp(rng.normal(0, 0.5, tail))
    return out


# ---------------------------------------------------------------- features and labels
@pytest.mark.parametrize("volume_feature", ["relative", "raw"])
@pytest.mark.parametrize("cut", [900, 1500, 2400])
def test_features_use_only_past_data(synthetic_prices, volume_feature, cut):
    """Changing prices and volumes after day t leaves every feature and daily channel up to t unchanged."""
    data, fs_cols, daily_cols = dataset(synthetic_prices, volume_feature)
    changed, _, _ = dataset(perturb_after(synthetic_prices, cut), volume_feature)
    cut_date = synthetic_prices.index[cut]
    feature_cols = [c for c in data.columns if c != "y"]
    a = data.loc[:cut_date, feature_cols]
    b = changed.loc[:cut_date, feature_cols]
    pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("cut", [900, 1500, 2400])
def test_labels_look_exactly_21_sessions_ahead(synthetic_prices, cut):
    """Labels up to t - 21 are unchanged by data after t; the label at t - 20 can change."""
    data, _, _ = dataset(synthetic_prices)
    changed, _, _ = dataset(perturb_after(synthetic_prices, cut))
    safe_date = synthetic_prices.index[cut - HORIZON]
    pd.testing.assert_series_equal(data.loc[:safe_date, "y"], changed.loc[:safe_date, "y"])
    p = synthetic_prices["price"]
    for date in data.index[::97]:
        i = p.index.get_loc(date)
        assert data.loc[date, "y"] == float(np.log(p.iloc[i + HORIZON] / p.iloc[i]) > 0)


def test_rows_without_a_full_label_window_are_dropped(synthetic_prices):
    data, _, _ = dataset(synthetic_prices)
    last_usable = synthetic_prices.index[-1 - HORIZON]
    assert data.index[-1] <= last_usable
    assert data["y"].notna().all()


# ---------------------------------------------------------------- scaling
@pytest.mark.parametrize("use_sklearn", [True, False])
def test_scaler_is_fitted_on_training_rows_only(synthetic_prices, use_sklearn):
    """Changing rows outside the fitting rows leaves the scaled training rows unchanged."""
    data, fs_cols, daily_cols = dataset(synthetic_prices)
    X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 7)
    fit_rows = np.arange(1200)
    X2 = X.copy()
    X2[1200:] = X2[1200:] * 3.0 + 7.0
    a = scale_on(X, fit_rows, use_sklearn=use_sklearn)
    b = scale_on(X2, fit_rows, use_sklearn=use_sklearn)
    np.testing.assert_array_equal(a[:1200], b[:1200])
    assert np.allclose(a[:1200].mean(axis=0), 0, atol=1e-4)


# ---------------------------------------------------------------- models never see evaluation labels
def splits_for(data, n_folds=2):
    return make_splits(len(data), n_folds, test_frac=0.10, dev_frac=0.10, purge_gap=HORIZON)


def scramble_unseen_labels(y, n_dev, test_idx):
    """Flips every label in the purge gap and the test set: none of them may influence fitting."""
    y2 = y.copy()
    y2[n_dev:] = 1.0 - y2[n_dev:]
    assert np.all(y2[test_idx] != y[test_idx])
    return y2


@pytest.mark.parametrize("model_id", FEATURE_SETS)
def test_baseline_never_uses_test_or_purged_labels(synthetic_prices, model_id):
    data, fs_cols, daily_cols = dataset(synthetic_prices)
    X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, model_id)
    y = data["y"].values.astype(float)
    n_dev, folds, test_idx = splits_for(data)
    settings = ExperimentSettings()
    np.random.seed(42)
    a = run_baseline(X, y, folds, n_dev, test_idx, settings)
    np.random.seed(42)
    b = run_baseline(X, scramble_unseen_labels(y, n_dev, test_idx), folds, n_dev, test_idx, settings)
    np.testing.assert_array_equal(a["p_test"], b["p_test"])
    assert a["params"] == b["params"] and a["dev_auc"] == b["dev_auc"]


@pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch is not installed")
@pytest.mark.parametrize("kind", ["LSTM", "Transformer", "Transformer-matched"])
@pytest.mark.parametrize("model_id", [1, 7])
def test_networks_never_use_test_or_purged_labels(synthetic_prices, kind, model_id):
    """Tuning, temperature scaling and final fits give identical test probabilities when unseen labels change."""
    from conftest import TINY_PRESET
    from experiment_models import run_nn
    data, fs_cols, daily_cols = dataset(synthetic_prices)
    X, Xd, _, _ = feature_set_inputs(data, fs_cols, daily_cols, model_id)
    y = data["y"].values.astype(float)
    n_dev, folds, test_idx = splits_for(data)
    settings = ExperimentSettings()
    settings.mode_presets["tiny"] = dict(TINY_PRESET)
    settings.run_mode = "tiny"
    a = run_nn(kind, X, Xd, y, folds, n_dev, test_idx, settings, np.random.default_rng(42))
    b = run_nn(kind, X, Xd, scramble_unseen_labels(y, n_dev, test_idx), folds, n_dev, test_idx, settings,
               np.random.default_rng(42))
    np.testing.assert_array_equal(a["p_test_seeds"], b["p_test_seeds"])
    assert a["params"] == b["params"]


@pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch is not installed")
def test_lstm_prediction_at_t_ignores_later_inputs(synthetic_prices):
    """The stateful LSTM reads days in order: changing inputs after day t leaves its logits up to t unchanged."""
    from experiment_lstm import train_lstm
    data, fs_cols, daily_cols = dataset(synthetic_prices)
    X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 7)
    y = data["y"].values.astype(float)
    train = np.arange(1500)
    Xs = scale_on(X, train, use_sklearn=True)
    cfg = dict(hidden=8, dropout=0.0, lr=1e-3, tbptt=21)
    evaluate = np.arange(1500, 2000)
    Xs2 = Xs.copy()
    Xs2[1800:] += 5.0
    a, _ = train_lstm(dict(X=Xs), y, train, [evaluate], cfg, 1, seed=0)
    b, _ = train_lstm(dict(X=Xs2), y, train, [evaluate], cfg, 1, seed=0)
    np.testing.assert_array_equal(a[0][0][:300], b[0][0][:300])       # days 1500..1799
    assert not np.array_equal(a[0][0][300:], b[0][0][300:])


# ---------------------------------------------------------------- Transformer windows
@pytest.mark.parametrize("seq_len", [20, 60])
def test_transformer_window_ends_on_the_forecast_date(seq_len):
    """Day t's window holds days t - L + 1 .. t, zero-padded before the first day, and nothing later."""
    n = 300
    Xd = np.arange(1, n + 1, dtype=float)[:, None]          # channel value = day number + 1
    padded = pad_daily_channels(Xd, seq_len)
    days = np.arange(n)
    windows = padded[window_rows(days, seq_len)][:, :, 0]
    for t in days:
        expected = np.arange(t - seq_len + 2, t + 2, dtype=float)
        expected[expected < 1] = 0.0                        # padding before the first day
        np.testing.assert_array_equal(windows[t], expected)
        assert windows[t].max() == t + 1                    # the last token is today, never tomorrow


@pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch is not installed")
def test_transformer_prediction_at_t_ignores_later_inputs(synthetic_prices):
    from experiment_transformer import train_transformer
    data, fs_cols, daily_cols = dataset(synthetic_prices)
    X, Xd, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 7)
    y = data["y"].values.astype(float)
    train = np.arange(1500)
    scaled = dict(X=scale_on(X, train, use_sklearn=True), Xd=scale_on(Xd, train, use_sklearn=True))
    changed = {k: v.copy() for k, v in scaled.items()}
    changed["X"][1800:] += 5.0
    changed["Xd"][1800:] += 5.0
    cfg = dict(seq_len=20, d_model=16, n_heads=2, n_layers=1, dropout=0.0, lr=1e-3, weight_decay=0.01, batch_size=64)
    kw = dict(train_stride=5, label_smoothing=0.1, warmup_epochs=1, ckpt_average=3, use_context_token=True)
    evaluate = np.arange(1500, 2000)
    a, _ = train_transformer(scaled, y, train, [evaluate], cfg, 1, seed=0, **kw)
    b, _ = train_transformer(changed, y, train, [evaluate], cfg, 1, seed=0, **kw)
    np.testing.assert_array_equal(a[0][0][:300], b[0][0][:300])
    assert not np.array_equal(a[0][0][300:], b[0][0][300:])


# ---------------------------------------------------------------- trading rules
@pytest.mark.parametrize("threshold_mode", ["rolling_median", "fixed"])
def test_position_at_t_uses_only_predictions_up_to_t(threshold_mode):
    rng = np.random.default_rng(0)
    p = pd.Series(rng.random(600))
    kw = dict(threshold_mode=threshold_mode, fixed_threshold=0.5, lookback=252, min_history=21)
    a = bt.positions_from_probs(p, **kw)
    for cut in [30, 250, 400]:
        p2 = p.copy()
        p2.iloc[cut + 1:] = rng.random(len(p) - cut - 1)
        b = bt.positions_from_probs(p2, **kw)
        pd.testing.assert_series_equal(a.iloc[:cut + 1], b.iloc[:cut + 1])


def test_rolling_threshold_excludes_today():
    """Today's probability is compared with the median of earlier ones only."""
    p = pd.Series([0.5] * 30 + [0.9])
    pos = bt.positions_from_probs(p, threshold_mode="rolling_median", fixed_threshold=0.5, lookback=252,
                                  min_history=21)
    assert pos.iloc[-1] == 1.0
    p = pd.Series([0.5] * 30 + [0.1])
    pos = bt.positions_from_probs(p, threshold_mode="rolling_median", fixed_threshold=0.5, lookback=252,
                                  min_history=21)
    assert pos.iloc[-1] == 0.0


def test_trend_rule_uses_only_past_prices(synthetic_prices):
    price = synthetic_prices["price"]
    a = bt.trend_positions(price, 210)
    cut = 1500
    b = bt.trend_positions(perturb_after(synthetic_prices, cut)["price"], 210)
    pd.testing.assert_series_equal(a.iloc[:cut + 1], b.iloc[:cut + 1])


def test_position_earns_the_next_days_return():
    """A position chosen at today's close earns the return from today's close to tomorrow's."""
    price = pd.Series([100.0, 110.0, 99.0, 99.0], index=pd.bdate_range("2019-01-01", periods=4))
    next_ret = price.pct_change().shift(-1)
    pos = pd.Series([1.0, 0.0, 1.0, 1.0], index=price.index)
    r, trades = bt.strategy_returns(pos, next_ret, cost_bps=0.0)
    np.testing.assert_allclose(r.iloc[:3].values, [0.10, 0.0, 0.0])
    assert list(trades) == [0.0, 1.0, 1.0, 0.0]


def test_backtest_results_ignore_data_after_the_test_period(synthetic_prices):
    """Prices after the last prediction date only set that day's next return; earlier days are unaffected."""
    settings = ExperimentSettings()
    rng = np.random.default_rng(1)
    dates = synthetic_prices.index[-400:-100]
    pred = pd.DataFrame({"y": (rng.random(300) < 0.6).astype(float),
                         "model7_LSTM": rng.random(300), "model7_Transformer": rng.random(300)}, index=dates)
    price = synthetic_prices["price"]
    later = price.copy()
    later.iloc[-99:] *= 1.5                      # everything after the day following the last prediction
    a = bt.run_backtest(pred, None, price, [7], ["LSTM", "Transformer"], 50, settings)
    b = bt.run_backtest(pred, None, later, [7], ["LSTM", "Transformer"], 50, settings)
    pd.testing.assert_frame_equal(a["table"], b["table"], check_exact=True)
