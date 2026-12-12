"""Regression tests: the modular code must behave exactly like legacy/stock_lstm_transformer_v2.py.

Every comparison is exact (bit-for-bit), not approximate. Each test runs the legacy
function and the modular one on the same inputs, for all seven feature sets where the
feature set matters. Tests that train networks are skipped when PyTorch is missing.

Run with:  pytest tests            (everything)
           pytest tests -m "not slow"   (skip the end-to-end runs)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import experiment_backtest as bt_mod
import experiment_compat as compat
import experiment_evaluation as ev
import experiment_models as models
from conftest import TINY_PRESET
from experiment_data import build_dataset, feature_set_inputs, make_splits
from tools.compare_runs import compare_folders
from torch_runtime import HAVE_TORCH

FEATURE_SETS = [1, 2, 3, 4, 5, 6, 7]
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch is not installed")
TIMING_KEYS = {"tuning_seconds", "final_train_seconds_per_seed", "seconds_per_epoch", "train_samples_per_second",
               "inference_seconds", "total_seconds", "train_seconds", "eval_seconds"}


def modular_dataset(prices, settings):
    return build_dataset(prices, window_weeks=settings.window_weeks, days_per_week=settings.days_per_week,
                         horizon=settings.horizon, volume_feature=settings.volume_feature)


def modular_splits(n, n_folds, settings):
    return make_splits(n, n_folds, test_frac=settings.test_frac, dev_frac=settings.dev_frac,
                       purge_gap=settings.purge_gap)


def assert_same_output(legacy_out, modular_out):
    """Same scores, probabilities, chosen settings and non-timing cost entries."""
    for key in ["dev_acc", "dev_auc", "dev_auc_sd"]:
        assert legacy_out[key] == modular_out[key] or (np.isnan(legacy_out[key]) and np.isnan(modular_out[key])), key
    np.testing.assert_array_equal(legacy_out["p_test"], modular_out["p_test"])
    np.testing.assert_array_equal(legacy_out["p_test_seeds"], modular_out["p_test_seeds"])
    assert legacy_out["params"] == modular_out["params"]
    for key, value in legacy_out["cost"].items():
        if key not in TIMING_KEYS:
            assert value == modular_out["cost"][key] or (np.isnan(value) and np.isnan(modular_out["cost"][key])), key


# ---------------------------------------------------------------- data and splits
@pytest.mark.parametrize("volume_feature", ["relative", "raw"])
def test_dataset_matches_legacy(legacy, synthetic_prices, settings, volume_feature):
    legacy.VOLUME_FEATURE = volume_feature
    settings.volume_feature = volume_feature
    old = legacy.build_dataset(synthetic_prices.copy())
    new = modular_dataset(synthetic_prices.copy(), settings)
    pd.testing.assert_frame_equal(old[0], new[0], check_exact=True)
    assert old[1] == new[1] and old[2] == new[2]


@pytest.mark.parametrize("model_id", FEATURE_SETS)
def test_feature_set_inputs_match_legacy(legacy, synthetic_prices, settings, model_id):
    data, fs_cols, daily_cols = modular_dataset(synthetic_prices, settings)
    X, Xd, desc, short = feature_set_inputs(data, fs_cols, daily_cols, model_id)
    sets = legacy.MODEL_DEFS[model_id]
    np.testing.assert_array_equal(X, data[[c for s in sets for c in fs_cols[s]]].values.astype(np.float64))
    np.testing.assert_array_equal(Xd, data[[c for s in sets for c in daily_cols[s]]].values.astype(np.float64))
    assert short == "+".join(legacy.FEATURE_SET_SHORT[s] for s in sets)


@pytest.mark.parametrize("n", [500, 2577, 9645])
@pytest.mark.parametrize("n_folds", [2, 3, 4, 5])
def test_splits_match_legacy(legacy, settings, n, n_folds):
    old = legacy.make_splits(n, n_folds)
    new = modular_splits(n, n_folds, settings)
    assert old[0] == new[0]
    np.testing.assert_array_equal(old[2], new[2])
    for (tr0, va0), (tr1, va1) in zip(old[1], new[1], strict=True):
        np.testing.assert_array_equal(tr0, tr1)
        np.testing.assert_array_equal(va0, va1)


# ---------------------------------------------------------------- scores and statistics
def test_scores_match_legacy(legacy):
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = (rng.random(400) < 0.65).astype(float)
        p = np.clip(rng.normal(0.6, 0.15, 400), 0.01, 0.99)
        assert legacy.auc_score(y, p) == ev.auc_score(y, p)
        assert legacy.acc_score(y, p) == ev.acc_score(y, p)
        assert legacy.log_loss(y, p) == ev.log_loss(y, p)
        assert legacy.brier(y, p) == ev.brier(y, p)
        assert legacy.calibration_error(y, p) == ev.calibration_error(y, p)
        z = rng.normal(0, 1, 400)
        assert legacy.fit_temperature(z, y) == ev.fit_temperature(z, y)
        for a, b in zip(legacy.roc_curve(y, p), compat.roc_curve(y, p)):
            np.testing.assert_array_equal(a, b)
    per_fold = rng.random((15, 3))
    np.testing.assert_array_equal(legacy.selection_score(per_fold), ev.selection_score(per_fold, 0.5))
    np.testing.assert_array_equal(legacy.block_bootstrap_indices(964, 21, 50, np.random.default_rng(42)),
                                  ev.block_bootstrap_indices(964, 21, 50, np.random.default_rng(42)))


# ---------------------------------------------------------------- models, per feature set
@pytest.fixture
def prepared(legacy, synthetic_prices, settings):
    data, fs_cols, daily_cols = modular_dataset(synthetic_prices, settings)
    y = data["y"].values.astype(float)
    n_dev, folds, test_idx = modular_splits(len(data), TINY_PRESET["n_folds"], settings)
    return data, fs_cols, daily_cols, y, n_dev, folds, test_idx


@pytest.mark.parametrize("use_sklearn", [True, False])
@pytest.mark.parametrize("model_id", FEATURE_SETS)
def test_baseline_matches_legacy(legacy, settings, prepared, model_id, use_sklearn):
    if use_sklearn and not compat.HAVE_SKLEARN:
        pytest.skip("scikit-learn is not installed")
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, model_id)
    legacy._SK = compat.HAVE_SKLEARN and use_sklearn
    settings.use_sklearn = use_sklearn
    np.random.seed(settings.seed)                       # SAGA reads NumPy's global random state
    old = legacy.run_baseline(X, y, folds, n_dev, test_idx)
    np.random.seed(settings.seed)
    new = models.run_baseline(X, y, folds, n_dev, test_idx, settings)
    assert_same_output(old, new)


@needs_torch
@pytest.mark.parametrize("kind", ["LSTM", "Transformer"])
@pytest.mark.parametrize("model_id", FEATURE_SETS)
def test_network_matches_legacy(legacy, settings, prepared, model_id, kind):
    """Tuning, temperature scaling and multi-seed refits give identical probabilities."""
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, Xd, _, _ = feature_set_inputs(data, fs_cols, daily_cols, model_id)
    np.random.seed(settings.seed)
    old = legacy.run_nn(kind, X, Xd, y, folds, n_dev, test_idx, TINY_PRESET, np.random.default_rng(settings.seed))
    np.random.seed(settings.seed)
    new = models.run_nn(kind, X, Xd, y, folds, n_dev, test_idx, settings, np.random.default_rng(settings.seed))
    assert_same_output(old, new)


@needs_torch
@pytest.mark.parametrize("kind", ["LSTM", "Transformer"])
def test_training_history_matches_legacy(legacy, settings, prepared, kind):
    """Logits after every epoch match, for a fold fit with several evaluation sets."""
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, Xd, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 7)
    tr, va = folds[0]
    scaled = dict(X=models.scale_on(X, tr, use_sklearn=True), Xd=models.scale_on(Xd, tr, use_sklearn=True))
    cfg = (dict(hidden=16, dropout=0.2, lr=1e-3, tbptt=21) if kind == "LSTM" else
           dict(seq_len=20, d_model=16, n_heads=2, n_layers=1, dropout=0.1, lr=1e-3, weight_decay=0.01,
                batch_size=64))
    old_fn = legacy.train_lstm if kind == "LSTM" else legacy.train_transformer
    old = old_fn(scaled, y, tr, [va, test_idx], cfg, 3, seed=7)
    new, stats = models.trainer_for(kind, settings)(scaled, y, tr, [va, test_idx], cfg, 3, seed=7)
    for old_epoch, new_epoch in zip(old, new, strict=True):
        for a, b in zip(old_epoch, new_epoch, strict=True):
            np.testing.assert_array_equal(a, b)
    for key in ["epochs", "steps", "samples", "parameters"]:
        assert legacy.LAST_FIT[key] == stats[key]


# ---------------------------------------------------------------- analysis
def fake_predictions(prices, n_days=300, seed=3):
    """Test-period predictions for all 7 feature sets and 3 learners, with 3 seeds each."""
    rng = np.random.default_rng(seed)
    dates = prices.index[-n_days - 5:-5]
    pred = pd.DataFrame({"y": (rng.random(n_days) < 0.65).astype(float)}, index=dates)
    seeds = pd.DataFrame(index=dates)
    for mid in FEATURE_SETS:
        pred[f"model{mid}_Baseline"] = 0.62
        for learner in ["LSTM", "Transformer"]:
            mat = np.clip(rng.normal(0.6, 0.08, (3, n_days)), 0.01, 0.99)
            pred[f"model{mid}_{learner}"] = mat.mean(axis=0)
            for s in range(3):
                seeds[f"model{mid}_{learner}_seed{s}"] = mat[s]
    pred.index.name = seeds.index.name = "date"
    return pred, seeds


def test_calibration_matches_legacy(legacy, synthetic_prices, tmp_path):
    legacy.OUTPUT_DIR = str(tmp_path)
    pred, _ = fake_predictions(synthetic_prices)
    ids, learners = bt_mod.model_columns(pred)
    assert (ids, learners) == legacy.model_columns(pred)
    old = legacy.run_calibration(pred, ids, learners)
    plt.close("all")
    pd.testing.assert_frame_equal(old, bt_mod.calibration_table(pred, ids, learners), check_exact=True)


@pytest.mark.parametrize("threshold_mode", ["rolling_median", "fixed"])
def test_backtest_matches_legacy(legacy, synthetic_prices, settings, tmp_path, threshold_mode):
    legacy.OUTPUT_DIR = str(tmp_path)
    legacy.THRESHOLD_MODE = settings.threshold_mode = threshold_mode
    pred, seeds = fake_predictions(synthetic_prices)
    ids, learners = bt_mod.model_columns(pred)
    old_table, old_curves, old_draws = legacy.run_backtest(pred, seeds, synthetic_prices["price"], ids, learners, 200)
    new = bt_mod.run_backtest(pred, seeds, synthetic_prices["price"], ids, learners, 200, settings)
    pd.testing.assert_frame_equal(old_table, new["table"], check_exact=True)
    for name, key in [("random_signal_test.csv", "random"), ("backtest_differences.csv", "differences"),
                      ("backtest_seeds.csv", "seeds")]:
        old = pd.read_csv(os.path.join(tmp_path, name))
        fresh = os.path.join(tmp_path, "new_" + name)
        new[key].to_csv(fresh, index=False)
        pd.testing.assert_frame_equal(old, pd.read_csv(fresh), check_exact=True)
    assert old_curves.keys() == new["curves"].keys()
    for k in old_curves:
        pd.testing.assert_series_equal(old_curves[k], new["curves"][k], check_exact=True)
    for k in old_draws:
        np.testing.assert_array_equal(old_draws[k], new["random_draws"][k])


# ---------------------------------------------------------------- end to end, all seven feature sets
@pytest.mark.slow
def test_full_run_matches_legacy(legacy, settings, synthetic_csv, tmp_path):
    """Both scripts, run end to end on the same prices, write identical result files.

    Covers all seven feature sets, the baseline, both networks (when PyTorch is
    installed), the bootstrap intervals, calibration, backtest and random-signal check.
    """
    legacy_dir, modular_dir = str(tmp_path / "legacy"), str(tmp_path / "modular")
    legacy.LOCAL_CSV = synthetic_csv
    legacy.USE_SYNTHETIC_DATA = False
    legacy.OUTPUT_DIR = legacy_dir
    legacy.MODE_PRESETS["tiny"] = dict(TINY_PRESET)
    legacy.RUN_MODE = "tiny"
    legacy.FEATURE_SETS_TO_RUN = FEATURE_SETS
    legacy.N_BOOTSTRAP = settings.n_bootstrap = 200
    legacy.BACKTEST_BOOTSTRAP = settings.backtest_bootstrap = 200
    legacy.main()
    plt.close("all")

    import run_experiment
    settings.local_csv = synthetic_csv
    settings.output_dir = modular_dir
    settings.feature_sets = FEATURE_SETS
    run_experiment.main(settings)
    plt.close("all")

    report = compare_folders(legacy_dir, modular_dir)
    assert "results_table.csv" in report and "backtest_metrics.csv" in report
    assert not any(report.values()), {k: v for k, v in report.items() if v}


@pytest.mark.slow
@pytest.mark.skipif(not (os.environ.get("V2_REFERENCE_RESULTS") and os.environ.get("V2_CANDIDATE_RESULTS")),
                    reason="set V2_REFERENCE_RESULTS and V2_CANDIDATE_RESULTS to compare two real runs")
def test_real_runs_match():
    """Compares a real legacy run with a real modular run (e.g. results_v2 and results_modular)."""
    report = compare_folders(os.environ["V2_REFERENCE_RESULTS"], os.environ["V2_CANDIDATE_RESULTS"])
    assert report and not any(report.values()), {k: v for k, v in report.items() if v}
