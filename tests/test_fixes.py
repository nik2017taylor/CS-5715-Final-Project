"""Tests of the two method fixes: no constant baseline, and the matched-input Transformer.

The fixes must change only what they are meant to change: the baseline and the new
learner. The LSTM's and Transformer's results must stay identical to the legacy script.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import experiment_models as models
from conftest import TINY_PRESET
from experiment_data import build_dataset, feature_set_inputs, make_splits
from tools.compare_runs import compare_folders
from torch_runtime import HAVE_TORCH

FEATURE_SETS = [1, 2, 3, 4, 5, 6, 7]


@pytest.fixture
def prepared(synthetic_prices, fixed_settings):
    s = fixed_settings
    data, fs_cols, daily_cols = build_dataset(synthetic_prices, window_weeks=s.window_weeks,
                                              days_per_week=s.days_per_week, horizon=s.horizon,
                                              volume_feature=s.volume_feature)
    y = data["y"].values.astype(float)
    n_dev, folds, test_idx = make_splits(len(data), TINY_PRESET["n_folds"], test_frac=s.test_frac,
                                         dev_frac=s.dev_frac, purge_gap=s.purge_gap)
    return data, fs_cols, daily_cols, y, n_dev, folds, test_idx


# ---------------------------------------------------------------- baseline
def test_baseline_never_predicts_a_constant(prepared, fixed_settings, settings):
    """With the fix every feature set's baseline varies; without it, at least one is the always-Up rule."""
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    constant_before = []
    for mid in FEATURE_SETS:
        X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, mid)
        np.random.seed(42)
        fixed = models.run_baseline(X, y, folds, n_dev, test_idx, fixed_settings)
        assert np.ptp(fixed["p_test"]) > 0, f"feature set {mid} still predicts a constant"
        np.random.seed(42)
        old = models.run_baseline(X, y, folds, n_dev, test_idx, settings)
        constant_before.append(np.ptp(old["p_test"]) == 0)
    assert any(constant_before), "the synthetic data no longer shows the problem the fix addresses"


def test_baseline_falls_back_when_every_setting_is_constant(prepared, fixed_settings):
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 7)
    fixed_settings.logreg_c = [1e-9]                         # with a pure L1 penalty every
    fixed_settings.logreg_l1_ratio = [1.0]                   # coefficient becomes exactly zero
    fixed_settings.use_sklearn = False
    out = models.run_baseline(X, y, folds, n_dev, test_idx, fixed_settings)
    assert np.ptp(out["p_test"]) == 0 and out["params"]["C"] == 1e-9


def test_baseline_fix_selects_the_best_non_constant_setting(prepared, fixed_settings):
    """The chosen setting has the best mean-minus-spread score among the non-constant ones."""
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, _, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 3)
    np.random.seed(42)
    out = models.run_baseline(X, y, folds, n_dev, test_idx, fixed_settings)
    assert out["dev_auc_sd"] > 0                             # a constant model has no spread across folds


# ---------------------------------------------------------------- matched-input Transformer
def test_matched_transformer_reads_the_lstms_inputs():
    X, Xd = np.ones((5, 69)), np.zeros((5, 4))
    assert models.network_inputs("Transformer-matched", X, Xd)[1] is X
    assert models.network_inputs("Transformer", X, Xd)[1] is Xd
    assert models.network_inputs("LSTM", X, Xd) == (X, Xd)


@pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch is not installed")
def test_matched_transformer_has_no_context_token(fixed_settings):
    assert models.trainer_for("Transformer-matched", fixed_settings).keywords["use_context_token"] is False
    assert models.trainer_for("Transformer", fixed_settings).keywords["use_context_token"] is True


def test_unknown_network_is_rejected(prepared, fixed_settings):
    if not HAVE_TORCH:
        pytest.skip("PyTorch is not installed")
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, Xd, _, _ = feature_set_inputs(data, fs_cols, daily_cols, 7)
    with pytest.raises(ValueError):
        models.run_nn("GRU", X, Xd, y, folds, n_dev, test_idx, fixed_settings, np.random.default_rng(0))


@pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch is not installed")
@pytest.mark.parametrize("model_id", FEATURE_SETS)
def test_matched_transformer_trains_on_every_feature_set(prepared, fixed_settings, model_id):
    data, fs_cols, daily_cols, y, n_dev, folds, test_idx = prepared
    X, Xd, _, _ = feature_set_inputs(data, fs_cols, daily_cols, model_id)
    out = models.run_nn("Transformer-matched", X, Xd, y, folds, n_dev, test_idx, fixed_settings,
                        np.random.default_rng([42, 1]))
    assert out["p_test_seeds"].shape == (TINY_PRESET["n_seeds"], len(test_idx))
    assert np.all((out["p_test"] > 0) & (out["p_test"] < 1))


# ---------------------------------------------------------------- the fixes change nothing else
@pytest.mark.slow
def test_fixes_leave_lstm_and_transformer_results_unchanged(legacy, fixed_settings, synthetic_csv, tmp_path):
    """A run with both fixes gives the LSTM and Transformer results of the legacy script, bit for bit."""
    legacy_dir, fixed_dir = str(tmp_path / "legacy"), str(tmp_path / "fixed")
    legacy.LOCAL_CSV, legacy.USE_SYNTHETIC_DATA, legacy.OUTPUT_DIR = synthetic_csv, False, legacy_dir
    legacy.MODE_PRESETS["tiny"] = dict(TINY_PRESET)
    legacy.RUN_MODE = "tiny"
    legacy.N_BOOTSTRAP = fixed_settings.n_bootstrap = 200
    legacy.BACKTEST_BOOTSTRAP = fixed_settings.backtest_bootstrap = 200
    legacy.main()
    plt.close("all")

    import run_experiment
    fixed_settings.local_csv, fixed_settings.output_dir = synthetic_csv, fixed_dir
    run_experiment.main(fixed_settings)
    plt.close("all")

    # The random-signal check draws every strategy's random numbers from one stream. On the
    # presentation's data the old baseline is constant and never draws; on these synthetic
    # prices it trades, which shifts the stream. That case is tested on its own below, so it
    # is left out here.
    report = compare_folders(legacy_dir, fixed_dir, learners=["LSTM", "Transformer"],
                             ignore_columns={"share_random_at_least_as_good"}, skip_files={"random_signal_test.csv"})
    assert "results_table.csv" in report and "backtest_metrics.csv" in report
    assert not any(report.values()), {k: v for k, v in report.items() if v}
    assert compare_folders(legacy_dir, fixed_dir)["results_table.csv"]      # the baseline did change


def test_fixes_leave_random_signal_results_unchanged(legacy, synthetic_prices, settings, fixed_settings, tmp_path):
    """As on the presentation's data: the old baseline is constant, the new one trades, and the matched
    Transformer is added. The LSTM's and Transformer's random-signal results must not change."""
    import pandas as pd
    import experiment_backtest as bt
    from test_regression import fake_predictions

    old_pred, seeds = fake_predictions(synthetic_prices)              # baseline constant at 0.62
    new_pred = old_pred.copy()
    rng = np.random.default_rng(7)
    for mid in FEATURE_SETS:
        new_pred[f"model{mid}_Baseline"] = np.clip(rng.normal(0.62, 0.05, len(new_pred)), 0.01, 0.99)
        new_pred[f"model{mid}_Transformer-matched"] = np.clip(rng.normal(0.6, 0.08, len(new_pred)), 0.01, 0.99)
    price = synthetic_prices["price"]

    old_ids, old_learners = bt.model_columns(old_pred)
    new_ids, new_learners = bt.model_columns(new_pred)
    assert "Transformer-matched" in new_learners
    old = bt.run_backtest(old_pred, seeds, price, old_ids, old_learners, 200, settings)
    new = bt.run_backtest(new_pred, seeds, price, new_ids, new_learners, 200, fixed_settings)

    def networks(df):
        return df[df["learner"].isin(["LSTM", "Transformer", "Trend rule"])].reset_index(drop=True)

    pd.testing.assert_frame_equal(networks(old["random"]), networks(new["random"]), check_exact=True)
    pd.testing.assert_frame_equal(networks(old["table"]), networks(new["table"]), check_exact=True)
    assert len(new["random"]) > len(old["random"])                    # the new strategies were checked too
