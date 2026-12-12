# -*- coding: utf-8 -*-
"""Run the full v2 experiment: LSTM replication vs. Transformer, with analysis.

Open in Spyder and press F5, or run ``python run_experiment.py``.

This is the modular version of ``legacy/stock_lstm_transformer_v2.py``, the script
that produced the presentation's results. With the same settings, data and library
versions it produces identical predictions and results; ``tests/`` checks this.

Modules
-------
experiment_config.py       settings (ExperimentSettings), constants, logging
experiment_data.py         prices, features, labels and chronological splits
experiment_compat.py       scikit-learn / SciPy with NumPy fallbacks
experiment_models.py       logistic baseline; tuning, calibration and seeds for the networks
experiment_lstm.py         stateful LSTM
experiment_transformer.py  Transformer encoder with a context token
torch_runtime.py           PyTorch device and seeding
experiment_evaluation.py   scores, bootstrap intervals, result tables
experiment_backtest.py     calibration, long-or-cash backtest, random-signal check
experiment_cost.py         timings, run information, computational cost
experiment_plots.py        figures

Outputs (in OUTPUT_DIR)
-----------------------
results_table.csv, seed_results.csv, test_predictions.csv, test_predictions_by_seed.csv,
chosen_hyperparameters.csv, calibration.csv, backtest_metrics.csv, backtest_seeds.csv,
backtest_differences.csv, random_signal_test.csv, computational_cost.csv,
stage_timings.csv, run_info.txt, and figures (.png).
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_backtest import (calibration_table, model_columns, print_backtest, print_calibration,
                                 run_backtest, write_backtest)
from experiment_compat import sklearn, sklearn_in_use
from experiment_config import LEARNERS, ExperimentSettings, log
from experiment_cost import CostTracker, report_cost, write_run_info
from experiment_data import build_dataset, feature_set_inputs, load_prices, make_splits
from experiment_evaluation import (auc_intervals, paired_auc_differences, pct, print_tables,
                                   print_transformer_comparisons, summarise_learner, write_result_tables)
from experiment_models import run_baseline, run_nn
from experiment_plots import plot_architectures, plot_backtest, plot_calibration, plot_classification, plot_cost
from torch_runtime import DEVICE, HAVE_TORCH, torch


# =============================================================================
# SETTINGS (defaults reproduce the presentation's run)
# =============================================================================
RUN_MODE = "quick"                  # "quick", "standard" or "full"
FEATURE_SETS_TO_RUN = [1, 2, 3, 4, 5, 6, 7]
RUN_LSTM = True
RUN_TRANSFORMER = True
RUN_MATCHED_TRANSFORMER = True      # input ablation: the Transformer on the LSTM's inputs
BASELINE_EXCLUDE_CONSTANT = True    # False reproduces the presentation's baseline
ANALYSIS_ONLY = False               # True: redo the analysis from OUTPUT_DIR without retraining

OUTPUT_DIR = "results_modular"
DATA_DIR = "data"                   # the price cache is shared with the legacy script
LOCAL_CSV = None                    # optional CSV with Date, Close (or Adj Close), Volume
USE_SYNTHETIC_DATA = os.environ.get("REPLICATE_SYNTHETIC", "0") == "1"   # pipeline check only
USE_SKLEARN = True                  # False forces the built-in NumPy versions
SEED = 42


def make_settings() -> ExperimentSettings:
    """Settings from the constants above; every other value is in experiment_config.py."""
    return ExperimentSettings(run_mode=RUN_MODE, feature_sets=list(FEATURE_SETS_TO_RUN), run_lstm=RUN_LSTM,
                              run_transformer=RUN_TRANSFORMER, run_matched_transformer=RUN_MATCHED_TRANSFORMER,
                              baseline_exclude_constant=BASELINE_EXCLUDE_CONSTANT, output_dir=OUTPUT_DIR, data_dir=DATA_DIR,
                              local_csv=LOCAL_CSV, use_synthetic_data=USE_SYNTHETIC_DATA,
                              use_sklearn=USE_SKLEARN, seed=SEED)


def load_dataset(settings: ExperimentSettings):
    prices = load_prices(settings)
    data, fs_cols, daily_cols = build_dataset(prices, window_weeks=settings.window_weeks,
                                              days_per_week=settings.days_per_week, horizon=settings.horizon,
                                              volume_feature=settings.volume_feature)
    return prices, data, fs_cols, daily_cols


def print_dataset_summary(prices, data, y, n_dev, folds, test_idx):
    dates = data.index
    log(f"\nRaw rows: {len(prices)} ({prices.index[0].date()} to {prices.index[-1].date()}); usable rows: {len(data)}")
    log(f"Development rows: {n_dev} ({dates[0].date()} to {dates[n_dev - 1].date()}), Up share "
        f"{100 * y[:n_dev].mean():.1f}%")
    log(f"Test rows: {len(test_idx)} ({dates[test_idx[0]].date()} to {dates[test_idx[-1]].date()}), Up share "
        f"{100 * y[test_idx].mean():.1f}%")
    for k, (tr, va) in enumerate(folds):
        log(f"  Fold {k + 1}: train to {dates[tr[-1]].date()} ({len(tr)}), validate {dates[va[0]].date()} to "
            f"{dates[va[-1]].date()} ({len(va)})")


def train_all_feature_sets(data, fs_cols, daily_cols, y, n_dev, folds, test_idx, settings, tracker, t_start):
    """Fits the baseline, LSTM and Transformer on every feature set, in the legacy order.

    The order matters for exact reproduction: the LSTM's and Transformer's setting draws
    share one random generator, and scikit-learn's SAGA solver reads NumPy's global
    random state, which every network fit reseeds. The matched-input Transformer draws
    its settings from a generator of its own, so adding it leaves every other result
    unchanged.
    """
    rng = np.random.default_rng(settings.seed)
    rng_matched = np.random.default_rng([settings.seed, 1])
    np.random.seed(settings.seed)
    run_lstm = settings.run_lstm and HAVE_TORCH
    run_tf = settings.run_transformer and HAVE_TORCH
    run_matched = settings.run_matched_transformer and HAVE_TORCH
    y_test = y[test_idx]
    records, preds, seed_preds, params = [], {}, {}, {}
    for mid in settings.feature_sets:
        X, Xd, desc, short = feature_set_inputs(data, fs_cols, daily_cols, mid)
        log(f"\n=== Model {mid}: {desc} ({short}): {X.shape[1]} summary features, {Xd.shape[1]} daily channel(s) "
            f"[{time.time() - t_start:.0f}s elapsed] ===")
        rec = dict(model=mid, description=desc, short=short)
        learners = [("Baseline", lambda: run_baseline(X, y, folds, n_dev, test_idx, settings))]
        if run_lstm:
            learners.append(("LSTM", lambda: run_nn("LSTM", X, Xd, y, folds, n_dev, test_idx, settings, rng)))
        if run_tf:
            learners.append(("Transformer",
                             lambda: run_nn("Transformer", X, Xd, y, folds, n_dev, test_idx, settings, rng)))
        if run_matched:
            learners.append(("Transformer-matched", lambda: run_nn("Transformer-matched", X, Xd, y, folds, n_dev,
                                                                   test_idx, settings, rng_matched)))
        for name, fit in learners:
            with tracker.stage(f"Model {mid}: {name if name != 'Baseline' else 'baseline'}"):
                out = fit()
            scores = summarise_learner(out, y_test)
            rec.update({f"{name}_{k}": v for k, v in scores.items()})
            preds[(mid, name)] = out["p_test"]
            seed_preds[(mid, name)] = out["p_test_seeds"]
            params[(mid, name)] = out["params"]
            tracker.add_cost(mid, name, len(test_idx), out["cost"])
            log(f"   {name:<12} [{out['cost']['total_seconds']:.0f}s] dev AUC {out['dev_auc']:.3f} ± "
                f"{out['dev_auc_sd']:.3f} | test AUC {scores['test_auc']:.3f} (seeds "
                f"{scores['test_auc_seed_mean']:.3f} ± {scores['test_auc_seed_sd']:.3f}) | test acc "
                f"{pct(scores['test_acc'])} | {out['params']}")
        records.append(rec)
    return records, preds, seed_preds, params


def run_analysis(pred, pred_seeds, price, hp, fs_cols, daily_cols, settings, tracker):
    """Calibration, backtest, random-signal check and architecture figures from saved predictions."""
    model_ids, learners = model_columns(pred)
    out = settings.output_dir
    log(f"\nAnalysis: {len(pred)} test days ({pred.index[0].date()} to {pred.index[-1].date()})")
    with tracker.stage("Calibration"):
        cal = calibration_table(pred, model_ids, learners)
        cal.to_csv(os.path.join(out, "calibration.csv"), index=False)
        print_calibration(cal, pred["y"].values)
        plot_calibration(pred, model_ids, learners, settings.arch_model_id, out)
    with tracker.stage("Backtest, bootstrap and random-signal check"):
        bt = run_backtest(pred, pred_seeds, price, model_ids, learners, settings.preset["n_random"], settings)
        print_backtest(bt, settings)
        write_backtest(bt, out)
    with tracker.stage("Backtest figures"):
        plot_backtest(bt["table"], bt["curves"], bt["random_draws"], model_ids, learners, out)
    if hp is not None and {"LSTM", "Transformer"} <= set(learners):
        with tracker.stage("Architecture figures"):
            mid = settings.arch_model_id if settings.arch_model_id in model_ids else model_ids[-1]
            plot_architectures(hp, mid, fs_cols, daily_cols, settings, out)
    else:
        log("Architecture figures skipped: they need results from both the LSTM and the Transformer.")
    return bt["table"]


def main(settings: ExperimentSettings | None = None) -> None:
    """Trains and evaluates every model, then runs the analysis and the cost report."""
    settings = settings or make_settings()
    t_start = time.time()
    tracker = CostTracker()
    os.makedirs(settings.output_dir, exist_ok=True)
    if (settings.run_lstm or settings.run_transformer or settings.run_matched_transformer) and not HAVE_TORCH:
        log("PyTorch is not installed: running the logistic baseline only (pip install torch).")
    if HAVE_TORCH:
        log(f"PyTorch {torch.__version__} on {DEVICE}")
    log(f"Run mode: {settings.run_mode} {settings.preset};  volume features: {settings.volume_feature}")
    log(f"Baseline excludes constant predictors: {settings.baseline_exclude_constant};  "
        f"matched-input Transformer: {settings.run_matched_transformer}")
    log("Logistic regression and scalers: " + (f"scikit-learn {sklearn.__version__}"
                                               if sklearn_in_use(settings.use_sklearn)
                                               else "built-in NumPy versions (scikit-learn not used)"))

    with tracker.stage("Load prices"):
        prices = load_prices(settings)
    write_run_info(settings)
    with tracker.stage("Build features and labels"):
        data, fs_cols, daily_cols = build_dataset(prices, window_weeks=settings.window_weeks,
                                                  days_per_week=settings.days_per_week, horizon=settings.horizon,
                                                  volume_feature=settings.volume_feature)
    y = data["y"].values.astype(float)
    n_dev, folds, test_idx = make_splits(len(data), settings.preset["n_folds"], test_frac=settings.test_frac,
                                         dev_frac=settings.dev_frac, purge_gap=settings.purge_gap)
    print_dataset_summary(prices, data, y, n_dev, folds, test_idx)
    y_dev_majority = np.mean([y[va].mean() for _, va in folds])

    records, preds, seed_preds, params = train_all_feature_sets(
        data, fs_cols, daily_cols, y, n_dev, folds, test_idx, settings, tracker, t_start)

    res_df = pd.DataFrame(records).set_index("model")
    models = [m for m in LEARNERS if f"{m}_test_auc" in res_df]
    y_test = y[test_idx]
    with tracker.stage("Bootstrap AUC intervals"):
        ci, boot_vals = auc_intervals(res_df, preds, models, y_test, horizon=settings.horizon,
                                      n_bootstrap=settings.n_bootstrap, seed=settings.seed)
    print_tables(res_df, ci, y_test, y_dev_majority, models)
    print_transformer_comparisons(res_df, boot_vals, models)
    paired_auc_differences(res_df, boot_vals, models).to_csv(
        os.path.join(settings.output_dir, "auc_differences.csv"), index=False)
    pred_df, seed_df, hp_df, seed_auc = write_result_tables(settings.output_dir, res_df, preds, seed_preds, params,
                                                            data.index[test_idx], y_test)
    with tracker.stage("Classification figures"):
        plot_classification(res_df, ci, preds, seed_auc, y_test, models, settings.output_dir)

    run_analysis(pred_df.set_index("date"), seed_df.set_index("date"), prices["price"], hp_df, fs_cols, daily_cols,
                 settings, tracker)
    cost = report_cost(tracker, time.time() - t_start, settings.output_dir)
    if cost is not None:
        plot_cost(cost, settings.output_dir)
    log(f"\nAll results and figures are in ./{settings.output_dir}  (total {time.time() - t_start:.0f}s)")


def analysis_only(settings: ExperimentSettings | None = None) -> None:
    """Re-runs calibration, backtest and figures from the saved predictions, without retraining."""
    settings = settings or make_settings()
    t_start = time.time()
    tracker = CostTracker()
    out = settings.output_dir
    os.makedirs(out, exist_ok=True)
    pred = pd.read_csv(os.path.join(out, "test_predictions.csv"), parse_dates=["date"]).set_index("date")
    seeds_path = os.path.join(out, "test_predictions_by_seed.csv")
    pred_seeds = pd.read_csv(seeds_path, parse_dates=["date"]).set_index("date") if os.path.exists(seeds_path) else None
    hp_path = os.path.join(out, "chosen_hyperparameters.csv")
    hp = pd.read_csv(hp_path) if os.path.exists(hp_path) else None
    prices, _, fs_cols, daily_cols = load_dataset(settings)
    run_analysis(pred.sort_index(), pred_seeds, prices["price"], hp, fs_cols, daily_cols, settings, tracker)
    tracker.stages.append(dict(stage="Total (analysis only)", seconds=round(time.time() - t_start, 3)))
    pd.DataFrame(tracker.stages).to_csv(os.path.join(out, "stage_timings_analysis_only.csv"), index=False)


if __name__ == "__main__":
    if ANALYSIS_ONLY:
        analysis_only()
    else:
        main()
    plt.show()
