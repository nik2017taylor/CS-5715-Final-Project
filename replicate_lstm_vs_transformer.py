"""Run the configured S&P 500 forecasting experiment."""

import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import experiment_models as model_fitting
from experiment_data import build_dataset, load_prices, make_splits
from experiment_evaluation import (
    acc_score,
    auc_score,
    block_bootstrap_indices,
    estimate_auc_intervals,
    format_percentage,
    print_dataset_summary,
    print_tables,
    print_transformer_comparisons,
    with_auc_intervals,
    write_result_tables,
)
from experiment_plots import make_figures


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

FEATURE_SET_NAMES = {1: "Volatility", 2: "Return", 3: "Volume"}
FEATURE_SET_SHORT = {1: "Volat.", 2: "Ret.", 3: "Volume"}
MODEL_DEFS = {  # paper's 7 models: feature-set combinations
    1: [1], 2: [2], 3: [3], 4: [1, 2], 5: [1, 3], 6: [2, 3], 7: [1, 2, 3],
}


def log(msg=""):
    """Prints a status message and flushes the output stream.

    Args:
        msg: Message sent to standard output.
    """
    print(msg, flush=True)


def evaluate_feature_sets(data, feature_columns, labels, development_end, folds, test_indices, preset, run_lstm, run_transformer, rng, experiment_start):
    """Runs the enabled learners on each configured feature combination.

    Args:
        data: Labeled feature table indexed by trading date.
        feature_columns: Mapping from feature-set IDs to column names.
        labels: Binary labels, including the development and test periods when applicable.
        development_end: Exclusive end of development rows.
        folds: Pairs of training and validation row indices.
        test_indices: Held-learner_result test row indices.
        preset: Run settings for folds, trials, epochs, and final seeds.
        run_lstm: Whether to evaluate the LSTM.
        run_transformer: Whether to evaluate the Transformer.
        rng: Random generator advanced by sampling.
        experiment_start: Experiment start time used in progress logs.

    Returns:
        A results table, test probabilities, and selected parameters.
    """
    records, predictions, parameters = [], {}, {}
    test_labels = labels[test_indices]
    for model_id in FEATURE_SETS_TO_RUN:
        families = MODEL_DEFS[model_id]
        selected_columns = [column for family in families for column in feature_columns[family]]
        features = data[selected_columns].values.astype(np.float64)
        description = "Feature Set" + ("s " if len(families) > 1 else " ") + " + ".join(map(str, families))
        short = "+".join(FEATURE_SET_SHORT[family] for family in families)
        feature_count = features.shape[1]
        elapsed_seconds = time.time() - experiment_start
        log(f"\n=== Model {model_id}: {description} ({short}), {feature_count} features "
            f"[{elapsed_seconds:.0f}s elapsed] ===")
        record = dict(model=model_id, description=description, short=short)

        def record_learner_result(learner, learner_result):
            test_probabilities = learner_result["p_test"]
            chosen_parameters = learner_result["params"]
            test_accuracy_score = acc_score(test_labels, test_probabilities)
            test_auc = auc_score(test_labels, test_probabilities)

            record[f"{learner}_dev_acc"] = learner_result["dev_acc"]
            record[f"{learner}_dev_auc"] = learner_result["dev_auc"]
            record[f"{learner}_test_acc"] = test_accuracy_score
            record[f"{learner}_test_auc"] = test_auc
            predictions[(model_id, learner)] = test_probabilities
            parameters[(model_id, learner)] = chosen_parameters
            validation_accuracy = format_percentage(learner_result["dev_acc"])
            test_accuracy = format_percentage(test_accuracy_score)
            log(f"   {learner:<12} dev acc {validation_accuracy} | test acc "
                f"{test_accuracy} | test AUC {test_auc:.3f} | {chosen_parameters}")

        baseline = model_fitting.run_baseline(
            features, labels, folds, development_end, test_indices,
            scaler_choices=LOGREG_SCALERS, inverse_penalties=LOGREG_C,
            l1_ratios=LOGREG_L1_RATIO, selection_metric=SELECT_METRIC,
        )
        record_learner_result("Baseline", baseline)
        if run_lstm:
            record_learner_result("LSTM", model_fitting.run_nn(
                "LSTM", features, labels, folds, development_end, test_indices,
                preset["lstm_trials"], preset["lstm_epochs"], preset["final_seeds"], rng,
                search_space=LSTM_SPACE, selection_metric=SELECT_METRIC, base_seed=SEED, log=log,
            ))
        if run_transformer:
            record_learner_result("Transformer", model_fitting.run_nn(
                "Transformer", features, labels, folds, development_end, test_indices,
                preset["tf_trials"], preset["tf_epochs"], preset["final_seeds"], rng,
                search_space=TF_SPACE, selection_metric=SELECT_METRIC, base_seed=SEED, log=log,
            ))
        records.append(record)

    results = pd.DataFrame(records).set_index("model")
    return results, predictions, parameters


def main():
    """Runs the configured experiment, prints its results, and writes output artifacts.

    Returns:
        The results table with AUC intervals.
    """
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    t_start = time.time()
    preset = MODE_PRESETS[RUN_MODE]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    np.random.seed(SEED)

    run_lstm = RUN_LSTM and model_fitting.HAVE_TORCH
    run_tf = RUN_TRANSFORMER and model_fitting.HAVE_TORCH
    if (RUN_LSTM or RUN_TRANSFORMER) and not model_fitting.HAVE_TORCH:
        log("PyTorch is not installed: running the logistic baseline only "
            "(pip install torch for the LSTM and the Transformer).")
    if model_fitting.HAVE_TORCH:
        log(f"PyTorch {model_fitting.torch.__version__} on {model_fitting.DEVICE}")
    log(f"Run mode: {RUN_MODE} {preset}")

    prices = load_prices(
        ticker=TICKER, start_date=START_DATE, end_date=END_DATE, data_dir=DATA_DIR,
        local_csv=LOCAL_CSV, synthetic=USE_SYNTHETIC_DATA, log=log,
    )
    dataset, feature_columns = build_dataset(
        prices, window_weeks=WINDOW_WEEKS, days_per_week=DAYS_PER_WEEK, horizon=HORIZON,
    )
    labels = dataset["y"].values.astype(float)
    development_end, folds, test_indices = make_splits(
        len(dataset), preset["n_folds"], test_fraction=TEST_FRAC,
        validation_fraction=DEV_FRAC, purge_gap=PURGE_GAP,
    )
    print_dataset_summary(
        prices, dataset, feature_columns, labels, development_end, folds, test_indices,
        horizon=HORIZON, window_warmup_days=max(WINDOW_WEEKS) * DAYS_PER_WEEK,
        feature_names=FEATURE_SET_NAMES, log=log,
    )

    results, predictions, parameters = evaluate_feature_sets(
        dataset, feature_columns, labels, development_end, folds, test_indices,
        preset, run_lstm, run_tf, rng, t_start,
    )
    learners = [
        learner for learner in ("Baseline", "LSTM", "Transformer")
        if f"{learner}_test_auc" in results
    ]
    test_labels = labels[test_indices]
    always_up_validation_accuracy = np.mean([
        labels[validation_indices].mean() for _, validation_indices in folds
    ])
    # Shared resamples preserve the pairing when comparing model AUCs.
    bootstrap_rng = np.random.default_rng(SEED)
    resamples = block_bootstrap_indices(len(test_labels), HORIZON, N_BOOTSTRAP, bootstrap_rng)
    auc_intervals, bootstrap_aucs = estimate_auc_intervals(test_labels, predictions, resamples)
    results = with_auc_intervals(results, learners, auc_intervals)

    print_tables(
        results, auc_intervals, test_labels, always_up_validation_accuracy,
        paper_table=PAPER_TABLE, block_length=HORIZON, log=log,
    )
    print_transformer_comparisons(results, learners, bootstrap_aucs, log=log)
    write_result_tables(
        results, predictions, parameters, dataset.index[test_indices], test_labels, output_dir=OUTPUT_DIR,
    )
    elapsed_seconds = time.time() - t_start
    log(f"\nSaved results, predictions and figures to ./{OUTPUT_DIR}  "
        f"(total {elapsed_seconds:.0f}s)")
    make_figures(results, auc_intervals, predictions, test_labels, OUTPUT_DIR)
    return results


if __name__ == "__main__":
    results = main()
