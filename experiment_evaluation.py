"""Score forecasts, estimate uncertainty, and report experiment results."""

import os
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auc_score(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Computes ROC AUC using probability ranks.

    Args:
        labels: Binary evaluation labels.
        probabilities: Predicted probabilities aligned to the labels.

    Returns:
        ROC AUC, or NaN when the labels contain only one class.
    """
    labels = np.asarray(labels)
    positive_count = labels.sum()
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return np.nan
    ranks = rankdata(probabilities)
    return (ranks[labels == 1].sum() - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count)


def acc_score(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Computes classification accuracy at a probability threshold of 0.5.

    Args:
        labels: Binary evaluation labels.
        probabilities: Predicted probabilities aligned to the labels.

    Returns:
        The fraction of labels correctly classified.
    """
    predicted_up = np.asarray(probabilities) >= 0.5
    actual_up = np.asarray(labels) == 1
    return float(np.mean(predicted_up == actual_up))


def metric(labels, probabilities, name):
    """Dispatches to the requested classification metric.

    Args:
        labels: Binary evaluation labels.
        probabilities: Predicted probabilities aligned to the labels.
        name: Metric name used to select the scoring rule.

    Returns:
        ROC AUC for 'auc', otherwise accuracy.
    """
    return auc_score(labels, probabilities) if name == "auc" else acc_score(labels, probabilities)


def block_bootstrap_indices(
    observation_count: int, block_length: int, replicate_count: int, rng: np.random.Generator,
) -> np.ndarray:
    """Draws moving-block resamples to retain local dependence.

    Args:
        observation_count: Number of observations.
        block_length: Number of consecutive observations in each block.
        replicate_count: Number of bootstrap replicates.
        rng: Random generator advanced by sampling.

    Returns:
        An array with one row of sampled indices per replicate.
    """
    blocks_per_replicate = int(np.ceil(observation_count / block_length))
    block_starts = rng.integers(0, observation_count - block_length + 1, size=(replicate_count, blocks_per_replicate))
    offsets = np.arange(block_length)
    block_indices = block_starts[:, :, None] + offsets
    resamples = block_indices.reshape(replicate_count, -1)
    return resamples[:, :observation_count]


def format_percentage(proportion: float | None) -> str:
    """Format a proportion as a fixed-width percentage for the console."""
    if proportion is None:
        return "   n/a"
    if np.isnan(proportion):
        return "   n/a"
    return f"{100 * proportion:6.2f}%"


def print_tables(res_df, ci, y_test, y_dev_majority, *, paper_table, block_length: int, log) -> None:
    """Prints the current evaluation and the paper's reference results.

    Args:
        res_df: Results table indexed by feature combination.
        ci: Confidence intervals keyed by model ID and learner.
        y_test: Binary labels for held-out forecasts.
        y_dev_majority: Mean always-Up accuracy across validation folds.
    """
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
            line += f"{format_percentage(r[f'{m}_dev_acc']) + ' / ' + format_percentage(r[f'{m}_test_acc']):>28}"
        for m in models:
            lo, hi = ci[(mid, m)]
            line += f"{r[f'{m}_test_auc']:>7.3f} [{lo:.2f},{hi:.2f}]"
        log(line)
    validation_always_up = format_percentage(y_dev_majority)
    test_always_up = format_percentage(float(np.mean(y_test)))
    log(f"\nAlways-'Up' accuracy: dev {validation_always_up} / test {test_always_up} "
        "(any accuracy near this is no better than always predicting Up)")
    log(f"AUC brackets: 95% moving-block bootstrap ({block_length}-day blocks) confidence interval on the test set.")

    log("\n" + "-" * 100)
    log("PAPER'S TABLE 1 (for comparison)")
    log("-" * 100)
    log(f"{'Model':<6}{'Dev/Test Acc LSTM':>24}{'Dev/Test Acc Baseline':>26}"
        f"{'AUC LSTM':>12}{'AUC Baseline':>14}")
    for mid in res_df.index:
        lstm_dev, lstm_test, baseline_dev, baseline_test, lstm_auc, baseline_auc = paper_table[mid]
        lstm_accuracy = f"{lstm_dev:.2f}% / {lstm_test:.2f}%"
        baseline_accuracy = f"{baseline_dev:.2f}% / {baseline_test:.2f}%"
        log(f"{mid:<6}{lstm_accuracy:>24}{baseline_accuracy:>26}{lstm_auc:>12.2f}{baseline_auc:>14.2f}")


def print_dataset_summary(
    prices: pd.DataFrame,
    dataset: pd.DataFrame,
    feature_columns: Mapping[int, list[str]],
    labels: np.ndarray,
    development_end: int,
    folds: list[tuple[np.ndarray, np.ndarray]],
    test_indices: np.ndarray,
    *, horizon: int, window_warmup_days: int, feature_names: Mapping[int, str], log,
) -> None:
    """Print data coverage, feature counts, and split boundaries."""
    dates = dataset.index
    raw_count = len(prices)
    raw_start, raw_end = prices.index[0].date(), prices.index[-1].date()
    usable_count = len(dataset)
    feature_count = sum(len(columns) for columns in feature_columns.values())
    feature_breakdown = ", ".join(
        f"{len(columns)} {feature_names[family].lower()}"
        for family, columns in feature_columns.items()
    )
    development_start_date = dates[0].date()
    development_end_date = dates[development_end - 1].date()
    development_up_share = 100 * labels[:development_end].mean()
    test_count = len(test_indices)
    test_start_date = dates[test_indices[0]].date()
    test_end_date = dates[test_indices[-1]].date()
    test_up_share = 100 * labels[test_indices].mean()

    log(f"\nRaw rows: {raw_count}  ({raw_start} to {raw_end})")
    log(f"Usable rows after {window_warmup_days}-day feature warm-up and {horizon}-day label horizon: {usable_count}")
    log(f"Features: {feature_count} ({feature_breakdown})")
    log(f"Development rows: {development_end} ({development_start_date} to {development_end_date}), "
        f"Up share {development_up_share:.1f}%   [paper: 62%]")
    log(f"Test rows: {test_count} ({test_start_date} to {test_end_date}), "
        f"Up share {test_up_share:.1f}%   [paper: 64%]")
    for fold_number, (training_indices, validation_indices) in enumerate(folds, start=1):
        training_start = dates[training_indices[0]].date()
        training_end = dates[training_indices[-1]].date()
        training_count = len(training_indices)
        validation_start = dates[validation_indices[0]].date()
        validation_end = dates[validation_indices[-1]].date()
        validation_count = len(validation_indices)
        log(f"  Fold {fold_number}: train {training_start} to {training_end} ({training_count}), "
            f"validate {validation_start} to {validation_end} ({validation_count})")


def estimate_auc_intervals(
    labels: np.ndarray,
    predictions: Mapping[tuple[int, str], np.ndarray],
    resamples: np.ndarray,
) -> tuple[dict[tuple[int, str], tuple[float, float]], dict[tuple[int, str], np.ndarray]]:
    """Computes bootstrap ROC AUC intervals from supplied resamples.

    Args:
        labels: Binary labels aligned to the observations.
        predictions: Forecast arrays keyed by model ID and learner.
        resamples: Bootstrap row indices shared across models.

    Returns:
        Interval bounds and replicate scores keyed by model ID and learner. Bounds are NaN when all replicate scores are undefined.

    Notes:
        Use the same resamples for every learner to preserve paired comparisons.
    """
    intervals = {}
    bootstrap_aucs = {}
    for model_key, probabilities in predictions.items():
        scores = np.array([
            auc_score(labels[indices], probabilities[indices]) for indices in resamples
        ])
        bootstrap_aucs[model_key] = scores
        defined_scores = scores[~np.isnan(scores)]
        if defined_scores.size:
            lower, upper = np.percentile(defined_scores, [2.5, 97.5])
            intervals[model_key] = float(lower), float(upper)
        else:
            intervals[model_key] = np.nan, np.nan
    return intervals, bootstrap_aucs


def with_auc_intervals(
    results: pd.DataFrame,
    learners: Iterable[str],
    intervals: Mapping[tuple[int, str], tuple[float, float]],
) -> pd.DataFrame:
    """Adds interval columns to a copy of the results table.

    Args:
        results: Results table indexed by model ID.
        learners: Learner names to include.
        intervals: Lower and upper AUC bounds keyed by model ID and learner.

    Returns:
        A new results table with lower and upper AUC bounds.
    """
    annotated_results = results.copy()
    for model_id in results.index:
        for learner in learners:
            lower, upper = intervals[(model_id, learner)]
            annotated_results.loc[model_id, f"{learner}_auc_ci_low"] = lower
            annotated_results.loc[model_id, f"{learner}_auc_ci_high"] = upper
    return annotated_results


def paired_auc_comparison(
    candidate_auc: float,
    reference_auc: float,
    candidate_resamples: np.ndarray,
    reference_resamples: np.ndarray,
) -> tuple[float, float, float, float] | None:
    """Return the AUC difference, interval bounds, and positive share in percent.

    Returns None when no resample has a defined AUC for both models.
    """
    paired_differences = candidate_resamples - reference_resamples
    defined_differences = paired_differences[~np.isnan(paired_differences)]
    if not defined_differences.size:
        return None

    observed_difference = candidate_auc - reference_auc
    lower_bound, upper_bound = np.percentile(defined_differences, [2.5, 97.5])
    positive_share = 100 * np.mean(defined_differences > 0)
    return observed_difference, lower_bound, upper_bound, positive_share


def print_transformer_comparisons(
    results: pd.DataFrame,
    learners: list[str],
    bootstrap_aucs: Mapping[tuple[int, str], np.ndarray],
    *, log,
) -> None:
    """Print the paired bootstrap comparisons for Transformer test AUC."""
    if "Transformer" not in learners:
        return

    comparison_lines = []
    reference_learners = [learner for learner in learners if learner != "Transformer"]
    for reference in reference_learners:
        for model_id in results.index:
            transformer_auc = results.loc[model_id, "Transformer_test_auc"]
            reference_auc = results.loc[model_id, f"{reference}_test_auc"]
            transformer_resamples = bootstrap_aucs[(model_id, "Transformer")]
            reference_resamples = bootstrap_aucs[(model_id, reference)]
            comparison = paired_auc_comparison(
                transformer_auc, reference_auc, transformer_resamples, reference_resamples,
            )
            label = f"  Model {model_id} vs {reference:<9}:"
            if comparison is None:
                comparison_lines.append(f"{label} no defined paired bootstrap AUC differences")
                continue

            observed_difference, lower_bound, upper_bound, positive_share = comparison
            comparison_lines.append(
                f"{label} {observed_difference:+.3f}  95% CI "
                f"[{lower_bound:+.3f}, {upper_bound:+.3f}]  share of resamples > 0: {positive_share:.0f}%"
            )

    log("\n" + "-" * 100)
    log("TRANSFORMER vs OTHER MODELS: test AUC difference, paired block bootstrap")
    log("-" * 100)
    for line in comparison_lines:
        log(line)
    log("  A difference whose interval includes 0 is not a reliable improvement.")


def write_result_tables(
    results: pd.DataFrame,
    predictions: Mapping[tuple[int, str], np.ndarray],
    parameters: Mapping[tuple[int, str], dict],
    test_dates: pd.DatetimeIndex,
    test_labels: np.ndarray,
    *, output_dir: str,
) -> None:
    """Write the metrics, dated probabilities, and selected settings as CSVs."""
    prediction_table = pd.DataFrame({"date": test_dates, "y": test_labels})
    for (model_id, learner), probabilities in predictions.items():
        prediction_table[f"model{model_id}_{learner}"] = probabilities

    parameter_rows = [
        dict(model=model_id, learner=learner, **settings)
        for (model_id, learner), settings in parameters.items()
    ]
    parameter_table = pd.DataFrame(parameter_rows)

    results.to_csv(os.path.join(output_dir, "results_table.csv"))
    prediction_table.to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False)
    parameter_table.to_csv(os.path.join(output_dir, "chosen_hyperparameters.csv"), index=False)
