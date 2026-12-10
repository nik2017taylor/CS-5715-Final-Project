"""Fit the logistic baseline and coordinate shared neural model tuning."""

import re
import time
from itertools import product

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from experiment_evaluation import acc_score, auc_score

from torch_runtime import DEVICE, HAVE_TORCH, torch


_SK_VER = tuple(int(x) for x in re.findall(r"\d+", sklearn.__version__)[:2])


def make_logreg(C, l1_ratio):
    """Creates the penalized logistic regression estimator.

    Args:
        C: Inverse regularization strength.
        l1_ratio: Fraction of the penalty assigned to L1 regularization.

    Returns:
        An unfitted logistic regression estimator.
    """
    kw = dict(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=2000, tol=1e-3)
    if _SK_VER < (1, 8):                 # older scikit-learn needs the penalty argument
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def make_scaler(name):
    """Creates the requested feature scaler.

    Args:
        name: Scaler name. 'standard' selects standardization.

    Returns:
        An unfitted standard or min-max scaler.
    """
    return StandardScaler() if name == "standard" else MinMaxScaler()


def run_baseline(
    features: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    development_end: int,
    test_indices: np.ndarray,
    *,
    scaler_choices: list[str],
    inverse_penalties: list[float],
    l1_ratios: list[float],
    selection_metric: str,
) -> dict:
    """Tunes the logistic baseline on validation folds and refits on development data.

    Args:
        features: Feature matrix in chronological row order.
        labels: Binary labels, including the development and test periods when applicable.
        folds: Pairs of training and validation row indices.
        development_end: Exclusive end of the development set.
        test_indices: Held-out test row indices.

    Returns:
        Validation metrics, test probabilities, and the chosen parameters.

    Notes:
        The final fit uses the selected scaling and regularization on development rows.
    """
    validation_results = []
    for scaler, C, l1_ratio in product(scaler_choices, inverse_penalties, l1_ratios):
        fold_accuracies, fold_aucs = [], []
        for training_indices, validation_indices in folds:
            training_features = features[training_indices]
            training_labels = labels[training_indices]
            validation_features = features[validation_indices]
            validation_labels = labels[validation_indices]
            fitted_scaler = make_scaler(scaler).fit(training_features)
            scaled_training_features = fitted_scaler.transform(training_features)
            scaled_validation_features = fitted_scaler.transform(validation_features)
            estimator = make_logreg(C, l1_ratio).fit(scaled_training_features, training_labels)
            validation_probabilities = estimator.predict_proba(scaled_validation_features)[:, 1]
            fold_accuracies.append(acc_score(validation_labels, validation_probabilities))
            fold_aucs.append(auc_score(validation_labels, validation_probabilities))
        validation_results.append(dict(scaler=scaler, C=C, l1_ratio=l1_ratio,
                         dev_acc=np.mean(fold_accuracies), dev_auc=np.nanmean(fold_aucs)))
    trial_table = pd.DataFrame(validation_results)
    selection_column = "dev_auc" if selection_metric == "auc" else "dev_acc"
    best_trial = trial_table.sort_values([selection_column, "dev_acc"], ascending=False).iloc[0]
    development_indices = np.arange(development_end)
    fitted_scaler = make_scaler(best_trial["scaler"]).fit(features[development_indices])
    estimator = make_logreg(best_trial["C"], best_trial["l1_ratio"]).fit(fitted_scaler.transform(features[development_indices]), labels[development_indices])
    p_test = estimator.predict_proba(fitted_scaler.transform(features[test_indices]))[:, 1]
    params = dict(scaler=best_trial["scaler"], C=float(best_trial["C"]), l1_ratio=float(best_trial["l1_ratio"]))
    return dict(dev_acc=best_trial["dev_acc"], dev_auc=best_trial["dev_auc"], p_test=p_test, params=params)


if HAVE_TORCH:
    from experiment_lstm import StatefulLSTM, train_lstm
    from experiment_transformer import TransformerClassifier, train_transformer

    def sample_configs(space, n, rng):
        """Samples configurations without replacement from a Cartesian parameter grid.

        Args:
            space: Mapping from parameter names to candidate values.
            n: Maximum number of configurations to sample.
            rng: Random generator advanced by sampling.

        Returns:
            The sampled configurations in draw order.
        """
        grid = [dict(zip(space, vals)) for vals in product(*space.values())]
        idx = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
        return [grid[i] for i in idx]

    def scale_on(X, fit_idx):
        """Fits a scaler on selected rows and applies it to every row.

        Args:
            X: Feature matrix in chronological row order.
            fit_idx: Rows used to estimate scaling statistics.

        Returns:
            The standardized feature matrix as float32.
        """
        sc = StandardScaler().fit(X[fit_idx])      # paper: standardisation worked best
        return sc.transform(X).astype(np.float32)

    def score_validation_folds(train_model, configuration, features, labels, folds, max_epochs, *, base_seed):
        """Scores each epoch across chronological validation folds.

        Args:
            train_model: Training callable that returns predictions by epoch and evaluation set.
            configuration: Candidate model settings.
            features: Features in chronological row order.
            labels: Binary labels aligned to the observations.
            folds: Pairs of training and validation row indices.
            max_epochs: Maximum number of epochs evaluated per trial.

        Returns:
            Mean accuracy and mean ROC AUC arrays indexed by epoch.
        """
        fold_accuracies = np.full((max_epochs, len(folds)), np.nan)
        fold_aucs = np.full_like(fold_accuracies, np.nan)

        for fold_number, (training_indices, validation_indices) in enumerate(folds):
            scaled_features = scale_on(features, training_indices)
            validation_labels = labels[validation_indices]
            fold_seed = base_seed + 101 * fold_number
            validation_history = train_model(
                scaled_features, labels, training_indices, [validation_indices],
                configuration, max_epochs, seed=fold_seed,
            )
            for epoch, (probabilities,) in enumerate(validation_history):
                fold_accuracies[epoch, fold_number] = acc_score(validation_labels, probabilities)
                fold_aucs[epoch, fold_number] = auc_score(validation_labels, probabilities)

        return np.nanmean(fold_accuracies, axis=1), np.nanmean(fold_aucs, axis=1)

    def select_neural_configuration(kind, train_model, configurations, features, labels,
                                    folds, max_epochs, trial_count, *, selection_metric, base_seed, log):
        """Selects a configuration and stopping epoch from smoothed validation scores.

        Args:
            kind: Name of the neural learner.
            train_model: Training callable that returns predictions by epoch and evaluation set.
            configurations: Candidate settings to evaluate in order.
            features: Features in chronological row order.
            labels: Binary labels aligned to the observations.
            folds: Pairs of training and validation row indices.
            max_epochs: Maximum number of epochs evaluated per trial.
            trial_count: Requested trial count shown in the progress log.

        Returns:
            The winning configuration, epoch count, and validation metrics.
        """
        best_trial = None
        for trial_number, configuration in enumerate(configurations, start=1):
            trial_start = time.time()
            mean_accuracy, mean_auc = score_validation_folds(
                train_model, configuration, features, labels, folds, max_epochs, base_seed=base_seed,
            )
            validation_scores = mean_auc if selection_metric == "auc" else mean_accuracy
            # Reduce the influence of a single noisy validation epoch on selection.
            smoothed_scores = pd.Series(validation_scores).rolling(3, center=True, min_periods=1).mean()
            best_epoch = int(np.nanargmax(smoothed_scores.values))
            epoch_count = best_epoch + 1
            trial_score = smoothed_scores.iloc[best_epoch]
            validation_accuracy = mean_accuracy[best_epoch]
            validation_auc = mean_auc[best_epoch]

            trial_elapsed_seconds = time.time() - trial_start
            log(f"      {kind} trial {trial_number}/{trial_count} {configuration} -> best epoch {epoch_count}: "
                f"dev acc {validation_accuracy:.3f}, dev AUC {validation_auc:.3f} "
                f"({trial_elapsed_seconds:.0f}s)")
            if best_trial is None or trial_score > best_trial["score"]:
                best_trial = dict(
                    score=trial_score, configuration=configuration, epochs=epoch_count,
                    dev_acc=validation_accuracy, dev_auc=validation_auc,
                )
        return best_trial

    def run_nn(
        kind, X, y, folds, n_dev, test_idx, n_trials, max_epochs, n_seeds, rng,
        *, search_space, selection_metric, base_seed, log,
    ):
        """Tunes and refits a neural model across the configured seeds.

        Args:
            kind: Name of the neural learner.
            X: Feature matrix in chronological row order.
            y: Binary labels, including the development and test periods when applicable.
            folds: Pairs of training and validation row indices.
            n_dev: Exclusive end of development rows.
            test_idx: Held-out test row indices.
            n_trials: Number of candidate configurations to sample.
            max_epochs: Maximum number of epochs evaluated per trial.
            n_seeds: Number of final model fits to average.
            rng: Random generator advanced by sampling.

        Returns:
            Validation metrics, averaged test probabilities, and the chosen parameters.
        """
        if kind == "LSTM":
            train_model = train_lstm
        else:
            train_model = train_transformer

        configurations = sample_configs(search_space, n_trials, rng)
        best_trial = select_neural_configuration(
            kind, train_model, configurations, X, y, folds, max_epochs, n_trials,
            selection_metric=selection_metric, base_seed=base_seed, log=log,
        )
        configuration = best_trial["configuration"]
        epoch_count = best_trial["epochs"]
        development_indices = np.arange(n_dev)
        scaled_features = scale_on(X, development_indices)

        test_probabilities_by_seed = []
        for seed_number in range(n_seeds):
            seed = base_seed + 7 * seed_number
            (final_epoch_predictions,) = train_model(
                scaled_features, y, development_indices, [test_idx],
                configuration, epoch_count, seed=seed, record_every_epoch=False,
            )
            (test_probabilities,) = final_epoch_predictions
            test_probabilities_by_seed.append(test_probabilities)

        return dict(
            dev_acc=best_trial["dev_acc"],
            dev_auc=best_trial["dev_auc"],
            p_test=np.mean(test_probabilities_by_seed, axis=0),
            params=dict(configuration, epochs=epoch_count),
        )
