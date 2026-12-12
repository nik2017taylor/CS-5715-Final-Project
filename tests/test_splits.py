"""Chronological splitting: the test set comes last, folds expand forward, and purge gaps hold."""

import numpy as np
import pandas as pd
import pytest

from experiment_data import build_dataset, make_splits

HORIZON = 21


def splits(n, n_folds, purge_gap=HORIZON, test_frac=0.10, dev_frac=0.10):
    return make_splits(n, n_folds, test_frac=test_frac, dev_frac=dev_frac, purge_gap=purge_gap)


CASES = [(n, k) for n in [600, 2577, 9645, 12000] for k in [2, 3, 4, 5]]


@pytest.mark.parametrize("n,n_folds", CASES)
def test_test_set_is_the_final_block(n, n_folds):
    n_dev, folds, test_idx = splits(n, n_folds)
    assert len(test_idx) == int(round(0.10 * n))
    np.testing.assert_array_equal(test_idx, np.arange(n - len(test_idx), n))      # contiguous, ends at n - 1
    assert n_dev == test_idx[0] - HORIZON                                          # purge before the test set
    for tr, va in folds:
        assert tr.max() < n_dev and va.max() < n_dev                               # no fold touches test rows


@pytest.mark.parametrize("n,n_folds", CASES)
def test_folds_are_chronological_and_expanding(n, n_folds):
    n_dev, folds, _ = splits(n, n_folds)
    block = int(round(0.10 * n_dev))
    previous_train, previous_val_end = 0, -1
    for tr, va in folds:
        np.testing.assert_array_equal(tr, np.arange(len(tr)))                      # starts at row 0, no holes
        np.testing.assert_array_equal(va, np.arange(va[0], va[0] + block))         # one contiguous block
        assert tr.max() < va.min()                                                 # train strictly before validation
        assert va.min() > previous_val_end                                         # validation blocks move forward
        assert len(tr) > previous_train                                            # expanding window
        previous_train, previous_val_end = len(tr), va.max()
    assert folds[-1][1].max() == n_dev - 1                                         # last block ends at the dev end


@pytest.mark.parametrize("n,n_folds", CASES)
@pytest.mark.parametrize("purge_gap", [0, 5, HORIZON])
def test_purge_gap_between_training_and_evaluation(n, n_folds, purge_gap):
    n_dev, folds, test_idx = splits(n, n_folds, purge_gap=purge_gap)
    for tr, va in folds:
        assert va.min() - tr.max() - 1 == purge_gap
    assert test_idx.min() - (n_dev - 1) - 1 == purge_gap


@pytest.mark.parametrize("n,n_folds", CASES)
def test_training_labels_end_before_evaluation_starts(n, n_folds):
    """With the default purge, no training label's 21-day window reaches an evaluation row."""
    n_dev, folds, test_idx = splits(n, n_folds)
    for tr, va in folds:
        assert tr.max() + HORIZON < va.min()
    assert (n_dev - 1) + HORIZON < test_idx.min()


def test_dataset_rows_are_strictly_chronological(synthetic_prices):
    data, _, _ = build_dataset(synthetic_prices, window_weeks=[1, 2, 3] + [4 * k for k in range(1, 21)],
                               days_per_week=5, horizon=HORIZON, volume_feature="relative")
    assert data.index.is_monotonic_increasing and data.index.is_unique
    n_dev, folds, test_idx = splits(len(data), 3)
    dates = data.index
    assert dates[n_dev - 1] < dates[test_idx[0]]
    for tr, va in folds:
        assert dates[tr[-1]] < dates[va[0]]


def test_unsorted_input_is_sorted_by_date(synthetic_prices):
    """Prices read from a shuffled CSV are put back in date order before any feature is built."""
    from experiment_data import standardise_price_frame
    shuffled = synthetic_prices.sample(frac=1.0, random_state=0).reset_index().rename(columns={"index": "Date"})
    restored = standardise_price_frame(shuffled)
    pd.testing.assert_index_equal(restored.index, synthetic_prices.index.normalize(), check_names=False)
