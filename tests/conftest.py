"""Shared fixtures: the legacy v2 script as a module, small synthetic prices, tiny settings."""

import importlib.util
import os
import sys

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiment_config import ExperimentSettings          # noqa: E402
from experiment_data import make_synthetic_prices         # noqa: E402

LEGACY_PATH = os.path.join(ROOT, "legacy", "stock_lstm_transformer_v2.py")

# A small run that still exercises every code path: 2 folds, 1 setting per network,
# 2 epochs, 2 seeds. Used for both scripts in the end-to-end comparison.
TINY_PRESET = dict(n_folds=2, lstm_trials=1, lstm_epochs=2, tf_trials=1, tf_epochs=2, n_seeds=2, n_random=50)
SYNTHETIC_DAYS = 3000


def load_legacy():
    """Imports a fresh copy of the legacy script; its settings are module globals the tests may change."""
    spec = importlib.util.spec_from_file_location("legacy_v2", LEGACY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def legacy():
    return load_legacy()


@pytest.fixture(scope="session")
def synthetic_prices():
    return make_synthetic_prices(n_days=SYNTHETIC_DAYS, seed=0)


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory, synthetic_prices):
    path = tmp_path_factory.mktemp("prices") / "synthetic_prices.csv"
    synthetic_prices.to_csv(path, index_label="Date")
    return str(path)


def tiny_settings(**overrides) -> ExperimentSettings:
    s = ExperimentSettings(**overrides)
    s.mode_presets["tiny"] = dict(TINY_PRESET)
    s.run_mode = "tiny"
    return s


@pytest.fixture
def settings():
    """Settings of the presentation's run (method fixes off), for comparisons with the legacy script."""
    return tiny_settings(baseline_exclude_constant=False, run_matched_transformer=False)


@pytest.fixture
def fixed_settings():
    """Current defaults: the baseline excludes constant predictors and the matched Transformer runs."""
    return tiny_settings()
