"""Shared settings, constants and console logging for the v2 experiment.

The values here reproduce ``legacy/stock_lstm_transformer_v2.py``, the script that
produced the presentation's results. ``run_experiment.py`` builds an
``ExperimentSettings`` from the constants at its top and passes it to every module,
so each function receives its settings explicitly instead of reading globals.
"""

from dataclasses import dataclass, field


# "quick" checks that everything works; "standard" is the main run; "full" is slow.
MODE_PRESETS = {
    "quick":    dict(n_folds=3, lstm_trials=2, lstm_epochs=8,  tf_trials=3,  tf_epochs=15, n_seeds=3,
                     n_random=500),
    "standard": dict(n_folds=4, lstm_trials=3, lstm_epochs=15, tf_trials=4,  tf_epochs=20, n_seeds=5,
                     n_random=2000),
    "full":     dict(n_folds=5, lstm_trials=8, lstm_epochs=30, tf_trials=12, tf_epochs=40, n_seeds=10,
                     n_random=5000),
}

FEATURE_SET_NAMES = {1: "Volatility", 2: "Return", 3: "Volume"}
FEATURE_SET_SHORT = {1: "Volat.", 2: "Ret.", 3: "Volume"}
# The paper's seven models: which feature families each one uses.
MODEL_DEFS = {1: [1], 2: [2], 3: [3], 4: [1, 2], 5: [1, 3], 6: [2, 3], 7: [1, 2, 3]}
LEARNERS = ["Baseline", "LSTM", "Transformer", "Transformer-matched"]
# "Transformer-matched" is the input ablation: the same Transformer, but its tokens are the
# LSTM's inputs (the summary features, one token per day) and it has no context token.

# The paper's Table 1, for side-by-side comparison.
# model: (LSTM dev acc, LSTM test acc, base dev acc, base test acc, LSTM AUC, base AUC)
PAPER_TABLE = {
    1: (61.02, 64.38, 54.48, 65.01, 0.52, 0.52), 2: (55.62, 65.01, 55.44, 66.07, 0.52, 0.54),
    3: (56.49, 65.12, 55.21, 63.95, 0.54, 0.48), 4: (54.42, 63.32, 52.06, 60.04, 0.52, 0.54),
    5: (59.34, 65.96, 55.52, 59.09, 0.46, 0.53), 6: (49.56, 63.85, 54.19, 65.54, 0.55, 0.55),
    7: (53.13, 65.54, 52.28, 66.17, 0.53, 0.50),
}


def _window_weeks():
    return [1, 2, 3] + [4 * k for k in range(1, 21)]          # 23 look-back windows


@dataclass
class ExperimentSettings:
    """Every setting of one run. Defaults reproduce the legacy v2 script."""

    # ---- data
    ticker: str = "^GSPC"
    start_date: str = "1980-01-01"
    end_date: str | None = "2019-12-01"          # exclusive; None = up to today
    data_dir: str = "data"
    output_dir: str = "results_modular"
    local_csv: str | None = None                 # optional CSV with Date, Close (or Adj Close), Volume
    use_synthetic_data: bool = False             # random-walk prices, pipeline checks only

    # ---- features, labels and splits
    horizon: int = 21                            # label: sign of the return over the next 21 sessions
    days_per_week: int = 5
    window_weeks: list = field(default_factory=_window_weeks)
    volume_feature: str = "relative"             # "relative" or "raw" (the paper's original)
    test_frac: float = 0.10                      # last 10% of rows = test set, used once
    dev_frac: float = 0.10                       # size of each walk-forward validation block
    purge_gap: int = 21                          # rows dropped between training and evaluation data

    # ---- model selection
    select_metric: str = "auc"                   # "auc" or "acc"
    select_std_penalty: float = 0.5              # choose by mean - 0.5 x spread across folds
    feature_sets: list = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7])
    run_lstm: bool = True
    run_transformer: bool = True
    # Method fixes (December 2026). Set both to False to reproduce the presentation's run.
    baseline_exclude_constant: bool = True       # never select a baseline that predicts a constant
    run_matched_transformer: bool = True         # input ablation: Transformer on the LSTM's inputs
    seed: int = 42
    n_bootstrap: int = 1000                      # bootstrap replicates for the AUC intervals
    run_mode: str = "quick"
    mode_presets: dict = field(default_factory=lambda: {k: dict(v) for k, v in MODE_PRESETS.items()})

    # ---- Transformer training
    tf_train_stride: int = 5                     # train on every 5th day per epoch (random offset)
    label_smoothing: float = 0.1                 # as in Vaswani et al. (2017)
    warmup_epochs: int = 1                       # linear warmup, then inverse-square-root decay
    ckpt_average: int = 3                        # average the weights of the last 3 epochs
    use_context_token: bool = True               # add one token built from the summary features

    # ---- search spaces
    logreg_scalers: list = field(default_factory=lambda: ["standard", "minmax"])
    logreg_c: list = field(default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0])
    logreg_l1_ratio: list = field(default_factory=lambda: [0.0, 0.5, 1.0])     # Ridge, Elastic Net, Lasso
    lstm_space: dict = field(default_factory=lambda: dict(
        hidden=[8, 16, 32, 64], dropout=[0.0, 0.2, 0.4], lr=[1e-3, 3e-3], tbptt=[21]))
    tf_space: dict = field(default_factory=lambda: dict(
        seq_len=[20, 60], d_model=[16, 32], n_heads=[2, 4], n_layers=[1], dropout=[0.1, 0.3],
        lr=[1e-3, 3e-3], weight_decay=[0.01, 0.05], batch_size=[64]))

    # ---- analysis and backtest
    use_sklearn: bool = True                     # False forces the built-in NumPy versions
    threshold_mode: str = "rolling_median"       # or "fixed"
    fixed_threshold: float = 0.5
    lookback: int = 252                          # days of past predictions for the rolling median
    min_history: int = 21                        # before this many past predictions, stay invested
    cost_bps: float = 2.0                        # main cost per switch, basis points
    cost_levels: list = field(default_factory=lambda: [5.0, 10.0])
    trend_ma_days: int = 210                     # trend rule: ~10-month moving average
    backtest_bootstrap: int = 2000
    arch_model_id: int = 7                       # which feature-set model's architectures to draw

    @property
    def preset(self) -> dict:
        """The fold, trial, epoch, seed and random-signal counts of the chosen run mode."""
        return self.mode_presets[self.run_mode]


def log(message: str = "") -> None:
    """Prints a line to the console immediately (Spyder buffers output otherwise)."""
    print(message, flush=True)
