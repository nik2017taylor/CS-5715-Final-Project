# -*- coding: utf-8 -*-
"""! @file analyze_results.py
@brief Backtest saved forecasts and visualize model architectures.
analyze_results.py
==================

Companion to replicate_lstm_vs_transformer.py. Run it AFTER that script, from the
same folder (F5 in Spyder). It does not retrain anything; it reads

    results/test_predictions.csv        (daily test-set probabilities of "Up")
    results/chosen_hyperparameters.csv  (architecture chosen for each model)
    data/<ticker>_<start>_<end>.csv     (cached S&P 500 prices)

and produces

  1. A trading backtest on the test period: each model's probability is turned into
     a long / flat (cash) position in the S&P 500, compared with buy-and-hold.
     -> results/backtest_metrics.csv, results/backtest_equity_curves.png,
        results/backtest_sharpe.png
  2. Architecture diagrams of the LSTM and the Transformer that were actually chosen,
     with parameter counts, and a schematic of how each one reads the past.
     -> results/architecture_comparison.png, results/how_models_read_time.png

How the trading rule works (no look-ahead)
------------------------------------------
At the close of day t the model gives p_t = P(next 21 days are Up). The position for
day t+1 is 1 (fully invested) if p_t is above a threshold, otherwise 0 (cash).
The default threshold is the median of the model's own previous 252 predictions,
i.e. "invest when the model is more bullish than it usually is". This matters because
most models here output p > 0.5 on every day, so a fixed 0.5 cut-off just reproduces
buy-and-hold. Switch THRESHOLD_MODE to "fixed" to use 0.5 instead.
"""

# =============================================================================
# SETTINGS
# =============================================================================
RESULTS_DIR = "results"
PRICE_CSV = None             # None = newest CSV in ./data written by the main script
THRESHOLD_MODE = "rolling_median"   # "rolling_median" or "fixed"
FIXED_THRESHOLD = 0.5
LOOKBACK = 252               # days of past predictions used for the rolling median
MIN_HISTORY = 21             # before this many past predictions exist, stay invested
COST_BPS = 2.0               # trading cost per switch in/out of the market, basis points
N_BOOTSTRAP = 2000
BLOCK = 21                   # block length for the bootstrap (trading days)
ARCH_MODEL_ID = 7            # which feature-set model's chosen architectures to draw
SEED = 0

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiment_plots import plot_backtest, save_architecture_comparison, save_model_timelines

FEATURE_COUNTS = {1: 23, 2: 23, 3: 23, 4: 46, 5: 46, 6: 46, 7: 69}

# =============================================================================
# 1. LOAD
# =============================================================================
def load_inputs():
    """! @brief Reads saved predictions, historical prices, and optional hyperparameters.

    @return The predictions, price series, and hyperparameter table or None.
    @note Uses the configured price CSV or the most recently modified CSV in the data directory.
    """
    pred = pd.read_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), parse_dates=["date"])
    pred = pred.set_index("date").sort_index()
    path = PRICE_CSV
    if path is None:
        files = sorted(glob.glob(os.path.join("data", "*.csv")), key=os.path.getmtime)
        if not files:
            raise FileNotFoundError("No price CSV in ./data - set PRICE_CSV.")
        path = files[-1]
    px = pd.read_csv(path)
    date_col = [c for c in px.columns if c.lower() == "date"][0]
    px[date_col] = pd.to_datetime(px[date_col])
    px = px.set_index(date_col).sort_index()
    price = px["price"] if "price" in px else px.get("Adj Close", px.get("Close"))
    hp_path = os.path.join(RESULTS_DIR, "chosen_hyperparameters.csv")
    hp = pd.read_csv(hp_path) if os.path.exists(hp_path) else None
    print(f"Predictions: {len(pred)} test days ({pred.index[0].date()} to {pred.index[-1].date()})")
    print(f"Prices: {path}")
    return pred, price.astype(float), hp


# =============================================================================
# 2. BACKTEST
# =============================================================================
def rolling_probability_threshold(probabilities: pd.Series, lookback: int, min_history: int) -> pd.Series:
    """! @brief Computes the rolling median of forecasts made before each date.

    @param probabilities Forecast probabilities indexed by date.
    @param lookback Maximum number of previous forecasts in the rolling window.
    @param min_history Minimum number of previous forecasts required to compute a threshold.
    @return A threshold series with missing values until enough history is available.
    """
    return probabilities.shift(1).rolling(lookback, min_periods=min_history).median()


def positions_from_probs(probabilities: pd.Series, threshold: pd.Series) -> pd.Series:
    """! @brief Converts forecasts and thresholds into next-session portfolio positions.

    @param probabilities Forecast probabilities indexed by date.
    @param threshold Date-aligned decision thresholds.
    @return A series with 1.0 for invested and 0.0 for cash. Missing thresholds default to invested.
    """

    # Holding on ties keeps constant forecasts comparable to buy-and-hold.
    positions = (probabilities >= threshold).astype(float)
    positions[threshold.isna()] = 1.0
    return positions


def strategy_returns(
    positions: pd.Series, next_day_returns: pd.Series, *, cost_bps: float, initial_position: float,
) -> tuple[pd.Series, pd.Series]:
    """! @brief Computes net strategy returns after charging for position switches.

    @param positions Date-aligned long-or-cash positions.
    @param next_day_returns Returns from the forecast close to the following close.
    @param cost_bps Cost per unit of position change in basis points.
    @param initial_position Position held immediately before the first forecast.
    @return The net return series and the size of the position switch on each date.
    @note Inputs must be date-aligned and contain at least one position.
    """
    initial_switch = abs(positions.iloc[0] - initial_position)
    trades = positions.diff().abs().fillna(initial_switch)
    gross_returns = positions * next_day_returns
    switching_costs = trades * cost_bps / 1e4
    return gross_returns - switching_costs, trades


def metrics(r, pos=None, trades=None):
    """! @brief Summarizes return, volatility, Sharpe ratio, and drawdown.

    @param r Daily returns.
    @param pos Optional daily positions used to summarize exposure.
    @param trades Daily position changes used to count trades.
    @return A dictionary of performance metrics, with exposure and trade count if supplied.
    """
    daily_returns = r.dropna()
    equity_curve = (1 + daily_returns).cumprod()
    final_equity = equity_curve.iloc[-1]
    years = len(daily_returns) / 252
    daily_volatility = daily_returns.std()
    annualization_factor = np.sqrt(252)
    drawdowns = equity_curve / equity_curve.cummax() - 1
    sharpe_ratio = np.nan
    if daily_volatility > 0:
        sharpe_ratio = daily_returns.mean() / daily_volatility * annualization_factor

    summary = {
        "Total return": final_equity - 1,
        "CAGR": final_equity ** (1 / years) - 1,
        "Ann. volatility": daily_volatility * annualization_factor,
        "Sharpe (rf=0)": sharpe_ratio,
        "Max drawdown": drawdowns.min(),
    }
    if pos is not None:
        summary["Time invested"] = pos.mean()
        summary["Trades"] = int(trades.sum())
    return summary


def block_bootstrap_mean_diff(d, n_boot, block, rng):
    """! @brief Resamples contiguous daily differences to estimate annualized mean-return uncertainty.

    @param d Daily return differences.
    @param n_boot Number of bootstrap replicates.
    @param block Number of consecutive observations in each block.
    @param rng Random generator advanced by sampling.
    @return The 95 percent interval and the fraction of resampled annualized means above zero.
    """
    d = np.asarray(d)
    n = len(d)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1) * 252
    return np.percentile(means, [2.5, 97.5]), np.mean(means > 0)


def print_backtest_summary(table, strategy_return_series, benchmark_returns, model_ids):
    """! @brief Prints backtest metrics and return-difference intervals.

    @param table Backtest metrics by model and learner.
    @param strategy_return_series Daily strategy returns keyed by model ID and learner.
    @param benchmark_returns Daily buy-and-hold returns.
    @param model_ids Feature combinations to evaluate or plot.
    """
    print("\n" + "=" * 92)
    print(f"BACKTEST ON THE TEST PERIOD  (long/flat S&P 500, threshold = {THRESHOLD_MODE}, "
          f"cost {COST_BPS:g} bp per switch)")
    print("=" * 92)

    display_table = table.copy()
    percentage_columns = ["Total return", "CAGR", "Ann. volatility", "Max drawdown", "Time invested"]
    for column in percentage_columns:
        display_table[column] = display_table[column].map(
            lambda value: "" if pd.isna(value) else f"{100 * value:6.1f}%"
        )
    display_table["Sharpe (rf=0)"] = display_table["Sharpe (rf=0)"].map(lambda value: f"{value:5.2f}")
    print(display_table.to_string(index=False))

    print("\nAnnualised return difference, 95% block-bootstrap CI "
          "(an interval that contains 0 = no reliable difference)")
    rng = np.random.default_rng(SEED)
    comparisons = [("Transformer", "LSTM"), ("LSTM", "Buy & hold"), ("Transformer", "Buy & hold")]
    for model_id in model_ids:
        for learner, reference in comparisons:
            learner_returns = strategy_return_series.get((model_id, learner))
            reference_returns = (
                benchmark_returns if reference == "Buy & hold"
                else strategy_return_series.get((model_id, reference))
            )
            if learner_returns is None or reference_returns is None:
                continue
            daily_difference = (learner_returns - reference_returns).values
            interval, positive_share = block_bootstrap_mean_diff(daily_difference, N_BOOTSTRAP, BLOCK, rng)
            lower, upper = interval
            annual_difference = 252 * daily_difference.mean()
            print(f"  Model {model_id}  {learner:<11} - {reference:<11}: {annual_difference:+6.1%}  "
                  f"[{lower:+6.1%}, {upper:+6.1%}]  share > 0: {positive_share:4.0%}")


def run_backtest(pred, price):
    """! @brief Evaluates long-or-cash strategies and writes backtest metrics to CSV.

    @param pred Forecast table indexed by trading date.
    @param price Historical price series indexed by trading date.
    @return The metrics table, strategy equity curves, benchmark equity curve, model IDs, and learner names.
    @note Uses the configured threshold and switching cost. Trades are modeled at the forecast close.
    """
    daily_returns = price.pct_change()
    next_day_returns = daily_returns.shift(-1).reindex(pred.index)
    has_next_day_return = next_day_returns.notna()
    predictions = pred[has_next_day_return]
    benchmark_returns = next_day_returns[has_next_day_return]

    model_columns = [column for column in predictions if column.startswith("model")]
    available_learners = {column.split("_", 1)[1] for column in model_columns}
    learners = [learner for learner in ["Baseline", "LSTM", "Transformer"] if learner in available_learners]
    model_ids = sorted({int(column.split("_")[0][5:]) for column in model_columns})

    benchmark_positions = pd.Series(1.0, index=benchmark_returns.index)
    benchmark_trades = pd.Series(0.0, index=benchmark_returns.index)
    benchmark_metrics = metrics(benchmark_returns, benchmark_positions, benchmark_trades)
    rows = [dict(model="-", learner="Buy & hold", **benchmark_metrics)]
    equity_curves = {}
    strategy_return_series = {}

    for model_id in model_ids:
        for learner in learners:
            forecast_column = f"model{model_id}_{learner}"
            probabilities = predictions[forecast_column]
            if THRESHOLD_MODE == "fixed":
                threshold = pd.Series(FIXED_THRESHOLD, index=probabilities.index)
            else:
                threshold = rolling_probability_threshold(probabilities, LOOKBACK, MIN_HISTORY)
            positions = positions_from_probs(probabilities, threshold)
            returns, trades = strategy_returns(
                positions, benchmark_returns, cost_bps=COST_BPS, initial_position=1.0,
            )
            strategy_return_series[(model_id, learner)] = returns
            equity_curves[(model_id, learner)] = (1 + returns).cumprod()
            rows.append(dict(model=model_id, learner=learner, **metrics(returns, positions, trades)))

    table = pd.DataFrame(rows)
    print_backtest_summary(table, strategy_return_series, benchmark_returns, model_ids)
    table.to_csv(os.path.join(RESULTS_DIR, "backtest_metrics.csv"), index=False)
    benchmark_equity = (1 + benchmark_returns).cumprod()
    return table, equity_curves, benchmark_equity, model_ids, learners


def lstm_params(F, h):
    # PyTorch nn.LSTM: 4 gates x (input weights + recurrent weights + two bias vectors)
    """! @brief Counts trainable parameters in the LSTM classifier by layer.

    @param F Number of input features.
    @param h LSTM hidden width.
    @return The parameter counts by layer.
    """
    lstm = 4 * (F * h + h * h + 2 * h)
    return {"LSTM layer": lstm, "Dense(1)": h + 1}


def transformer_params(F, L, d, n_layers):
    """! @brief Counts trainable parameters in the Transformer classifier by component.

    @param F Number of input features.
    @param L Transformer sequence length.
    @param d Transformer embedding width.
    @param n_layers Number of encoder layers.
    @return The parameter counts by component.
    """
    per_layer = (3 * d * d + 3 * d) + (d * d + d)         # self-attention (Q,K,V + output)
    per_layer += (d * 2 * d + 2 * d) + (2 * d * d + d)    # feed-forward d -> 2d -> d
    per_layer += 4 * d                                     # two LayerNorms
    return {"Input projection": F * d + d, "Positional embedding": L * d,
            f"{n_layers} encoder layer(s)": n_layers * per_layer,
            "Final LayerNorm": 2 * d, "Dense(1)": 2 * d + 1}


def check_with_torch(F, lcfg, tcfg):
    """! @brief Checks calculated parameter counts against instantiated PyTorch models.

    @param F Number of input features.
    @param lcfg LSTM hyperparameters.
    @param tcfg Transformer hyperparameters.
    @return The LSTM and Transformer parameter counts, or None if the check cannot run.
    """
    try:
        from torch_runtime import HAVE_TORCH

        if not HAVE_TORCH:
            return None
        from experiment_lstm import StatefulLSTM
        from experiment_transformer import TransformerClassifier

        lm = StatefulLSTM(F, lcfg["hidden"], lcfg["dropout"])
        tm = TransformerClassifier(F, tcfg["seq_len"], tcfg["d_model"],
                                               tcfg["n_heads"], tcfg["n_layers"], tcfg["dropout"])
        return (sum(p.numel() for p in lm.parameters()), sum(p.numel() for p in tm.parameters()))
    except Exception:          # noqa: BLE001  (diagram still works without it)
        return None


def get_configs(hp, mid):
    """! @brief Looks up the architecture settings for a feature combination.

    @param hp Saved hyperparameter table, or None to use defaults.
    @param mid Feature combination ID.
    @return The LSTM and Transformer settings, falling back to defaults when a row is unavailable.
    """
    defaults_l = dict(hidden=64, dropout=0.0, lr=0.003, tbptt=21, epochs=2)
    defaults_t = dict(seq_len=20, d_model=32, n_heads=4, n_layers=2, dropout=0.1, epochs=10)
    if hp is None:
        return defaults_l, defaults_t
    def row(name, default):
        r = hp[(hp["model"] == mid) & (hp["learner"] == name)]
        if r.empty:
            return default
        r = r.iloc[0].dropna().to_dict()
        return {k: (int(v) if isinstance(v, float) and float(v).is_integer() and k != "dropout"
                    and k != "lr" else v) for k, v in r.items()}
    return row("LSTM", defaults_l), row("Transformer", defaults_t)


def plot_architectures(hyperparameters, model_id: int) -> None:
    """Prepare architecture settings and parameter counts for the figures."""
    feature_count = FEATURE_COUNTS[model_id]
    lstm_config, transformer_config = get_configs(hyperparameters, model_id)
    lstm_counts = lstm_params(feature_count, lstm_config["hidden"])
    transformer_counts = transformer_params(
        feature_count, transformer_config["seq_len"],
        transformer_config["d_model"], transformer_config["n_layers"],
    )
    lstm_total = sum(lstm_counts.values())
    transformer_total = sum(transformer_counts.values())
    verified_counts = check_with_torch(feature_count, lstm_config, transformer_config)
    if verified_counts is not None:
        verified_lstm, verified_transformer = verified_counts
        print(f"\nParameter counts checked against PyTorch: LSTM {verified_lstm:,} "
              f"(formula {lstm_total:,}), Transformer {verified_transformer:,} (formula {transformer_total:,})")
        lstm_total, transformer_total = verified_counts

    save_architecture_comparison(
        model_id, feature_count, lstm_config, transformer_config,
        lstm_counts, transformer_counts, lstm_total, transformer_total, RESULTS_DIR,
    )
    save_model_timelines(transformer_config["seq_len"], RESULTS_DIR)


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    pred, price, hp = load_inputs()
    table, curves, bh_curve, model_ids, learners = run_backtest(pred, price)
    plot_backtest(table, curves, bh_curve, model_ids, learners, RESULTS_DIR)
    plot_architectures(hp, ARCH_MODEL_ID)
    print(f"\nSaved backtest table and figures to ./{RESULTS_DIR}")
    plt.show()
