"""Render evaluation figures from prepared forecasts, metrics, and model settings."""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_curve

COLORS = {"Buy & hold": "#8a8a8a", "Baseline": "#257de0", "LSTM": "#f47230",
          "Transformer": "#00b894"}
FILLS = {"LSTM": "#fde3d5", "Transformer": "#d4f3ec", "io": "#efefef"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def apply_figure_style() -> None:
    """Set the shared Matplotlib style for these figures."""
    plt.rcParams.update({
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "text.color": INK, "font.size": 10,
    })


def style_metric_axis(axis) -> None:
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def grouped_bar_centers(group_centers: np.ndarray, series_index: int,
                        series_count: int, spacing: float) -> np.ndarray:
    """Center a learner's bars within each feature-set group."""
    group_offset = series_index - (series_count - 1) / 2
    return group_centers + group_offset * spacing


def plot_auc_panel(axis, results, intervals, learners, group_centers, bar_spacing):
    model_ids = list(results.index)
    bar_width = bar_spacing * 0.9
    learner_count = len(learners)
    for learner_number, learner in enumerate(learners):
        bar_centers = grouped_bar_centers(group_centers, learner_number, learner_count, bar_spacing)
        aucs = results[f"{learner}_test_auc"].values
        lower_bounds = np.array([intervals[(model_id, learner)][0] for model_id in model_ids])
        upper_bounds = np.array([intervals[(model_id, learner)][1] for model_id in model_ids])
        chance_auc = 0.5
        auc_above_chance = aucs - chance_auc
        interval_errors = [aucs - lower_bounds, upper_bounds - aucs]
        axis.bar(bar_centers, auc_above_chance, bar_width, bottom=chance_auc,
               color=COLORS[learner], label=learner, edgecolor="white", linewidth=1)
        axis.errorbar(bar_centers, aucs, yerr=interval_errors,
                    fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
    displayed_intervals = [intervals[(model_id, learner)] for model_id in model_ids for learner in learners]
    lowest_bound = min(lower for lower, _ in displayed_intervals)
    highest_bound = max(upper for _, upper in displayed_intervals)
    lower_limit = min(lowest_bound, 0.45) - 0.03
    upper_limit = max(highest_bound, 0.55) + 0.06
    axis.set_ylim(lower_limit, upper_limit)
    axis.axhline(0.5, color=INK_2, lw=1, ls="--")
    axis.text(len(model_ids) - 0.5, 0.503, "coin flip", ha="right", va="bottom", color=INK_2, fontsize=9)
    feature_set_labels = [f"{model_id}\n{results.loc[model_id, 'short']}" for model_id in model_ids]
    axis.set_xticks(group_centers, feature_set_labels, fontsize=8)
    axis.set_ylabel("Test AUC")
    axis.set_title("Test AUC by feature set (95% block-bootstrap CI)", loc="left")
    axis.legend(frameon=False, ncol=len(learners), loc="upper left", bbox_to_anchor=(0, 1))


def plot_accuracy_panel(axis, results, test_labels, learners, group_centers, bar_spacing):
    model_ids = list(results.index)
    bar_width = bar_spacing * 0.9
    learner_count = len(learners)
    for learner_number, learner in enumerate(learners):
        bar_centers = grouped_bar_centers(group_centers, learner_number, learner_count, bar_spacing)
        accuracy_percent = 100 * results[f"{learner}_test_acc"].values
        axis.bar(bar_centers, accuracy_percent, bar_width, color=COLORS[learner], label=learner, edgecolor="white", linewidth=1)
    always_up_accuracy = 100 * float(np.mean(test_labels))
    axis.axhline(always_up_accuracy, color=INK_2, lw=1, ls="--")
    benchmark_label = f"always 'Up' = {always_up_accuracy:.1f}%"
    axis.text(
        len(model_ids) - 0.5, always_up_accuracy + 0.3, benchmark_label,
        ha="right", va="bottom", color=INK_2, fontsize=9,
    )
    lower_limit = min(40, 100 * min(results[f"{learner}_test_acc"].min() for learner in learners) - 5)
    upper_limit = max(75, always_up_accuracy + 8)
    axis.set_ylim(lower_limit, upper_limit)
    feature_set_labels = [f"{model_id}\n{results.loc[model_id, 'short']}" for model_id in model_ids]
    axis.set_xticks(group_centers, feature_set_labels, fontsize=8)
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Test accuracy by feature set", loc="left")
    axis.legend(frameon=False, ncol=len(learners), loc="upper left")


def save_test_roc(results, predictions, test_labels, learners, output_dir: str) -> None:
    model_ids = list(results.index)
    model_id = 7 if 7 in model_ids else model_ids[-1]
    figure, axis = plt.subplots(figsize=(5.2, 5))
    for learner in learners:
        false_positive_rates, true_positive_rates, _ = roc_curve(test_labels, predictions[(model_id, learner)])
        axis.plot(false_positive_rates, true_positive_rates, color=COLORS[learner], lw=2,
                label=f"{learner} (AUC {results.loc[model_id, f'{learner}_test_auc']:.3f})")
    axis.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"Test ROC, model {model_id} ({results.loc[model_id, 'description']})", loc="left")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(color=GRID, lw=0.8)
    for s in ["top", "right"]:
        axis.spines[s].set_visible(False)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, f"roc_model_{model_id}.png"), dpi=150)


def make_figures(results, intervals, predictions, test_labels, output_dir: str) -> None:
    """Save the test metric panels and ROC plot, then display the figures."""
    learners = [
        learner for learner in ("Baseline", "LSTM", "Transformer")
        if f"{learner}_test_auc" in results
    ]
    apply_figure_style()
    figure, (auc_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(14, 4.8))
    group_centers = np.arange(len(results.index))
    bar_spacing = 0.8 / len(learners)
    plot_auc_panel(auc_axis, results, intervals, learners, group_centers, bar_spacing)
    plot_accuracy_panel(accuracy_axis, results, test_labels, learners, group_centers, bar_spacing)

    for axis in (auc_axis, accuracy_axis):
        style_metric_axis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "test_auc_and_accuracy.png"), dpi=150)
    save_test_roc(results, predictions, test_labels, learners, output_dir)
    plt.show()


def plot_backtest(table, curves, benchmark_curve, model_ids, learners, output_dir: str) -> None:
    """Save the equity and Sharpe figures for the selected strategies."""
    apply_figure_style()
    displayed_learners = [learner for learner in learners if learner != "Baseline"] or learners
    save_equity_curves(curves, benchmark_curve, model_ids, displayed_learners, output_dir)
    save_sharpe_comparison(table, model_ids, displayed_learners, output_dir)


def save_equity_curves(curves, benchmark_curve, model_ids, learners, output_dir: str) -> None:
    model_count = len(model_ids)
    columns = 4
    rows = int(np.ceil(model_count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(15, 3.4 * rows), sharex=True, sharey=True)
    axes = axes.ravel()
    for axis, model_id in zip(axes, model_ids):
        draw_equity_panel(axis, model_id, learners, curves, benchmark_curve)
        axis.xaxis.set_major_locator(mdates.YearLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for axis in axes[model_count:]:
        axis.axis("off")
    for axis in axes[::columns]:
        axis.set_ylabel("Value of $1")

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
    figure.suptitle(
        "Growth of $1 on the test period: long when bullish, cash otherwise",
        x=0.01, ha="left", fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(os.path.join(output_dir, "backtest_equity_curves.png"), dpi=150)


def draw_equity_panel(axis, model_id, learners, curves, benchmark_curve) -> None:
    axis.plot(benchmark_curve.index, benchmark_curve.values, color=COLORS["Buy & hold"],
              lw=1.5, label="Buy & hold")
    for learner in learners:
        equity_curve = curves[(model_id, learner)]
        axis.plot(equity_curve.index, equity_curve.values, color=COLORS[learner], lw=1.5, label=learner)
    axis.set_title(f"Model {model_id}", loc="left", fontsize=10)
    style_metric_axis(axis)


def save_sharpe_comparison(table, model_ids, learners, output_dir: str) -> None:
    sharpe_column = "Sharpe (rf=0)"
    sharpe_by_strategy = table.set_index(["model", "learner"])[sharpe_column]
    benchmark_sharpe = table.loc[table["learner"] == "Buy & hold", sharpe_column].iloc[0]
    benchmark_label = f"Buy & hold ({benchmark_sharpe:.2f})"
    group_centers = np.arange(len(model_ids))
    learner_count = len(learners)
    bar_spacing = 0.8 / learner_count
    bar_width = bar_spacing * 0.9
    model_labels = [f"Model {model_id}" for model_id in model_ids]

    figure, axis = plt.subplots(figsize=(9, 4))
    for learner_index, learner in enumerate(learners):
        bar_centers = grouped_bar_centers(group_centers, learner_index, learner_count, bar_spacing)
        sharpe_ratios = [sharpe_by_strategy.loc[(model_id, learner)] for model_id in model_ids]
        axis.bar(bar_centers, sharpe_ratios, bar_width, color=COLORS[learner], label=learner,
                 edgecolor="white", linewidth=1)

    axis.axhline(benchmark_sharpe, color=INK_2, ls="--", lw=1, label=benchmark_label)
    axis.set_xticks(group_centers, model_labels)
    axis.set_ylabel("Sharpe ratio (annualised)")
    axis.set_title("Risk-adjusted return of each strategy", loc="left")
    axis.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=learner_count + 1)
    style_metric_axis(axis)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "backtest_sharpe.png"), dpi=150)


def box(ax, x, y, w, h, text, fill, edge=INK_2, size=9.5, bold=False):
    """! @brief Adds a labeled box to an architecture diagram.

    @param ax Matplotlib axis to modify.
    @param x Horizontal coordinate of the box center.
    @param y Vertical coordinate of the box center.
    @param w Box width.
    @param h Box height.
    @param text Label to draw.
    @param fill Box fill color.
    @param edge Box border color.
    @param size Label font size.
    @param bold Whether to use a bold label.
    """
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, **kw):
    """! @brief Adds an arrow to an architecture diagram.

    @param ax Matplotlib axis to modify.
    @param x0 Start horizontal coordinate.
    @param y0 Start height.
    @param x1 End horizontal coordinate.
    @param y1 End height.
    @param kw Additional arrow styling options.
    """
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 color=INK_2, lw=1.2, **kw))


def save_architecture_comparison(
    model_id, feature_count, lstm_config, transformer_config,
    lstm_counts, transformer_counts, lstm_total, transformer_total, output_dir: str,
) -> None:
    figure, (lstm_axis, transformer_axis) = plt.subplots(1, 2, figsize=(14, 8.5))
    for axis in (lstm_axis, transformer_axis):
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 12)
        axis.axis("off")

    draw_lstm_architecture(lstm_axis, feature_count, lstm_config, lstm_counts, lstm_total)
    draw_transformer_architecture(
        transformer_axis, feature_count, transformer_config, transformer_counts, transformer_total,
    )
    title = f"Chosen architectures for model {model_id} ({feature_count} input features)"
    figure.suptitle(title, x=0.01, ha="left", fontsize=13)
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    figure.savefig(os.path.join(output_dir, "architecture_comparison.png"), dpi=150)


def draw_lstm_architecture(axis, feature_count, config, parameter_counts, total_parameters) -> None:
    axis.set_title(f"LSTM (paper)  -  {total_parameters:,} parameters", loc="left", fontsize=12)
    box_width = 6.4
    input_height, memory_height, dropout_height, score_height, forecast_height = (
        1.0, 3.6, 6.6, 8.6, 10.6,
    )
    box(axis, 4.2, input_height, box_width, 1.3,
        f"Input: today's {feature_count} features\n(1 time step, standardised)", FILLS["io"])
    box(axis, 4.2, memory_height, box_width, 2.4,
        f"LSTM layer, {config['hidden']} hidden units\n"
        "forget / update / output gates + cell state\n"
        f"{parameter_counts['LSTM layer']:,} parameters", FILLS["LSTM"], bold=False)
    box(axis, 4.2, dropout_height, box_width, 1.0, f"Dropout  p = {float(config['dropout']):.1f}", FILLS["LSTM"])
    box(axis, 4.2, score_height, box_width, 1.0, f"Dense(1) + sigmoid   ({parameter_counts['Dense(1)']:,} parameters)",
        FILLS["LSTM"])
    box(axis, 4.2, forecast_height, box_width, 1.0, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    layer_connections = [(input_height, memory_height, 0.65, 1.2), (memory_height, dropout_height, 1.2, 0.5),
                         (dropout_height, score_height, 0.5, 0.5), (score_height, forecast_height, 0.5, 0.5)]
    for source_height, target_height, source_padding, target_padding in layer_connections:
        arrow_start = source_height + source_padding
        arrow_end = target_height - target_padding
        arrow(axis, 4.2, arrow_start, 4.2, arrow_end)
    axis.add_patch(FancyArrowPatch((7.4, memory_height + 0.6), (7.4, memory_height - 0.6),
                                  connectionstyle="arc3,rad=-1.6", arrowstyle="-|>",
                                  mutation_scale=12, color=COLORS["LSTM"], lw=1.6))
    axis.text(8.85, memory_height, "state (h, c)\ncarried to\ntomorrow", fontsize=8.5, color=INK_2,
             va="center")
    axis.text(0.2, -0.6, f"Stateful: memory runs through the whole history.\n"
             f"Trained {config.get('epochs', '?')} epoch(s), gradients truncated every "
             f"{config.get('tbptt', 21)} days.", fontsize=8.5, color=INK_2, va="bottom")


def draw_transformer_architecture(axis, feature_count, config, parameter_counts, total_parameters) -> None:
    axis.set_title(f"Transformer (extension)  -  {total_parameters:,} parameters", loc="left", fontsize=12)
    embedding_width = config["d_model"]
    window_length = config["seq_len"]
    attention_heads = config["n_heads"]
    encoder_layers = config["n_layers"]
    feed_forward_width = 2 * embedding_width
    input_parameters = parameter_counts["Input projection"] + parameter_counts["Positional embedding"]
    box(axis, 5, 0.8, 7.6, 1.1, f"Input: last {window_length} days x {feature_count} features (one window)", FILLS["io"])
    box(axis, 5, 2.35, 7.6, 1.2, f"Linear {feature_count} -> {embedding_width}  +  learned position embedding ({window_length} x {embedding_width})\n"
        f"{input_parameters:,} parameters", FILLS["Transformer"])
    axis.add_patch(FancyBboxPatch((0.9, 3.4), 8.2, 4.35, boxstyle="round,pad=0.02,rounding_size=0.12",
                                 fc="white", ec=COLORS["Transformer"], lw=1.6, ls="--"))
    axis.text(1.05, 7.55, f"Encoder layer  x {encoder_layers}   ({parameter_counts[f'{encoder_layers} encoder layer(s)']:,} parameters)",
             fontsize=9, color=INK, va="top")
    box(axis, 5, 4.3, 6.6, 1.0, f"LayerNorm -> Multi-head self-attention ({attention_heads} heads)\n"
        "every day looks at every other day in the window", FILLS["Transformer"], size=9)
    box(axis, 5, 6.1, 6.6, 1.0, f"LayerNorm -> Feed-forward {embedding_width} -> {feed_forward_width} -> {embedding_width}", FILLS["Transformer"],
        size=9)
    axis.text(8.45, 5.2, "+ residual\nconnections", fontsize=8, color=INK_2, ha="center", va="center")
    box(axis, 5, 8.6, 7.6, 1.0, "LayerNorm, then pool: [most recent day, mean over window]",
        FILLS["Transformer"])
    box(axis, 5, 9.95, 7.6, 0.9, f"Dropout {float(config['dropout']):.1f}  +  Dense(1) + sigmoid",
        FILLS["Transformer"])
    box(axis, 5, 11.2, 7.6, 0.9, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for source_height, target_height in [(1.35, 1.75), (2.95, 3.8), (4.8, 5.6), (7.75, 8.1), (9.1, 9.5), (10.4, 10.75)]:
        arrow(axis, 5, source_height, 5, target_height)
    axis.text(0.2, -0.6, f"Not stateful: each prediction sees only its {window_length}-day window.\n"
             f"Trained {config.get('epochs', '?')} epoch(s) on shuffled windows, AdamW.",
             fontsize=8.5, color=INK_2, va="bottom")


def save_model_timelines(window_length: int, output_dir: str) -> None:
    """Draw the history each model can access when predicting."""
    figure, (lstm_axis, transformer_axis) = plt.subplots(2, 1, figsize=(12, 5.2))
    # Cap the visible days so the attention arrows stay legible.
    visible_days = min(int(window_length), 20)
    day_positions = np.arange(visible_days)
    for axis in (lstm_axis, transformer_axis):
        axis.set_xlim(-0.8, visible_days - 0.2)
        axis.axis("off")
    draw_lstm_timeline(lstm_axis, day_positions, visible_days)
    draw_transformer_timeline(transformer_axis, day_positions, window_length, visible_days)
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "how_models_read_time.png"), dpi=150)


def draw_lstm_timeline(lstm_axis, day_positions: np.ndarray, visible_days: int) -> None:
    lstm_axis.set_ylim(-1, 1.6)
    lstm_axis.set_title("LSTM: reads one day at a time; everything older survives only through its "
                 "memory state", loc="left", fontsize=10.5)
    for day_index in day_positions:
        lstm_axis.add_patch(FancyBboxPatch((day_index - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02",
                                    fc=FILLS["LSTM"], ec=COLORS["LSTM"], lw=1.2))
        if day_index < visible_days - 1:
            arrow(lstm_axis, day_index + 0.37, 0, day_index + 0.63, 0)
    lstm_axis.text(-0.75, 0.75, "... since 1980", fontsize=9, color=INK_2)
    lstm_axis.text(visible_days - 1, 0.75, "today", ha="center", fontsize=9, color=INK_2)
    lstm_axis.text(visible_days / 2 - 0.5, -0.85, f"day t-{visible_days - 1}  ->  ...  ->  day t", ha="center",
            fontsize=9, color=INK_2)


def draw_transformer_timeline(transformer_axis, day_positions: np.ndarray,
                              window_length: int, visible_days: int) -> None:
    transformer_axis.set_ylim(-1, 2.6)
    transformer_axis.set_title(f"Transformer: looks at all {window_length} days of the window at once and learns "
                 "which ones matter (attention)", loc="left", fontsize=10.5)
    for day_index in day_positions:
        transformer_axis.add_patch(FancyBboxPatch((day_index - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02",
                                    fc=FILLS["Transformer"], ec=COLORS["Transformer"], lw=1.2))
    for day_index in day_positions[:-1]:
        transformer_axis.add_patch(FancyArrowPatch((visible_days - 1, 0.4), (day_index, 0.4), connectionstyle="arc3,rad=0.12",
                                     arrowstyle="-", color=COLORS["Transformer"],
                                     lw=0.6 + 1.4 * (day_index / visible_days), alpha=0.8))
    transformer_axis.text(visible_days - 1, -0.85, "today", ha="center", fontsize=9, color=INK_2)
    transformer_axis.text(-0.75, -0.85, (f"window start (day t-{window_length - 1})" if visible_days == window_length else
                           f"... window continues back to day t-{window_length - 1}"), fontsize=9, color=INK_2)
