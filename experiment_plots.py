"""Figures: classification results, calibration, backtest, architectures and computational cost."""

import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from experiment_compat import roc_curve
from experiment_config import LEARNERS, MODEL_DEFS
from torch_runtime import HAVE_TORCH

COLORS = {"Buy & hold": "#8a8a8a", "Trend rule": "#4d4d4d", "Baseline": "#257de0",
          "LSTM": "#f47230", "Transformer": "#00b894", "Transformer-matched": "#6c5ce7"}
FILLS = {"LSTM": "#fde3d5", "Transformer": "#d4f3ec", "io": "#efefef"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                     "ytick.color": INK_2, "text.color": INK, "font.size": 10})


def style(ax, grid_axis="y"):
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def plot_classification(res_df, ci, preds, seed_auc, y_test, models, output_dir):
    """Test AUC and accuracy by feature set, and the ROC curves of model 7."""
    ids = list(res_df.index)
    x = np.arange(len(ids))
    w = 0.8 / len(models)
    labels = [f"{i}\n{res_df.loc[i, 'short']}" for i in ids]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for k, m in enumerate(models):
        xs = x + (k - (len(models) - 1) / 2) * w
        vals = res_df[f"{m}_test_auc"].values
        lo = np.array([ci[(i, m)][0] for i in ids])
        hi = np.array([ci[(i, m)][1] for i in ids])
        ax.bar(xs, vals - 0.5, w * 0.9, bottom=0.5, color=COLORS[m], label=m, edgecolor="white", linewidth=1)
        ax.errorbar(xs, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
        for j, i in enumerate(ids):
            pts = seed_auc.get((i, m), [])
            if len(pts) > 1:
                ax.scatter(np.full(len(pts), xs[j]), pts, s=9, color=INK, zorder=3, linewidths=0)
    all_lo = min(ci[(i, m)][0] for i in ids for m in models)
    all_hi = max(ci[(i, m)][1] for i in ids for m in models)
    ax.set_ylim(min(all_lo, 0.45) - 0.03, max(all_hi, 0.55) + 0.06)
    ax.axhline(0.5, color=INK_2, lw=1, ls="--")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Test AUC")
    ax.set_title("Test AUC (bars: seed average; dots: single seeds; whiskers: 95% CI)", loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=len(models), loc="lower right", bbox_to_anchor=(1, 1))
    ax = axes[1]
    for k, m in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * w, 100 * res_df[f"{m}_test_acc"].values, w * 0.9,
               color=COLORS[m], label=m, edgecolor="white", linewidth=1)
    maj = 100 * float(np.mean(y_test))
    ax.axhline(maj, color=INK_2, lw=1, ls="--", label=f"Always 'Up' ({maj:.1f}%)")
    ax.set_ylim(min(40, 100 * min(res_df[f"{m}_test_acc"].min() for m in models) - 5), max(75, maj + 8))
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Test accuracy", loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=len(models) + 1, loc="lower right", bbox_to_anchor=(1, 1), fontsize=8)
    for a in axes:
        style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "test_auc_and_accuracy.png"), dpi=150)

    mid = 7 if 7 in ids else ids[-1]
    fig2, ax = plt.subplots(figsize=(5.2, 5))
    for m in models:
        fpr, tpr, _ = roc_curve(y_test, preds[(mid, m)])
        ax.plot(fpr, tpr, color=COLORS[m], lw=2, label=f"{m} (AUC {res_df.loc[mid, f'{m}_test_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Test ROC, model {mid} ({res_df.loc[mid, 'description']})", loc="left")
    ax.legend(frameon=False, loc="lower right")
    style(ax, grid_axis="both")
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, f"roc_model_{mid}.png"), dpi=150)


def plot_calibration(pred, model_ids, learners, arch_model_id, output_dir):
    """Reliability diagram of the networks on one feature set (bins with 10+ days)."""
    y = pred["y"].values
    mid = arch_model_id if arch_model_id in model_ids else model_ids[-1]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--", label="Perfect calibration")
    for m in [l for l in learners if l != "Baseline"]:
        p = pred[f"model{mid}_{m}"].values
        edges = np.linspace(0, 1, 11)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
            if sel.sum() >= 10:
                xs.append(p[sel].mean())
                ys.append(y[sel].mean())
        ax.plot(xs, ys, marker="o", ms=5, lw=2, color=COLORS[m], label=m)
    ax.set_xlabel("Predicted P(Up)")
    ax.set_ylabel("Observed share of Up")
    ax.set_title(f"Calibration, model {mid} (bins with 10+ days)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    style(ax, grid_axis="both")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "calibration.png"), dpi=150)


def plot_backtest(table, curves, rand_draws, model_ids, learners, output_dir):
    """Equity curves, Sharpe ratios, and the random-signal histogram of the best strategy."""
    show = [m for m in learners if m != "Baseline"] or learners
    n = len(model_ids)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.4 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, mid in zip(axes, model_ids):
        for key, ls in [("Buy & hold", "-"), ("Trend rule", "--")]:
            c = curves[key]
            ax.plot(c.index, c.values, color=COLORS[key], lw=1.3, ls=ls, label=key)
        for m in show:
            c = curves[(mid, m)]
            ax.plot(c.index, c.values, color=COLORS[m], lw=1.5, label=m)
        ax.set_title(f"Model {mid}", loc="left", fontsize=10)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        style(ax)
    for ax in axes[n:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
    fig.suptitle("Growth of $1 on the test period: long when bullish, cash otherwise", x=0.01, ha="left", fontsize=12)
    for ax in axes[::ncol]:
        ax.set_ylabel("Value of $1")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(output_dir, "backtest_equity_curves.png"), dpi=150)

    fig2, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(model_ids))
    w = 0.8 / len(show)
    has_seed = "seed_sharpe_sd" in table.columns
    for k, m in enumerate(show):
        sub = table[table.learner == m].set_index("model")
        vals = np.array([sub.loc[mid, "Sharpe (rf=0)"] for mid in model_ids])
        err = np.array([sub.loc[mid, "seed_sharpe_sd"] for mid in model_ids]) if has_seed else None
        ax.bar(x + (k - (len(show) - 1) / 2) * w, vals, w * 0.9, color=COLORS[m], label=m, edgecolor="white",
               linewidth=1, yerr=err, error_kw=dict(ecolor=INK_2, elinewidth=1, capsize=2))
    for key, ls in [("Buy & hold", "--"), ("Trend rule", ":")]:
        v = table[table.learner == key]["Sharpe (rf=0)"].iloc[0]
        ax.axhline(v, color=COLORS[key], ls=ls, lw=1.2, label=f"{key} ({v:.2f})")
    ax.set_xticks(x, [f"Model {i}" for i in model_ids])
    ax.set_ylabel("Sharpe ratio (annualised)")
    ax.set_title("Sharpe ratio of each strategy" + (" (whiskers: spread across seeds)" if has_seed else ""),
                 loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(show) + 2, fontsize=8)
    style(ax)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, "backtest_sharpe.png"), dpi=150)

    model_keys = [k for k in rand_draws if isinstance(k, tuple) and k[1] in show]
    if model_keys:
        top = max(model_keys, key=lambda k: table[(table.model == k[0]) &
                                                  (table.learner == k[1])]["Sharpe (rf=0)"].iloc[0])
        row = table[(table.model == top[0]) & (table.learner == top[1])].iloc[0]
        fig3, ax = plt.subplots(figsize=(7, 4))
        ax.hist(rand_draws[top], bins=50, color="#cfcfcf", edgecolor="white")
        ax.axvline(row["Sharpe (rf=0)"], color=COLORS[top[1]], lw=2.5,
                   label=f"{top[1]}, model {top[0]}: {row['Sharpe (rf=0)']:.2f}")
        ax.set_xlabel("Sharpe ratio of random long/cash signals (same time invested and switches)")
        ax.set_ylabel("Number of random signals")
        ax.set_title(f"Random-signal check for the best strategy: {100 * row['share_random_at_least_as_good']:.1f}% "
                     "of random signals do at least as well", loc="left", fontsize=10)
        ax.legend(frameon=False, loc="upper left")
        style(ax)
        fig3.tight_layout()
        fig3.savefig(os.path.join(output_dir, "random_signal_check.png"), dpi=150)


def lstm_params(F, h):
    return {"LSTM layer": 4 * (F * h + h * h + 2 * h), "Dense(1)": h + 1}


def transformer_params(n_daily, n_ctx, d, n_layers):
    per_layer = (3 * d * d + 3 * d) + (d * d + d) + (d * 2 * d + 2 * d) + (2 * d * d + d) + 4 * d
    return {"Daily projection": n_daily * d + d, "Context projection": (n_ctx * d + d) if n_ctx else d,
            "Encoder": n_layers * per_layer, "Final LayerNorm": 2 * d, "Dense(1)": d + 1}


def get_configs(hp, mid):
    lc = dict(hidden=32, dropout=0.2, lr=0.001, tbptt=21, epochs=5, temperature=1.0)
    tc = dict(seq_len=20, d_model=32, n_heads=4, n_layers=1, dropout=0.1, epochs=10, temperature=1.0)
    if hp is None:
        return lc, tc

    def row(name, default):
        r = hp[(hp["model"].astype(str) == str(mid)) & (hp["learner"] == name)]
        if r.empty:
            return default
        out = dict(default)
        for k, v in r.iloc[0].dropna().to_dict().items():
            out[k] = int(v) if isinstance(v, (int, float)) and float(v).is_integer() and k not in (
                "dropout", "lr", "temperature", "weight_decay") else v
        return out
    return row("LSTM", lc), row("Transformer", tc)


def box(ax, x, y, w, h, text, fill, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=INK_2, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color=INK_2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))


def plot_architectures(hp, mid, fs_cols, daily_cols, settings, output_dir):
    """Diagrams of the chosen LSTM and Transformer, and of how each one reads time."""
    sets = MODEL_DEFS[mid]
    F = sum(len(fs_cols[s]) for s in sets)
    n_daily = sum(len(daily_cols[s]) for s in sets)
    n_ctx = F if settings.use_context_token else 0
    lc, tc = get_configs(hp, mid)
    d, L, H, N = int(tc["d_model"]), int(tc["seq_len"]), int(tc["n_heads"]), int(tc["n_layers"])
    lp, tp = lstm_params(F, int(lc["hidden"])), transformer_params(n_daily, n_ctx, d, N)
    l_total, t_total = sum(lp.values()), sum(tp.values())
    if HAVE_TORCH:
        from experiment_lstm import StatefulLSTM
        from experiment_transformer import TransformerV2
        lm = StatefulLSTM(F, int(lc["hidden"]), float(lc["dropout"]))
        tm = TransformerV2(n_daily, n_ctx, d, H, N, float(tc["dropout"]), L)
        l_total = sum(p.numel() for p in lm.parameters())
        t_total = sum(p.numel() for p in tm.parameters())
    channels = ", ".join({"d_ret": "return", "d_absret": "|return|", "d_vol21": "vol/21-day avg",
                          "d_vol252": "vol/1-year avg"}[c] for s in sets for c in daily_cols[s])

    fig, (axl, axt) = plt.subplots(1, 2, figsize=(14, 8.8))
    for ax in (axl, axt):
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.8, 12)
        ax.axis("off")
    axl.set_title(f"LSTM (replication of the paper)  -  {l_total:,} parameters", loc="left", fontsize=12)
    ys = [1.0, 3.6, 6.6, 8.6, 10.6]
    box(axl, 4.2, ys[0], 6.4, 1.3, f"Input: today's {F} summary features\n(1 time step, standardised)", FILLS["io"])
    box(axl, 4.2, ys[1], 6.4, 2.4, f"LSTM layer, {int(lc['hidden'])} hidden units\nforget / update / output gates"
        f" + cell state\n{lp['LSTM layer']:,} parameters", FILLS["LSTM"])
    box(axl, 4.2, ys[2], 6.4, 1.0, f"Dropout  p = {float(lc['dropout']):.1f}", FILLS["LSTM"])
    box(axl, 4.2, ys[3], 6.4, 1.0, f"Dense(1), sigmoid(z / T), T = {float(lc['temperature']):.2f}", FILLS["LSTM"])
    box(axl, 4.2, ys[4], 6.4, 1.0, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for a, b, ha, hb in [(ys[0], ys[1], 0.65, 1.2), (ys[1], ys[2], 1.2, 0.5), (ys[2], ys[3], 0.5, 0.5),
                         (ys[3], ys[4], 0.5, 0.5)]:
        arrow(axl, 4.2, a + ha, 4.2, b - hb)
    axl.add_patch(FancyArrowPatch((7.4, ys[1] + 0.6), (7.4, ys[1] - 0.6), connectionstyle="arc3,rad=-1.6",
                                  arrowstyle="-|>", mutation_scale=12, color=COLORS["LSTM"], lw=1.6))
    axl.text(8.85, ys[1], "state (h, c)\ncarried to\ntomorrow", fontsize=8.5, color=INK_2, va="center")
    axl.text(0.2, -0.7, f"Stateful, as in the paper. Trained {lc.get('epochs', '?')} epoch(s); "
             "T = temperature fitted on validation folds.", fontsize=8.5, color=INK_2)

    axt.set_title(f"Transformer v2  -  {t_total:,} parameters", loc="left", fontsize=12)
    box(axt, 3.0, 0.8, 5.4, 1.2, f"Daily tokens: last {L} days\n{n_daily} channel(s): {channels}", FILLS["io"], size=8.5)
    box(axt, 8.0, 0.8, 3.6, 1.2, f"Context token:\ntoday's {F} summary\nfeatures", FILLS["io"], size=8.5)
    box(axt, 3.0, 2.4, 5.4, 1.2, f"Linear {n_daily} -> {d}  +  sinusoidal\npositions (no parameters)",
        FILLS["Transformer"], size=8.5)
    box(axt, 8.0, 2.4, 3.6, 1.2, f"Linear {F} -> {d}", FILLS["Transformer"], size=8.5)
    arrow(axt, 3.0, 1.4, 3.0, 1.8)
    arrow(axt, 8.0, 1.4, 8.0, 1.8)
    axt.add_patch(FancyBboxPatch((0.4, 3.5), 9.4, 4.2, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white",
                                 ec=COLORS["Transformer"], lw=1.6, ls="--"))
    axt.text(0.55, 7.5, f"Encoder layer x {N}  ({tp['Encoder']:,} parameters), {L} + 1 tokens", fontsize=9, va="top")
    box(axt, 5, 4.4, 7.6, 1.0, f"LayerNorm -> multi-head self-attention ({H} heads)\nthe context token attends to "
        "every day in the window", FILLS["Transformer"], size=9)
    box(axt, 5, 6.2, 7.6, 1.0, f"LayerNorm -> feed-forward {d} -> {2 * d} -> {d}   (+ residual connections)",
        FILLS["Transformer"], size=9)
    arrow(axt, 3.0, 3.0, 3.6, 3.9)
    arrow(axt, 8.0, 3.0, 7.0, 3.9)
    arrow(axt, 5, 4.9, 5, 5.7)
    box(axt, 5, 8.6, 8.6, 1.0, "LayerNorm, read the context token's output", FILLS["Transformer"])
    box(axt, 5, 9.95, 8.6, 0.9, f"Dropout {float(tc['dropout']):.1f} + Dense(1), sigmoid(z / T), "
        f"T = {float(tc['temperature']):.2f}", FILLS["Transformer"])
    box(axt, 5, 11.2, 8.6, 0.9, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for a, b in [(7.75, 8.1), (9.1, 9.5), (10.4, 10.75)]:
        arrow(axt, 5, a, 5, b)
    axt.text(0.2, -0.7, f"Trained {tc.get('epochs', '?')} epoch(s) on every {settings.tf_train_stride}th day, label "
             f"smoothing {settings.label_smoothing}, warmup + inverse-sqrt learning rate,\naverage of the last "
             f"{settings.ckpt_average} epochs' weights.", fontsize=8.5, color=INK_2)
    fig.suptitle(f"Chosen architectures for model {mid} ({F} summary features)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(os.path.join(output_dir, "architecture_comparison.png"), dpi=150)

    fig2, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.4))
    n_show = min(L, 20)
    xs = np.arange(n_show)
    for ax in (a1, a2):
        ax.set_xlim(-0.8, n_show + 1.0)
        ax.axis("off")
    a1.set_ylim(-1, 1.6)
    a2.set_ylim(-1, 2.6)
    a1.set_title("LSTM: reads one day's summary features at a time; the past survives only in its memory state",
                 loc="left", fontsize=10.5)
    for i in xs:
        a1.add_patch(FancyBboxPatch((i - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02", fc=FILLS["LSTM"],
                                    ec=COLORS["LSTM"], lw=1.2))
        if i < n_show - 1:
            arrow(a1, i + 0.37, 0, i + 0.63, 0)
    a1.text(-0.75, 0.75, "... since 1980", fontsize=9, color=INK_2)
    a1.text(n_show - 1, 0.75, "today", ha="center", fontsize=9, color=INK_2)
    a2.set_title(f"Transformer v2: a context token (today's summary features) attends to the last {L} days of "
                 "raw daily data", loc="left", fontsize=10.5)
    for i in xs:
        a2.add_patch(FancyBboxPatch((i - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02", fc=FILLS["Transformer"],
                                    ec=COLORS["Transformer"], lw=1.2))
    cx = n_show + 0.3
    a2.add_patch(FancyBboxPatch((cx - 0.4, -0.4), 0.8, 0.8, boxstyle="round,pad=0.02", fc=COLORS["Transformer"],
                                ec=INK, lw=1.2))
    for i in xs:
        a2.add_patch(FancyArrowPatch((cx, 0.45), (i, 0.4), connectionstyle="arc3,rad=0.12", arrowstyle="-",
                                     color=COLORS["Transformer"], lw=0.6 + 1.4 * (i / n_show), alpha=0.8))
    a2.text(cx, -0.85, "context", ha="center", fontsize=9, color=INK_2)
    a2.text(-0.75, -0.85, f"day t-{L - 1}" if n_show == L else f"... back to day t-{L - 1}", fontsize=9, color=INK_2)
    a2.text(n_show - 1, -0.85, "today", ha="center", fontsize=9, color=INK_2)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, "how_models_read_time.png"), dpi=150)


def plot_cost(cost, output_dir):
    """Total compute time per feature set and seconds per training epoch."""
    learners = [m for m in LEARNERS if m in set(cost.learner)]
    ids = sorted(cost.model.unique())
    x = np.arange(len(ids))
    w = 0.8 / len(learners)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for k, m in enumerate(learners):
        sub = cost[cost.learner == m].set_index("model")
        axes[0].bar(x + (k - (len(learners) - 1) / 2) * w, [sub.loc[i, "total_seconds"] / 60 for i in ids], w * 0.9,
                    color=COLORS[m], label=m, edgecolor="white", linewidth=1)
    axes[0].set_ylabel("Minutes (tuning + final training + prediction)")
    axes[0].set_title("Total compute time per feature set", loc="left", fontsize=10)
    nn_learners = [m for m in learners if m != "Baseline"]
    w2 = 0.8 / max(len(nn_learners), 1)
    for k, m in enumerate(nn_learners):
        sub = cost[cost.learner == m].set_index("model")
        axes[1].bar(x + (k - (len(nn_learners) - 1) / 2) * w2, [sub.loc[i, "seconds_per_epoch"] for i in ids],
                    w2 * 0.9, color=COLORS[m], label=f"{m} ({int(sub.parameters.median()):,} parameters, median)",
                    edgecolor="white", linewidth=1)
    axes[1].set_ylabel("Seconds per training epoch (final model)")
    axes[1].set_title("Training speed", loc="left", fontsize=10)
    if not nn_learners:
        axes[1].text(0.5, 0.5, "No neural networks in this run", ha="center", va="center", color=INK_2,
                     transform=axes[1].transAxes)
    for a in axes:
        a.set_xticks(x, [f"Model {i}" for i in ids], fontsize=8)
        if a.get_legend_handles_labels()[0]:
            a.legend(frameon=False, fontsize=8, loc="upper left")
        style(a)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "computational_cost.png"), dpi=150)
