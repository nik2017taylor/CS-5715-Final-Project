# -*- coding: utf-8 -*-
"""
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

COLORS = {"Buy & hold": "#8a8a8a", "Baseline": "#257de0", "LSTM": "#f47230",
          "Transformer": "#00b894"}
FILLS = {"LSTM": "#fde3d5", "Transformer": "#d4f3ec", "io": "#efefef"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
FEATURE_COUNTS = {1: 23, 2: 23, 3: 23, 4: 46, 5: 46, 6: 46, 7: 69}
plt.rcParams.update({"axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                     "ytick.color": INK_2, "text.color": INK, "font.size": 10})


def style(ax, grid_axis="y"):
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


# =============================================================================
# 1. LOAD
# =============================================================================
def load_inputs():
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
def positions_from_probs(p):
    """Position for the NEXT day, decided with information up to today's close."""
    p = pd.Series(p)
    if THRESHOLD_MODE == "fixed":
        thr = pd.Series(FIXED_THRESHOLD, index=p.index)
    else:
        thr = p.shift(1).rolling(LOOKBACK, min_periods=MIN_HISTORY).median()
    pos = (p >= thr).astype(float)    # ">=": a constant forecast stays invested
    pos[thr.isna()] = 1.0          # warm-up: invested, same as buy-and-hold
    return pos


def strategy_returns(pos, next_ret):
    trades = pos.diff().abs().fillna(abs(pos.iloc[0] - 1.0))   # start from being invested
    return pos * next_ret - trades * COST_BPS / 1e4, trades


def metrics(r, pos=None, trades=None):
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 252
    out = {"Total return": eq.iloc[-1] - 1,
           "CAGR": eq.iloc[-1] ** (1 / years) - 1,
           "Ann. volatility": r.std() * np.sqrt(252),
           "Sharpe (rf=0)": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
           "Max drawdown": (eq / eq.cummax() - 1).min()}
    if pos is not None:
        out["Time invested"] = pos.mean()
        out["Trades"] = int(trades.sum())
    return out


def block_bootstrap_mean_diff(d, n_boot, block, rng):
    """CI of the annualised mean of a daily return difference, keeping autocorrelation."""
    d = np.asarray(d)
    n = len(d)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1) * 252
    return np.percentile(means, [2.5, 97.5]), np.mean(means > 0)


def run_backtest(pred, price):
    daily = price.pct_change()
    next_ret = daily.shift(-1).reindex(pred.index)          # return from close t to close t+1
    keep = next_ret.notna()
    pred, next_ret = pred[keep], next_ret[keep]

    learners = [c.split("_", 1)[1] for c in pred.columns if c.startswith("model")]
    learners = [m for m in ["Baseline", "LSTM", "Transformer"] if m in learners]
    model_ids = sorted({int(c.split("_")[0][5:]) for c in pred.columns if c.startswith("model")})

    curves, rows, rets = {}, [], {}
    bh = next_ret.copy()
    rows.append(dict(model="-", learner="Buy & hold", **metrics(bh, pd.Series(1.0, index=bh.index),
                                                                 pd.Series(0.0, index=bh.index))))
    for mid in model_ids:
        for m in learners:
            col = f"model{mid}_{m}"
            pos = positions_from_probs(pred[col])
            r, trades = strategy_returns(pos, next_ret)
            rets[(mid, m)] = r
            curves[(mid, m)] = (1 + r).cumprod()
            rows.append(dict(model=mid, learner=m, **metrics(r, pos, trades)))
    table = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    print("\n" + "=" * 92)
    print(f"BACKTEST ON THE TEST PERIOD  (long/flat S&P 500, threshold = {THRESHOLD_MODE}, "
          f"cost {COST_BPS:g} bp per switch)")
    print("=" * 92)
    fmt = table.copy()
    for c in ["Total return", "CAGR", "Ann. volatility", "Max drawdown", "Time invested"]:
        fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:6.1f}%")
    fmt["Sharpe (rf=0)"] = fmt["Sharpe (rf=0)"].map(lambda v: f"{v:5.2f}")
    print(fmt.to_string(index=False))

    print("\nAnnualised return difference, 95% block-bootstrap CI "
          "(an interval that contains 0 = no reliable difference)")
    for mid in model_ids:
        pairs = [("Transformer", "LSTM"), ("LSTM", "Buy & hold"), ("Transformer", "Buy & hold")]
        for a, b in pairs:
            if (mid, a) not in rets or (b != "Buy & hold" and (mid, b) not in rets):
                continue
            rb = bh if b == "Buy & hold" else rets[(mid, b)]
            d = (rets[(mid, a)] - rb).values
            (lo, hi), share = block_bootstrap_mean_diff(d, N_BOOTSTRAP, BLOCK, rng)
            print(f"  Model {mid}  {a:<11} - {b:<11}: {252 * d.mean():+6.1%}  "
                  f"[{lo:+6.1%}, {hi:+6.1%}]  share > 0: {share:4.0%}")

    table.to_csv(os.path.join(RESULTS_DIR, "backtest_metrics.csv"), index=False)
    return table, curves, (1 + bh).cumprod(), model_ids, learners


def plot_backtest(table, curves, bh_curve, model_ids, learners):
    show = [m for m in learners if m != "Baseline"] or learners
    n = len(model_ids)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.4 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, mid in zip(axes, model_ids):
        ax.plot(bh_curve.index, bh_curve.values, color=COLORS["Buy & hold"], lw=1.5,
                label="Buy & hold")
        for m in show:
            c = curves[(mid, m)]
            ax.plot(c.index, c.values, color=COLORS[m], lw=1.5, label=m)
        ax.set_title(f"Model {mid}", loc="left", fontsize=10)
        style(ax)
    for ax in axes[n:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
    fig.suptitle("Growth of $1 on the test period: long when bullish, cash otherwise",
                 x=0.01, ha="left", fontsize=12)
    for ax in axes[::ncol]:
        ax.set_ylabel("Value of $1")
    import matplotlib.dates as mdates
    for ax in axes[:n]:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RESULTS_DIR, "backtest_equity_curves.png"), dpi=150)

    fig2, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(model_ids))
    w = 0.8 / len(show)
    for k, m in enumerate(show):
        vals = [table.query("model == @mid and learner == @m")["Sharpe (rf=0)"].iloc[0]
                for mid in model_ids]
        ax.bar(x + (k - (len(show) - 1) / 2) * w, vals, w * 0.9, color=COLORS[m], label=m,
               edgecolor="white", linewidth=1)
    bh_sharpe = table.query("learner == 'Buy & hold'")["Sharpe (rf=0)"].iloc[0]
    ax.axhline(bh_sharpe, color=INK_2, ls="--", lw=1, label=f"Buy & hold ({bh_sharpe:.2f})")
    ax.set_xticks(x, [f"Model {i}" for i in model_ids])
    ax.set_ylabel("Sharpe ratio (annualised)")
    ax.set_title("Risk-adjusted return of each strategy", loc="left")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=len(show) + 1)
    style(ax)
    fig2.tight_layout()
    fig2.savefig(os.path.join(RESULTS_DIR, "backtest_sharpe.png"), dpi=150)


# =============================================================================
# 3. ARCHITECTURE DIAGRAMS
# =============================================================================
def lstm_params(F, h):
    # PyTorch nn.LSTM: 4 gates x (input weights + recurrent weights + two bias vectors)
    lstm = 4 * (F * h + h * h + 2 * h)
    return {"LSTM layer": lstm, "Dense(1)": h + 1}


def transformer_params(F, L, d, n_layers):
    per_layer = (3 * d * d + 3 * d) + (d * d + d)         # self-attention (Q,K,V + output)
    per_layer += (d * 2 * d + 2 * d) + (2 * d * d + d)    # feed-forward d -> 2d -> d
    per_layer += 4 * d                                     # two LayerNorms
    return {"Input projection": F * d + d, "Positional embedding": L * d,
            f"{n_layers} encoder layer(s)": n_layers * per_layer,
            "Final LayerNorm": 2 * d, "Dense(1)": 2 * d + 1}


def check_with_torch(F, lcfg, tcfg):
    """If PyTorch and the main script are available, confirm the counts on the real modules."""
    try:
        import replicate_lstm_vs_transformer as main_script
        if not main_script.HAVE_TORCH:
            return None
        lm = main_script.StatefulLSTM(F, lcfg["hidden"], lcfg["dropout"])
        tm = main_script.TransformerClassifier(F, tcfg["seq_len"], tcfg["d_model"],
                                               tcfg["n_heads"], tcfg["n_layers"], tcfg["dropout"])
        return (sum(p.numel() for p in lm.parameters()), sum(p.numel() for p in tm.parameters()))
    except Exception:          # noqa: BLE001  (diagram still works without it)
        return None


def get_configs(hp, mid):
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


def box(ax, x, y, w, h, text, fill, edge=INK_2, size=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 color=INK_2, lw=1.2, **kw))


def plot_architectures(hp, mid):
    F = FEATURE_COUNTS[mid]
    lc, tc = get_configs(hp, mid)
    lp, tp = lstm_params(F, lc["hidden"]), transformer_params(F, tc["seq_len"], tc["d_model"],
                                                              tc["n_layers"])
    l_total, t_total = sum(lp.values()), sum(tp.values())
    torch_counts = check_with_torch(F, lc, tc)
    if torch_counts:
        print(f"\nParameter counts checked against PyTorch: LSTM {torch_counts[0]:,} "
              f"(formula {l_total:,}), Transformer {torch_counts[1]:,} (formula {t_total:,})")
        l_total, t_total = torch_counts

    fig, (axl, axt) = plt.subplots(1, 2, figsize=(14, 8.5))
    for ax in (axl, axt):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        ax.axis("off")

    # ---- LSTM (paper) ----
    axl.set_title(f"LSTM (paper)  -  {l_total:,} parameters", loc="left", fontsize=12)
    W = 6.4
    ys = [1.0, 3.6, 6.6, 8.6, 10.6]
    box(axl, 4.2, ys[0], W, 1.3,
        f"Input: today's {F} features\n(1 time step, standardised)", FILLS["io"])
    box(axl, 4.2, ys[1], W, 2.4,
        f"LSTM layer, {lc['hidden']} hidden units\n"
        "forget / update / output gates + cell state\n"
        f"{lp['LSTM layer']:,} parameters", FILLS["LSTM"], bold=False)
    box(axl, 4.2, ys[2], W, 1.0, f"Dropout  p = {float(lc['dropout']):.1f}", FILLS["LSTM"])
    box(axl, 4.2, ys[3], W, 1.0, f"Dense(1) + sigmoid   ({lp['Dense(1)']:,} parameters)",
        FILLS["LSTM"])
    box(axl, 4.2, ys[4], W, 1.0, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for a, b, ha, hb in [(ys[0], ys[1], 0.65, 1.2), (ys[1], ys[2], 1.2, 0.5),
                         (ys[2], ys[3], 0.5, 0.5), (ys[3], ys[4], 0.5, 0.5)]:
        arrow(axl, 4.2, a + ha, 4.2, b - hb)
    # recurrent state loop
    axl.add_patch(FancyArrowPatch((7.4, ys[1] + 0.6), (7.4, ys[1] - 0.6),
                                  connectionstyle="arc3,rad=-1.6", arrowstyle="-|>",
                                  mutation_scale=12, color=COLORS["LSTM"], lw=1.6))
    axl.text(8.85, ys[1], "state (h, c)\ncarried to\ntomorrow", fontsize=8.5, color=INK_2,
             va="center")
    axl.text(0.2, -0.6, f"Stateful: memory runs through the whole history.\n"
             f"Trained {lc.get('epochs', '?')} epoch(s), gradients truncated every "
             f"{lc.get('tbptt', 21)} days.", fontsize=8.5, color=INK_2, va="bottom")

    # ---- Transformer (extension) ----
    axt.set_title(f"Transformer (extension)  -  {t_total:,} parameters", loc="left", fontsize=12)
    d, L, H, N = tc["d_model"], tc["seq_len"], tc["n_heads"], tc["n_layers"]
    box(axt, 5, 0.8, 7.6, 1.1, f"Input: last {L} days x {F} features (one window)", FILLS["io"])
    box(axt, 5, 2.35, 7.6, 1.2, f"Linear {F} -> {d}  +  learned position embedding ({L} x {d})\n"
        f"{tp['Input projection'] + tp['Positional embedding']:,} parameters", FILLS["Transformer"])
    # encoder block (repeated N times)
    axt.add_patch(FancyBboxPatch((0.9, 3.4), 8.2, 4.35, boxstyle="round,pad=0.02,rounding_size=0.12",
                                 fc="white", ec=COLORS["Transformer"], lw=1.6, ls="--"))
    axt.text(1.05, 7.55, f"Encoder layer  x {N}   ({tp[f'{N} encoder layer(s)']:,} parameters)",
             fontsize=9, color=INK, va="top")
    box(axt, 5, 4.3, 6.6, 1.0, f"LayerNorm -> Multi-head self-attention ({H} heads)\n"
        "every day looks at every other day in the window", FILLS["Transformer"], size=9)
    box(axt, 5, 6.1, 6.6, 1.0, f"LayerNorm -> Feed-forward {d} -> {2 * d} -> {d}", FILLS["Transformer"],
        size=9)
    axt.text(8.45, 5.2, "+ residual\nconnections", fontsize=8, color=INK_2, ha="center", va="center")
    box(axt, 5, 8.6, 7.6, 1.0, "LayerNorm, then pool: [most recent day, mean over window]",
        FILLS["Transformer"])
    box(axt, 5, 9.95, 7.6, 0.9, f"Dropout {float(tc['dropout']):.1f}  +  Dense(1) + sigmoid",
        FILLS["Transformer"])
    box(axt, 5, 11.2, 7.6, 0.9, "P(S&P 500 up over next 21 days)", FILLS["io"], bold=True)
    for a, b in [(1.35, 1.75), (2.95, 3.8), (4.8, 5.6), (7.75, 8.1), (9.1, 9.5), (10.4, 10.75)]:
        arrow(axt, 5, a, 5, b)
    axt.text(0.2, -0.6, f"Not stateful: each prediction sees only its {L}-day window.\n"
             f"Trained {tc.get('epochs', '?')} epoch(s) on shuffled windows, AdamW.",
             fontsize=8.5, color=INK_2, va="bottom")
    fig.suptitle(f"Chosen architectures for model {mid} ({F} input features)", x=0.01, ha="left",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(os.path.join(RESULTS_DIR, "architecture_comparison.png"), dpi=150)

    # ---- how each model reads time ----
    fig2, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.2))
    n_show = min(int(L), 20)
    xs = np.arange(n_show)
    for ax in (a1, a2):
        ax.set_xlim(-0.8, n_show - 0.2)
        ax.axis("off")
    a1.set_ylim(-1, 1.6)
    a2.set_ylim(-1, 2.6)
    a1.set_title("LSTM: reads one day at a time; everything older survives only through its "
                 "memory state", loc="left", fontsize=10.5)
    for i in xs:
        a1.add_patch(FancyBboxPatch((i - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02",
                                    fc=FILLS["LSTM"], ec=COLORS["LSTM"], lw=1.2))
        if i < n_show - 1:
            arrow(a1, i + 0.37, 0, i + 0.63, 0)
    a1.text(-0.75, 0.75, "... since 1980", fontsize=9, color=INK_2)
    a1.text(n_show - 1, 0.75, "today", ha="center", fontsize=9, color=INK_2)
    a1.text(n_show / 2 - 0.5, -0.85, f"day t-{n_show - 1}  ->  ...  ->  day t", ha="center",
            fontsize=9, color=INK_2)

    a2.set_title(f"Transformer: looks at all {L} days of the window at once and learns "
                 "which ones matter (attention)", loc="left", fontsize=10.5)
    for i in xs:
        a2.add_patch(FancyBboxPatch((i - 0.35, -0.35), 0.7, 0.7, boxstyle="round,pad=0.02",
                                    fc=FILLS["Transformer"], ec=COLORS["Transformer"], lw=1.2))
    for i in xs[:-1]:
        a2.add_patch(FancyArrowPatch((n_show - 1, 0.4), (i, 0.4), connectionstyle="arc3,rad=0.12",
                                     arrowstyle="-", color=COLORS["Transformer"],
                                     lw=0.6 + 1.4 * (i / n_show), alpha=0.8))
    a2.text(n_show - 1, -0.85, "today", ha="center", fontsize=9, color=INK_2)
    a2.text(-0.75, -0.85, (f"window start (day t-{L - 1})" if n_show == L else
                           f"... window continues back to day t-{L - 1}"), fontsize=9, color=INK_2)
    fig2.tight_layout()
    fig2.savefig(os.path.join(RESULTS_DIR, "how_models_read_time.png"), dpi=150)


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    pred, price, hp = load_inputs()
    table, curves, bh_curve, model_ids, learners = run_backtest(pred, price)
    plot_backtest(table, curves, bh_curve, model_ids, learners)
    plot_architectures(hp, ARCH_MODEL_ID)
    print(f"\nSaved backtest table and figures to ./{RESULTS_DIR}")
    plt.show()
