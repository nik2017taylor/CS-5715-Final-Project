"""Calibration, long-or-cash backtest, random-signal check and trend benchmark on the test period."""

import os
import re

import numpy as np
import pandas as pd

from experiment_config import LEARNERS, ExperimentSettings, log
from experiment_evaluation import block_bootstrap_indices, brier, calibration_error, log_loss


def model_columns(pred: pd.DataFrame) -> tuple[list[int], list[str]]:
    """Model ids and learners present in a test-predictions table (columns like 'model7_LSTM')."""
    cols = [c for c in pred.columns if re.fullmatch(r"model\d+_(Baseline|LSTM|Transformer|Transformer-matched)", c)]
    ids = sorted({int(c.split("_")[0][5:]) for c in cols})
    learners = [m for m in LEARNERS if any(c.endswith("_" + m) for c in cols)]
    return ids, learners


# ---------------------------------------------------------------- calibration
def calibration_table(pred: pd.DataFrame, model_ids, learners) -> pd.DataFrame:
    """Log loss, Brier score, calibration error and probability range of every model on the test set."""
    y = pred["y"].values
    rows = []
    for mid in model_ids:
        for m in learners:
            p = pred[f"model{mid}_{m}"].values
            rows.append(dict(model=mid, learner=m, log_loss=log_loss(y, p), brier=brier(y, p),
                             calibration_error=calibration_error(y, p), mean_prob=float(p.mean()),
                             min_prob=float(p.min()), max_prob=float(p.max())))
    return pd.DataFrame(rows)


def print_calibration(cal: pd.DataFrame, y) -> None:
    base_rate = float(np.mean(y))
    log("\n" + "=" * 92)
    log(f"CALIBRATION ON THE TEST SET (lower is better; always predicting {base_rate:.3f}: "
        f"log loss {log_loss(y, np.full(len(y), base_rate)):.3f}, Brier {brier(y, np.full(len(y), base_rate)):.3f})")
    log("=" * 92)
    log(cal.round(3).to_string(index=False))


# ---------------------------------------------------------------- trading rules
def positions_from_probs(p, *, threshold_mode, fixed_threshold, lookback, min_history) -> pd.Series:
    """Long (1) or cash (0) each day from the model's probabilities.

    With ``threshold_mode='rolling_median'`` the model is long when today's probability
    is at least the median of its previous ``lookback`` predictions (today excluded);
    until ``min_history`` past predictions exist it stays invested. Only predictions up
    to today are used.
    """
    p = pd.Series(p)
    if threshold_mode == "fixed":
        thr = pd.Series(fixed_threshold, index=p.index)
    else:
        thr = p.shift(1).rolling(lookback, min_periods=min_history).median()
    pos = (p >= thr).astype(float)          # ">=": a constant forecast stays invested
    pos[thr.isna()] = 1.0
    return pos


def trend_positions(price: pd.Series, ma_days: int) -> pd.Series:
    """Trend rule: long when today's price is above its moving average of the last ``ma_days`` days."""
    return (price > price.rolling(ma_days).mean()).astype(float)


def strategy_returns(pos, next_ret, cost_bps):
    """Daily returns of holding ``pos`` from today's close to tomorrow's, minus switching costs."""
    trades = pos.diff().abs().fillna(abs(pos.iloc[0] - 1.0))
    return pos * next_ret - trades * cost_bps / 1e4, trades


def sharpe(r):
    """Annualised Sharpe ratio with a zero risk-free rate."""
    r = np.asarray(r, float)
    sd = r.std()
    return r.mean() / sd * np.sqrt(252) if sd > 0 else np.nan


def metrics(r, pos, trades):
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / 252
    return {"Total return": eq.iloc[-1] - 1, "CAGR": eq.iloc[-1] ** (1 / years) - 1,
            "Ann. volatility": r.std() * np.sqrt(252), "Sharpe (rf=0)": sharpe(r),
            "Max drawdown": (eq / eq.cummax() - 1).min(), "Time invested": pos.mean(), "Trades": int(trades.sum())}


def random_signal_sharpes(invested, switches, next_ret, n_sims, rng, *, cost_bps):
    """Sharpe ratios of random long/cash signals with the same time invested and number of switches.

    Each random signal is a two-state Markov chain whose switching probabilities match
    the strategy's share of time invested and its number of switches. Returns None for
    strategies that never switch or are (almost) always in or out.
    """
    r = np.asarray(next_ret, float)
    n = len(r)
    if invested >= 0.999 or invested <= 0.001 or switches == 0:
        return None
    p_out = min(1.0, (switches / 2) / (invested * n))           # invested -> cash
    p_in = min(1.0, (switches / 2) / ((1 - invested) * n))      # cash -> invested
    state = rng.random(n_sims) < invested
    u = rng.random((n_sims, n))
    pos = np.empty((n_sims, n))
    for t in range(n):
        if t > 0:
            state = state ^ np.where(state, u[:, t] < p_out, u[:, t] < p_in)
        pos[:, t] = state
    trades = np.abs(np.diff(pos, axis=1, prepend=1.0))
    rets = pos * r - trades * cost_bps / 1e4
    sd = rets.std(axis=1)
    return np.where(sd > 0, rets.mean(axis=1) / sd * np.sqrt(252), np.nan)


# ---------------------------------------------------------------- backtest
def run_backtest(pred, pred_seeds, price, model_ids, learners, n_random, settings: ExperimentSettings) -> dict:
    """Backtests every model's long-or-cash rule against buy-and-hold and the trend rule.

    Returns:
        A dict with ``table`` (metrics per strategy), ``random`` (random-signal check),
        ``differences`` (bootstrap intervals of annualised return differences),
        ``seeds`` (Sharpe per training seed), ``curves`` (growth of $1) and
        ``random_draws`` (the random Sharpe ratios per strategy).
    """
    pos_kw = dict(threshold_mode=settings.threshold_mode, fixed_threshold=settings.fixed_threshold,
                  lookback=settings.lookback, min_history=settings.min_history)
    price = price.astype(float)
    next_ret_all = price.pct_change().shift(-1)
    next_ret = next_ret_all.reindex(pred.index)
    keep = next_ret.notna()
    pred, next_ret = pred[keep], next_ret[keep]
    trend_pos = trend_positions(price, settings.trend_ma_days).reindex(pred.index)
    strategies = {"Buy & hold": pd.Series(1.0, index=pred.index), "Trend rule": trend_pos}
    for mid in model_ids:
        for m in learners:
            strategies[(mid, m)] = positions_from_probs(pred[f"model{mid}_{m}"], **pos_kw).set_axis(pred.index)

    rows, rets, curves = [], {}, {}
    for key, pos in strategies.items():
        r, trades = strategy_returns(pos, next_ret, settings.cost_bps)
        rets[key], curves[key] = r, (1 + r).cumprod()
        mid, m = (key if isinstance(key, tuple) else ("-", key))
        row = dict(model=mid, learner=m, **metrics(r, pos, trades))
        for c in settings.cost_levels:
            row[f"Sharpe @{c:g}bp"] = sharpe(strategy_returns(pos, next_ret, c)[0])
        rows.append(row)
    table = pd.DataFrame(rows)

    # random-signal check (same time invested and number of switches). The strategies
    # added or changed by the method fixes draw after the presentation's strategies, so
    # the fixes leave the LSTM's and Transformer's random-signal results unchanged.
    rng = np.random.default_rng(settings.seed)
    late = {"Transformer-matched"} | ({"Baseline"} if settings.baseline_exclude_constant else set())
    draw_order = ([k for k in strategies if not (isinstance(k, tuple) and k[1] in late)] +
                  [k for k in strategies if isinstance(k, tuple) and k[1] in late])
    rand_rows, rand_draws = [], {}
    for key in draw_order:
        pos = strategies[key]
        if key == "Buy & hold":
            continue
        mid, m = (key if isinstance(key, tuple) else ("-", key))
        row = table[(table.model == mid) & (table.learner == m)].iloc[0]
        sims = random_signal_sharpes(row["Time invested"], row["Trades"], next_ret.values, n_random, rng,
                                     cost_bps=settings.cost_bps)
        if sims is None:
            continue
        sims = sims[~np.isnan(sims)]
        rand_draws[key] = sims
        rand_rows.append(dict(model=mid, learner=m, sharpe=row["Sharpe (rf=0)"],
                              random_median=float(np.median(sims)), random_95th=float(np.percentile(sims, 95)),
                              share_random_at_least_as_good=float((np.sum(sims >= row["Sharpe (rf=0)"]) + 1) /
                                                                  (len(sims) + 1))))
    rand = pd.DataFrame(rand_rows, columns=["model", "learner", "sharpe", "random_median", "random_95th",
                                            "share_random_at_least_as_good"])
    table = table.merge(rand[["model", "learner", "share_random_at_least_as_good"]], on=["model", "learner"],
                        how="left")

    # per-seed Sharpe ratios
    seed_rows = []
    if pred_seeds is not None:
        for mid in model_ids:
            for m in learners:
                cols = [c for c in pred_seeds.columns if c.startswith(f"model{mid}_{m}_seed")]
                for c in cols:
                    pos = positions_from_probs(pred_seeds.loc[pred.index, c], **pos_kw).set_axis(pred.index)
                    r, _ = strategy_returns(pos, next_ret, settings.cost_bps)
                    seed_rows.append(dict(model=mid, learner=m, seed=int(c.rsplit("seed", 1)[1]), sharpe=sharpe(r),
                                          time_invested=pos.mean()))
    seeds_bt = pd.DataFrame(seed_rows)
    if len(seeds_bt):
        agg = seeds_bt.groupby(["model", "learner"])["sharpe"].agg(seed_sharpe_mean="mean", seed_sharpe_sd="std",
                                                                   seed_sharpe_min="min", seed_sharpe_max="max")
        table = table.merge(agg.reset_index(), on=["model", "learner"], how="left")

    # bootstrap intervals for annualised return differences
    brng = np.random.default_rng(settings.seed)
    boot = block_bootstrap_indices(len(next_ret), settings.horizon, settings.backtest_bootstrap, brng)
    diff_rows = []
    for mid in model_ids:
        for a, b in [("Transformer", "LSTM"), ("LSTM", "Buy & hold"), ("Transformer", "Buy & hold"),
                     ("LSTM", "Trend rule"), ("Transformer", "Trend rule"),
                     ("Transformer-matched", "LSTM"), ("Transformer-matched", "Transformer"),
                     ("Transformer-matched", "Buy & hold"), ("Baseline", "Buy & hold")]:
            if a == "Baseline" and not settings.baseline_exclude_constant:
                continue                                  # not part of the presentation's run
            ka = (mid, a)
            kb = b if b in ("Buy & hold", "Trend rule") else (mid, b)
            if ka not in rets or kb not in rets:
                continue
            d = (rets[ka] - rets[kb]).values
            means = d[boot].mean(axis=1) * 252
            diff_rows.append(dict(model=mid, comparison=f"{a} - {b}", annual_diff=252 * d.mean(),
                                  ci_low=np.percentile(means, 2.5), ci_high=np.percentile(means, 97.5),
                                  share_positive=float(np.mean(means > 0))))
    diffs = pd.DataFrame(diff_rows)
    return dict(table=table, random=rand, differences=diffs, seeds=seeds_bt, curves=curves, random_draws=rand_draws)


def print_backtest(bt: dict, settings: ExperimentSettings) -> None:
    table, rand, diffs = bt["table"], bt["random"], bt["differences"]
    log("\n" + "=" * 110)
    log(f"BACKTEST ON THE TEST PERIOD (long/cash S&P 500, threshold = {settings.threshold_mode}, cost "
        f"{settings.cost_bps:g} bp per switch; trend rule = {settings.trend_ma_days}-day moving average)")
    log("=" * 110)
    fmt = table.copy()
    for c in ["Total return", "CAGR", "Ann. volatility", "Max drawdown", "Time invested"]:
        fmt[c] = fmt[c].map(lambda v: f"{100 * v:6.1f}%")
    for c in [c for c in fmt.columns if c.startswith("Sharpe") or c.startswith("seed_sharpe")]:
        fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:5.2f}")
    fmt["share_random_at_least_as_good"] = fmt["share_random_at_least_as_good"].map(
        lambda v: "" if pd.isna(v) else f"{100 * v:4.1f}%")
    log(fmt.rename(columns={"share_random_at_least_as_good": "Random >= it"}).to_string(index=False))
    log("\n'Random >= it': share of random signals (same time invested and switches) with a Sharpe at least as "
        f"high.\nBelow 5% suggests the timing is better than luck; with {len(rand)} strategies tested, expect "
        f"about {max(1, round(0.05 * len(rand)))} below 5% by chance alone.")
    if len(diffs):
        log("\nAnnualised return differences, 95% block-bootstrap intervals (an interval containing 0 = no "
            "reliable difference)")
        for _, d in diffs.iterrows():
            log(f"  Model {d['model']}  {d['comparison']:<26}: {d['annual_diff']:+6.1%}  "
                f"[{d['ci_low']:+6.1%}, {d['ci_high']:+6.1%}]  share > 0: {d['share_positive']:4.0%}")


def write_backtest(bt: dict, output_dir: str) -> None:
    bt["table"].to_csv(os.path.join(output_dir, "backtest_metrics.csv"), index=False)
    bt["random"].to_csv(os.path.join(output_dir, "random_signal_test.csv"), index=False)
    bt["differences"].to_csv(os.path.join(output_dir, "backtest_differences.csv"), index=False)
    if len(bt["seeds"]):
        bt["seeds"].to_csv(os.path.join(output_dir, "backtest_seeds.csv"), index=False)
