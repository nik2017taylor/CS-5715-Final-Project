"""Score forecasts, estimate uncertainty, and print and save the classification results."""

import os

import numpy as np
import pandas as pd

from experiment_compat import minimize_scalar, rankdata
from experiment_config import PAPER_TABLE, log


# ---------------------------------------------------------------- scores
def auc_score(y, p):
    """ROC AUC by the rank-sum formula; NaN when only one class is present."""
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(p)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def acc_score(y, p):
    """Accuracy at a 0.5 probability threshold."""
    return float(np.mean((np.asarray(p) >= 0.5) == (np.asarray(y) == 1)))


def log_loss(y, p):
    """Mean binary cross-entropy, probabilities clipped to [1e-6, 1 - 1e-6]."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    """Mean squared gap between probability and outcome."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_error(y, p, bins=10):
    """Expected calibration error: average gap between predicted and observed Up share."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def fit_temperature(logits, y):
    """Temperature T that minimises the log loss of sigmoid(logits / T)."""
    logits, y = np.asarray(logits, float), np.asarray(y, float)

    def nll(log_t):
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def selection_score(per_fold, std_penalty):
    """Mean across folds (last axis) minus ``std_penalty`` times the spread."""
    return np.nanmean(per_fold, axis=-1) - std_penalty * np.nanstd(per_fold, axis=-1)


def block_bootstrap_indices(n, block, n_boot, rng):
    """Moving-block bootstrap: ``n_boot`` resamples of n rows built from random blocks."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


# ---------------------------------------------------------------- result tables
def pct(x):
    return "   n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:6.2f}%"


def summarise_learner(out: dict, y_test: np.ndarray) -> dict:
    """Dev and test scores of one learner on one feature set, keyed without the learner name."""
    seed_aucs = [auc_score(y_test, p) for p in out["p_test_seeds"]]
    return {"dev_acc": out["dev_acc"], "dev_auc": out["dev_auc"], "dev_auc_sd": out["dev_auc_sd"],
            "test_acc": acc_score(y_test, out["p_test"]), "test_auc": auc_score(y_test, out["p_test"]),
            "test_auc_seed_mean": float(np.nanmean(seed_aucs)),
            "test_auc_seed_sd": float(np.nanstd(seed_aucs)) if len(seed_aucs) > 1 else 0.0,
            "test_log_loss": log_loss(y_test, out["p_test"])}


def auc_intervals(res_df, preds, models, y_test, *, horizon, n_bootstrap, seed):
    """Adds 95% moving-block bootstrap AUC intervals to ``res_df``.

    The same resamples are used for every learner, so the returned bootstrap values
    can be differenced for paired tests.

    Returns:
        The intervals by (model id, learner) and the bootstrap AUCs by (model id, learner).
    """
    boot = block_bootstrap_indices(len(y_test), horizon, n_bootstrap, np.random.default_rng(seed))
    ci, boot_vals = {}, {}
    for mid in res_df.index:
        for m in models:
            b = np.array([auc_score(y_test[bi], preds[(mid, m)][bi]) for bi in boot])
            boot_vals[(mid, m)] = b
            ok = b[~np.isnan(b)]
            ci[(mid, m)] = (np.percentile(ok, 2.5), np.percentile(ok, 97.5))
            res_df.loc[mid, f"{m}_auc_ci_low"], res_df.loc[mid, f"{m}_auc_ci_high"] = ci[(mid, m)]
    return ci, boot_vals


def print_tables(res_df, ci, y_test, y_dev_majority, models):
    """Prints the results in the layout of the paper's Table 1, next to the paper's numbers."""
    log("\n" + "=" * 110)
    log("RESULTS  (Dev = mean over walk-forward folds; test = average of the seeds' probabilities)")
    log("=" * 110)
    log(f"{'Model':<6}{'Description':<24}" + "".join(f"{'Dev/Test Acc ' + m:>28}" for m in models)
        + "".join(f"{'AUC ' + m:>20}" for m in models))
    for mid, r in res_df.iterrows():
        line = f"{mid:<6}{r['description']:<24}"
        for m in models:
            line += f"{pct(r[f'{m}_dev_acc']) + ' / ' + pct(r[f'{m}_test_acc']):>28}"
        for m in models:
            lo, hi = ci[(mid, m)]
            line += f"   {r[f'{m}_test_auc']:.3f} [{lo:.2f},{hi:.2f}]"
        log(line)
    log(f"\nAlways-'Up' accuracy: dev {pct(y_dev_majority)} / test {pct(float(np.mean(y_test)))}")
    log("AUC brackets: 95% moving-block bootstrap interval (21-day blocks).")
    nn_models = [m for m in models if m != "Baseline"]
    if nn_models:
        log("\nTEST AUC ACROSS SEEDS (mean ± spread; one value per seed)")
        for mid, r in res_df.iterrows():
            log(f"  Model {mid}: " + "   ".join(
                f"{m} {r[f'{m}_test_auc_seed_mean']:.3f} ± {r[f'{m}_test_auc_seed_sd']:.3f}" for m in nn_models))
    log("\nPAPER'S TABLE 1: model, LSTM dev/test acc, baseline dev/test acc, LSTM AUC, baseline AUC")
    for mid in res_df.index:
        a = PAPER_TABLE[mid]
        log(f"  {mid}   {a[0]:.2f}% / {a[1]:.2f}%   {a[2]:.2f}% / {a[3]:.2f}%   {a[4]:.2f}   {a[5]:.2f}")


def print_transformer_comparisons(res_df, boot_vals, models):
    """Prints paired bootstrap tests of each Transformer's test AUC against the other learners."""
    pairs = [("Transformer", other) for other in models if other not in ("Transformer", "Transformer-matched")]
    pairs += [("Transformer-matched", other) for other in ["Baseline", "LSTM", "Transformer"]]
    pairs = [(a, b) for a, b in pairs if a in models and b in models]
    if not pairs:
        return
    log("\nTRANSFORMER vs OTHER MODELS: test AUC difference, paired block bootstrap")
    for a, other in pairs:
        for mid in res_df.index:
            d = boot_vals[(mid, a)] - boot_vals[(mid, other)]
            d = d[~np.isnan(d)]
            diff = res_df.loc[mid, f"{a}_test_auc"] - res_df.loc[mid, f"{other}_test_auc"]
            label = f"Model {mid} vs {other:<9}" if a == "Transformer" else f"Model {mid} matched vs {other:<11}"
            log(f"  {label}: {diff:+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, "
                f"{np.percentile(d, 97.5):+.3f}]  share > 0: {100 * np.mean(d > 0):.0f}%")


def paired_auc_differences(res_df, boot_vals, models) -> pd.DataFrame:
    """Paired bootstrap tests of test AUC between learners, as a table for the paper."""
    pairs = [("Transformer", "LSTM"), ("Transformer", "Baseline"), ("LSTM", "Baseline"),
             ("Transformer-matched", "LSTM"), ("Transformer-matched", "Transformer"),
             ("Transformer-matched", "Baseline")]
    rows = []
    for a, b in pairs:
        if a not in models or b not in models:
            continue
        for mid in res_df.index:
            d = boot_vals[(mid, a)] - boot_vals[(mid, b)]
            d = d[~np.isnan(d)]
            rows.append(dict(model=mid, comparison=f"{a} - {b}",
                             auc_diff=res_df.loc[mid, f"{a}_test_auc"] - res_df.loc[mid, f"{b}_test_auc"],
                             ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                             share_positive=float(np.mean(d > 0))))
    return pd.DataFrame(rows)


def write_result_tables(output_dir, res_df, preds, seed_preds, params, dates_test, y_test):
    """Writes the results, per-seed scores, test predictions and chosen settings to CSV.

    Returns:
        The test predictions (averaged over seeds), the per-seed predictions, the chosen
        hyper-parameters, and the per-seed test AUCs by (model id, learner).
    """
    seed_auc, seed_rows = {}, []
    for (mid, m), mat in seed_preds.items():
        seed_auc[(mid, m)] = [auc_score(y_test, p) for p in mat]
        for s, p in enumerate(mat):
            seed_rows.append(dict(model=mid, learner=m, seed=s, test_auc=auc_score(y_test, p),
                                  test_acc=acc_score(y_test, p)))
    res_df.to_csv(os.path.join(output_dir, "results_table.csv"))
    pd.DataFrame(seed_rows).to_csv(os.path.join(output_dir, "seed_results.csv"), index=False)
    pred_df = pd.DataFrame({"date": dates_test, "y": y_test})
    seed_df = pd.DataFrame({"date": dates_test})
    for (mid, m), p in preds.items():
        pred_df[f"model{mid}_{m}"] = p
        for s, ps in enumerate(seed_preds[(mid, m)]):
            seed_df[f"model{mid}_{m}_seed{s}"] = ps
    pred_df.to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False)
    seed_df.to_csv(os.path.join(output_dir, "test_predictions_by_seed.csv"), index=False)
    hp_df = pd.DataFrame([dict(model=k[0], learner=k[1], **v) for k, v in params.items()])
    hp_df.to_csv(os.path.join(output_dir, "chosen_hyperparameters.csv"), index=False)
    return pred_df, seed_df, hp_df, seed_auc
