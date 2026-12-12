"""Fit the logistic baseline, and tune, calibrate and refit the neural networks."""

import time
from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from experiment_compat import make_logreg, make_scaler
from experiment_config import ExperimentSettings, log
from experiment_evaluation import acc_score, auc_score, fit_temperature, selection_score, sigmoid
from torch_runtime import HAVE_TORCH


def run_baseline(X, y, folds, n_dev, test_idx, settings: ExperimentSettings) -> dict:
    """Tunes the logistic baseline on the validation folds and refits it on all development rows.

    Every combination of scaler, C and L1 share is scored by the mean validation
    metric minus ``select_std_penalty`` times its spread across folds; ties go to the
    higher validation accuracy. Scalers are fitted on training rows only.

    With ``baseline_exclude_constant``, settings whose validation predictions are
    constant on any fold (all coefficients shrunk to zero) are not eligible. A constant
    model has an AUC of exactly 0.5 with no spread, so the mean-minus-spread rule would
    otherwise prefer it to any real model with a noisy AUC above 0.5; it is the
    always-Up rule, which is reported separately. If every setting is constant, the
    rule falls back to all of them.

    Returns:
        Validation scores, test probabilities, chosen settings and computational cost.
    """
    rows = []
    mcol = 1 if settings.select_metric == "auc" else 0
    t_tune = time.perf_counter()
    n_fits = 0
    for scaler, C, l1 in product(settings.logreg_scalers, settings.logreg_c, settings.logreg_l1_ratio):
        res = np.full((len(folds), 2), np.nan)
        constant = False
        for f, (tr, va) in enumerate(folds):
            sc = make_scaler(scaler, use_sklearn=settings.use_sklearn).fit(X[tr])
            m = make_logreg(C, l1, use_sklearn=settings.use_sklearn).fit(sc.transform(X[tr]), y[tr])
            n_fits += 1
            pv = m.predict_proba(sc.transform(X[va]))[:, 1]
            constant = constant or bool(np.ptp(pv) == 0)
            res[f] = acc_score(y[va], pv), auc_score(y[va], pv)
        rows.append(dict(scaler=scaler, C=C, l1_ratio=l1, dev_acc=np.nanmean(res[:, 0]),
                         dev_auc=np.nanmean(res[:, 1]), dev_auc_sd=np.nanstd(res[:, 1]),
                         score=selection_score(res[:, mcol], settings.select_std_penalty), constant=constant))
    trials = pd.DataFrame(rows)
    if settings.baseline_exclude_constant and not trials["constant"].all():
        trials = trials[~trials["constant"]]
    best = trials.sort_values(["score", "dev_acc"], ascending=False).iloc[0]
    tune_s = time.perf_counter() - t_tune
    dev = np.arange(n_dev)
    t0 = time.perf_counter()
    sc = make_scaler(best["scaler"], use_sklearn=settings.use_sklearn).fit(X[dev])
    m = make_logreg(best["C"], best["l1_ratio"], use_sklearn=settings.use_sklearn).fit(sc.transform(X[dev]), y[dev])
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_test = m.predict_proba(sc.transform(X[test_idx]))[:, 1]
    pred_s = time.perf_counter() - t0
    cost = dict(parameters=X.shape[1] + 1, tuning_seconds=tune_s, tuning_fits=n_fits, tuning_epochs=np.nan,
                final_seeds=1, final_epochs=np.nan, final_train_seconds_per_seed=train_s, seconds_per_epoch=np.nan,
                train_samples_per_second=n_dev / train_s if train_s > 0 else np.nan,
                inference_seconds=pred_s, total_seconds=tune_s + train_s + pred_s)
    return dict(dev_acc=best["dev_acc"], dev_auc=best["dev_auc"], dev_auc_sd=best["dev_auc_sd"],
                p_test=p_test, p_test_seeds=p_test[None, :], cost=cost,
                params=dict(scaler=best["scaler"], C=float(best["C"]), l1_ratio=float(best["l1_ratio"])))


def sample_configs(space: dict, n: int, rng) -> list[dict]:
    """Draws up to n settings without replacement from the grid of ``space``.

    Transformer settings whose width is not divisible by the number of heads are skipped.
    """
    grid = [dict(zip(space, vals)) for vals in product(*space.values())]
    grid = [g for g in grid if "d_model" not in g or g["d_model"] % g["n_heads"] == 0]
    idx = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
    return [grid[i] for i in idx]


def scale_on(arr: np.ndarray, fit_idx: np.ndarray, *, use_sklearn: bool) -> np.ndarray:
    """Standardises every row with the mean and spread of the ``fit_idx`` rows only."""
    return make_scaler("standard", use_sklearn=use_sklearn).fit(arr[fit_idx]).transform(arr).astype(np.float32)


NETWORKS = ["LSTM", "Transformer", "Transformer-matched"]


def network_inputs(kind: str, X: np.ndarray, Xd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The (summary, daily-token) inputs a network reads.

    The matched-input Transformer reads exactly what the LSTM reads: the summary
    features, one token per day, and no separate context token.
    """
    return (X, X) if kind == "Transformer-matched" else (X, Xd)


def trainer_for(kind: str, settings: ExperimentSettings):
    """The training function of a network kind, with its fixed settings bound."""
    if kind == "LSTM":
        from experiment_lstm import train_lstm
        return train_lstm
    from experiment_transformer import train_transformer
    return partial(train_transformer, train_stride=settings.tf_train_stride,
                   label_smoothing=settings.label_smoothing, warmup_epochs=settings.warmup_epochs,
                   ckpt_average=settings.ckpt_average,
                   use_context_token=settings.use_context_token and kind == "Transformer")


def run_nn(kind, X, Xd, y, folds, n_dev, test_idx, settings: ExperimentSettings, rng) -> dict:
    """Tunes one network on the walk-forward folds, calibrates it, and refits it with several seeds.

    1. For each sampled setting, train on every fold and score every epoch. The epoch
       score is the mean-minus-spread selection score, smoothed over 3 epochs.
    2. Keep the best setting and epoch count; fit a temperature on its validation logits.
    3. Refit on all development rows with ``n_seeds`` seeds and average the calibrated
       test probabilities.

    Inputs are standardised on each fit's training rows only.

    Returns:
        Validation scores, averaged and per-seed test probabilities, chosen settings
        and computational cost.
    """
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is needed to train the neural networks")
    if kind not in NETWORKS:
        raise ValueError(f"Unknown network {kind!r}; expected one of {NETWORKS}")
    preset = settings.preset
    X, Xd = network_inputs(kind, X, Xd)
    train_fn = trainer_for(kind, settings)
    space = settings.lstm_space if kind == "LSTM" else settings.tf_space
    n_trials = preset["lstm_trials" if kind == "LSTM" else "tf_trials"]
    max_epochs = preset["lstm_epochs" if kind == "LSTM" else "tf_epochs"]
    mcol = 1 if settings.select_metric == "auc" else 0
    use_sk = settings.use_sklearn
    best = None
    t_tune = time.perf_counter()
    tune_fits = tune_epochs = 0
    for t, cfg in enumerate(sample_configs(space, n_trials, rng)):
        t0 = time.time()
        m = np.full((max_epochs, len(folds), 2), np.nan)
        val_logits = []
        for f, (tr, va) in enumerate(folds):
            data = dict(X=scale_on(X, tr, use_sklearn=use_sk), Xd=scale_on(Xd, tr, use_sklearn=use_sk))
            hist, stats = train_fn(data, y, tr, [va], cfg, max_epochs, seed=settings.seed + 101 * f)
            tune_fits += 1
            tune_epochs += stats["epochs"]
            val_logits.append(np.stack([h[0] for h in hist]))           # (epochs, len(va))
            for ep, (z,) in enumerate(hist):
                pv = sigmoid(z)
                m[ep, f] = acc_score(y[va], pv), auc_score(y[va], pv)
        score = pd.Series(selection_score(m[:, :, mcol], settings.select_std_penalty)).rolling(
            3, center=True, min_periods=1).mean().values
        ep_best = int(np.nanargmax(score))
        log(f"      {kind} trial {t + 1}/{n_trials} {cfg} -> epoch {ep_best + 1}: dev AUC "
            f"{np.nanmean(m[ep_best, :, 1]):.3f} ± {np.nanstd(m[ep_best, :, 1]):.3f} "
            f"({time.time() - t0:.0f}s)")
        if best is None or score[ep_best] > best["score"]:
            best = dict(score=score[ep_best], cfg=cfg, epochs=ep_best + 1,
                        dev_acc=np.nanmean(m[ep_best, :, 0]), dev_auc=np.nanmean(m[ep_best, :, 1]),
                        dev_auc_sd=np.nanstd(m[ep_best, :, 1]),
                        val_z=np.concatenate([vl[ep_best] for vl in val_logits]),
                        val_y=np.concatenate([y[va] for _, va in folds]))
    tune_s = time.perf_counter() - t_tune
    temperature = fit_temperature(best["val_z"], best["val_y"])
    dev = np.arange(n_dev)
    data = dict(X=scale_on(X, dev, use_sklearn=use_sk), Xd=scale_on(Xd, dev, use_sklearn=use_sk))
    p_seeds, fits = [], []
    for s in range(preset["n_seeds"]):
        hist, stats = train_fn(data, y, dev, [test_idx], best["cfg"], best["epochs"], seed=settings.seed + 7 * s,
                               record_every_epoch=False)
        fits.append(stats)
        p_seeds.append(sigmoid(hist[-1][0] / temperature))
    p_seeds = np.vstack(p_seeds)
    train_s = float(np.mean([f["train_seconds"] for f in fits]))
    eval_s = float(np.mean([f["eval_seconds"] for f in fits]))
    cost = dict(parameters=fits[0]["parameters"], tuning_seconds=tune_s, tuning_fits=tune_fits,
                tuning_epochs=tune_epochs, final_seeds=len(fits), final_epochs=best["epochs"],
                final_train_seconds_per_seed=train_s, seconds_per_epoch=train_s / best["epochs"],
                train_samples_per_second=fits[0]["samples"] / train_s if train_s > 0 else np.nan,
                inference_seconds=eval_s,
                total_seconds=tune_s + sum(f["train_seconds"] + f["eval_seconds"] for f in fits))
    params = dict(best["cfg"], epochs=best["epochs"], temperature=round(temperature, 4))
    return dict(dev_acc=best["dev_acc"], dev_auc=best["dev_auc"], dev_auc_sd=best["dev_auc_sd"],
                p_test=p_seeds.mean(axis=0), p_test_seeds=p_seeds, params=params, cost=cost)
