# Predicting S&P 500 direction: LSTM replication vs. Transformer

This project replicates D. Duemig, *Predicting stock prices with LSTM Networks* (Stanford CS230), and
compares the paper's stateful LSTM with a Transformer encoder and a logistic-regression baseline. The task is
to predict whether the S&P 500 will be up or down over the next 21 trading days from rolling returns,
volatilities and trading volumes.

The code is the modular version of `legacy/stock_lstm_transformer_v2.py`, the script that produced the
presentation's results. With the same data, settings and library versions it produces identical results;
the regression tests in `tests/` check this.

## Method fixes (December 2026)

Two changes to the presentation's method, both on by default. Neither changes the LSTM's or the
Transformer's results; `tests/test_fixes.py` checks this bit for bit.

1. **The baseline can no longer be a constant.** Settings were chosen by mean validation AUC minus half its
   spread across folds. A logistic regression whose L1 penalty shrinks every coefficient to zero predicts
   the same probability every day: its AUC is exactly 0.5 with no spread, so the rule preferred it to any
   real model with a noisy AUC above 0.5. In the presentation's run this happened on all seven feature
   sets, so the "baseline" was the always-Up rule. Settings that predict a constant on any validation fold
   are now excluded (unless every setting does). Set `BASELINE_EXCLUDE_CONSTANT = False` to reproduce the
   presentation.
2. **Matched-input ablation.** The LSTM reads the 69 summary features; the Transformer reads raw daily
   channels plus a context token, so a difference between them could come from the inputs rather than the
   architecture. `Transformer-matched` is the same Transformer reading exactly the LSTM's inputs (one
   summary-feature token per day, no context token). It draws its settings from its own random generator,
   so adding it leaves every other result unchanged. Set `RUN_MATCHED_TRANSFORMER = False` to skip it.

## Repository layout

| File | Contents |
|---|---|
| `run_experiment.py` | **Run this.** Settings at the top; trains, evaluates and analyses everything |
| `experiment_config.py` | All settings (`ExperimentSettings`), run-mode presets, constants |
| `experiment_data.py` | Price download and cache, features, labels, chronological splits, Transformer windows |
| `experiment_models.py` | Logistic baseline; tuning, temperature scaling and multi-seed refits of the networks |
| `experiment_lstm.py` | Stateful LSTM (the paper's model) |
| `experiment_transformer.py` | Transformer encoder over daily channels plus a context token |
| `torch_runtime.py` | PyTorch device selection and seeding |
| `experiment_evaluation.py` | AUC, accuracy, calibration scores, bootstrap intervals, result tables |
| `experiment_backtest.py` | Calibration table, long-or-cash backtest, random-signal check, trend rule |
| `experiment_cost.py` | Stage timings, `run_info.txt`, computational-cost report |
| `experiment_plots.py` | All figures |
| `experiment_compat.py` | scikit-learn and SciPy, with NumPy fallbacks when they are missing |
| `tests/` | Regression, data-leakage and chronological-split tests |
| `tools/compare_runs.py` | Checks that two result folders hold the same results |
| `tools/pin_requirements.py` | Pins `requirements.txt` to the installed versions |
| `legacy/` | `stock_lstm_transformer_v2.py` (reference for the tests) and the first version in `legacy/v1/` |
| `presentation/` | Final presentation |

## Setup

Use a separate environment with the pinned versions. In the Anaconda Prompt:

```bash
conda create -n cs5715 python=3.12.7
conda activate cs5715
pip install -r requirements-dev.txt
conda install spyder-kernels
```

In Spyder, choose **Tools → Preferences → Python interpreter → Use the following interpreter** and select the
`python.exe` of the `cs5715` environment, then restart the kernel. This avoids mixing packages from Spyder's
own Python with the project's.

`requirements.txt` pins the versions recorded by the run behind the presentation (NumPy, pandas,
scikit-learn, PyTorch). SciPy, Matplotlib and yfinance were not recorded by that run; `run_info.txt` records
them now, and `python tools/pin_requirements.py` pins them in the current environment. The default `torch`
wheel on Windows runs on the CPU, which is all this project needs. Without PyTorch only the baseline runs.

## Reproducing the results

1. Open `run_experiment.py` in Spyder and press **F5** (or run `python run_experiment.py`). The defaults are
   the presentation's run (`RUN_MODE = "quick"`, all seven feature sets, seed 42) plus the two method fixes.
   It takes about 35–40 minutes on a laptop CPU; without the matched Transformer, about 25.
2. The first run downloads `^GSPC` from Yahoo Finance (1980-01-01 to 2019-12-01, end date exclusive) and
   caches it in `./data`. Later runs, and the legacy script, read the same cache. `run_info.txt` records the
   cache file's SHA-256 checksum, so you can tell whether two runs used the same snapshot.
3. Results go to `./results_modular`. To redo only the analysis (backtest, calibration, figures) from saved
   predictions, set `ANALYSIS_ONLY = True`.

Other settings, with their meaning, are in `experiment_config.py` (`ExperimentSettings`). The most useful:

| Setting | Meaning |
|---|---|
| `run_mode` | `"quick"` (presentation), `"standard"` (4 folds, 5 seeds), `"full"` (5 folds, 10 seeds; slow) |
| `end_date` | `"2019-12-01"` matches the paper's ~10,000 rows; `None` uses data up to today |
| `purge_gap` | rows dropped between training and evaluation data (21 = the label horizon) |
| `volume_feature` | `"relative"` (volume relative to its 1-year average) or `"raw"` (the paper's) |
| `threshold_mode`, `cost_bps` | trading rule: rolling-median or fixed 0.5 threshold; cost per switch |

## Checking that the modular code matches the original

**Tests.** Install `requirements-dev.txt`, then from the repository folder:

```bash
pytest tests                 # everything; several minutes with PyTorch
pytest tests -m "not slow"   # skip the two end-to-end runs
```

| Test file | What it checks |
|---|---|
| `tests/test_regression.py` | Exact equality with `legacy/stock_lstm_transformer_v2.py`: features, labels and splits; every score; the baseline, LSTM and Transformer on **each of the seven feature sets** (tuning, temperature scaling and multi-seed refits); calibration and backtest; and a full end-to-end run of both scripts that must write identical result files |
| `tests/test_leakage.py` | No information from after date t is used at t: features and labels under perturbation of later prices, scalers fitted on training rows only, models unaffected by test-period and purged labels, Transformer windows ending on the forecast date, trading positions and the trend rule using only past data |
| `tests/test_splits.py` | The test set is the final block; folds are chronological, contiguous and expanding; purge gaps hold; no training label's 21-day window reaches an evaluation row |
| `tests/test_fixes.py` | The baseline never predicts a constant (and falls back correctly), the matched Transformer reads the LSTM's inputs without a context token and trains on every feature set, and a run with both fixes reproduces the legacy LSTM and Transformer results bit for bit |

The tests use small synthetic prices, so they run without a download. Tests that train networks are skipped
when PyTorch is not installed.

**Real data.** If you have results from the legacy script (`results_v2`), run `run_experiment.py` with the
same settings and compare the two folders:

```bash
python tools/compare_runs.py results_v2 results_modular --learners LSTM Transformer
```

With the method fixes on (the default), compare only the LSTM and Transformer: they must match exactly,
while the baseline and the matched Transformer are new. With both fixes off, compare everything (drop
`--learners`). Only wall-clock timings are ignored. Exact matches need the same
machine and library versions, because floating-point results can differ slightly across CPUs and versions.

## Outputs (`./results_modular`)

| File | Contents |
|---|---|
| `results_table.csv` | dev and test accuracy, test AUC with 95% bootstrap intervals, per feature set and model |
| `auc_differences.csv` | paired bootstrap tests of test-AUC differences between learners |
| `seed_results.csv`, `test_predictions_by_seed.csv` | test AUC and probabilities of every training seed |
| `test_predictions.csv` | daily test probabilities, averaged over seeds |
| `chosen_hyperparameters.csv` | selected settings, epochs and temperature |
| `calibration.csv` | log loss, Brier score and calibration error |
| `backtest_metrics.csv`, `backtest_differences.csv`, `backtest_seeds.csv` | trading results and bootstrap intervals |
| `random_signal_test.csv` | share of matched random signals that do at least as well |
| `computational_cost.csv`, `stage_timings.csv` | parameters, tuning and training time, speed |
| `run_info.txt` | hardware, library versions, price-data checksum, run settings |
| `*.png` | classification, calibration, backtest, architecture and cost figures |

## Notes on interpretation

- **Accuracy is misleading here.** About 70% of the test period's (2016–2019) days are Up, so predicting
  "Up" every day scores about 70%. Use AUC and the always-Up line instead.
- **Overlapping labels.** Neighbouring days share most of their 21-day outcome, so the ~960 test days hold
  only about 46 independent months and the intervals are wide.
- **Seeds matter.** A single training run can look far better or worse than the average of several seeds;
  the results report both.

## How the Transformer relates to "Attention Is All You Need"

The Transformer here is the **encoder half** of the architecture in Vaswani et al. (2017): multi-head scaled
dot-product self-attention and a position-wise feed-forward layer, with residual connections and layer
normalisation. There is no decoder, because the model outputs one probability rather than a sequence.

| | Vaswani et al. (2017), base model | This project |
|---|---|---|
| Structure | Encoder + decoder, 6 layers each | Encoder only, 1 layer |
| Tokens | Words | Last 20 or 60 days of daily channels, plus one context token from the summary features |
| Attention | Scaled dot-product, 8 heads | Same mechanism, 2–4 heads |
| Width | d_model 512, feed-forward 2,048 | d_model 16–32, feed-forward 2 × d_model |
| Position information | Sinusoidal | Sinusoidal |
| Layer normalisation | After each sub-layer | Before each sub-layer (pre-norm) |
| Training | Label smoothing 0.1, warmup then inverse-square-root learning rate, checkpoint averaging | The same three, plus AdamW weight decay |
| Scale | 65M parameters, 4.5M sentence pairs | about 3,000–10,000 parameters, a few hundred independent months |

## Data terms

Prices come from Yahoo Finance through `yfinance`. The library is open source, but the data are subject to
Yahoo's terms, so this repository shares the download procedure rather than the price file.

## References

- Duemig, D. *Predicting stock prices with LSTM Networks.* Stanford CS230.
  Code: <https://github.com/dduemig/Predicting-stock-prices-with-LSTM-Networks>
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I.
  (2017). *Attention is all you need.* Advances in Neural Information Processing Systems 30.
  <https://arxiv.org/abs/1706.03762>
- Hochreiter, S., & Schmidhuber, J. (1997). *Long short-term memory.* Neural Computation, 9(8), 1735–1780.
