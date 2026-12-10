# Predicting S&P 500 direction: LSTM replication vs. Transformer

This project replicates D. Duemig, *Predicting stock prices with LSTM Networks* (Stanford CS230), and
extends it with a Transformer encoder. The work is split into two scripts:

- **`replicate_lstm_vs_transformer.py`** downloads the data, trains and evaluates all three models, and saves the
  results (steps 1–6 below).
- **`analyze_results.py`** reads those saved results, without retraining, and runs the trading backtest and
  draws the architecture diagrams (steps 7–8).

The training script keeps the run settings and coordinates these modules:

- `experiment_data.py` loads quotes, builds features and labels, and creates chronological splits.
- `experiment_models.py` fits the logistic baseline and shares tuning and seed averaging across the neural models.
- `experiment_lstm.py` defines and trains the stateful LSTM.
- `experiment_transformer.py` defines and trains the Transformer encoder.
- `experiment_evaluation.py` scores forecasts, estimates uncertainty, and writes result tables.

Both scripts use `experiment_plots.py` to render figures from prepared results.

The task is to predict whether the S&P 500 will be up or down over the next trading month (21 trading
days). The inputs are rolling returns, volatilities and trading volumes.

## What the scripts do

1. **Data.** Downloads daily `^GSPC` quotes from 1980 with `yfinance` and caches them in `./data`.
2. **Features.** Builds the paper's 69 features: summed log returns, volatility and average volume over
   23 look-back windows of 1, 2, 3 and 4k weeks (k = 1…20).
3. **Labels.** Labels each day by the sign of the log return over the next 21 trading days.
4. **Split.** Holds out the last 10% of days as the test set. The rest is tuned with expanding-window
   walk-forward cross-validation, with a 21-day purge gap between training and evaluation data.
5. **Models.** Trains three models on each of the paper's 7 feature-set combinations:
   - **Baseline:** logistic regression (Ridge / Lasso / Elastic Net), with standardisation or min-max
     scaling.
   - **LSTM:** a stateful LSTM, as in the paper, with batch size 1 and memory carried day to day.
   - **Transformer:** a pre-norm encoder over the last *L* days of the same features.
6. **Results table.** Reports dev/test accuracy and test AUC in the layout of the paper's Table 1, next to
   the paper's numbers. Each AUC comes with a 95% moving-block bootstrap confidence interval, and the
   Transformer is compared with each model using paired bootstrap tests.
7. **Backtest.** Turns each model's probabilities into a long-or-cash position in the S&P 500 and
   compares it with buy-and-hold. It reports CAGR, volatility, Sharpe ratio, maximum drawdown and
   bootstrap CIs of the return differences.
8. **Architecture figures.** Draws the LSTM and Transformer that were chosen, with parameter counts.

## Setup

```bash
pip install -r requirements.txt
```

PyTorch for CPU is enough. If PyTorch is missing, only the baseline runs.

## Running

Run the two scripts in order from the same folder: in Spyder, open each one and press **F5**, or run:

```bash
python replicate_lstm_vs_transformer.py   # trains and evaluates; writes ./data and ./results
python analyze_results.py                 # backtest and diagrams from ./results
```

You only need to rerun the first script when you change the models or data. The second takes seconds.

Main settings, at the top of each file:

| Setting | Script | Meaning |
|---|---|---|
| `RUN_MODE` | replicate | `"quick"` (pipeline check; about 75 min on a laptop CPU), `"standard"`, `"full"` |
| `END_DATE` | replicate | `"2019-12-01"` matches the paper's ~10,000 rows; `None` uses data up to today |
| `PURGE_GAP` | replicate | days dropped between training and evaluation data; `0` matches the paper |
| `FEATURE_SETS_TO_RUN` | replicate | subset of the 7 models to run |
| `THRESHOLD_MODE`, `COST_BPS` | analyze | trading rule: rolling-median or fixed 0.5 threshold; cost per switch |
| `ARCH_MODEL_ID` | analyze | which feature-set model's architectures to draw (default 7, all features) |

## Outputs (`./results`)

| File | Contents |
|---|---|
| `results_table.csv` | accuracy, AUC and AUC confidence intervals per model |
| `test_predictions.csv` | daily test-set probabilities for every model |
| `chosen_hyperparameters.csv` | selected settings for each model |
| `backtest_metrics.csv` | return, Sharpe ratio and drawdown of each trading strategy |
| `test_auc_and_accuracy.png`, `roc_model_7.png` | classification results |
| `backtest_equity_curves.png`, `backtest_sharpe.png` | trading results |
| `architecture_comparison.png`, `how_models_read_time.png` | model diagrams |

## Notes on interpretation

- **Accuracy is misleading here.** The test period (2016–2019) has about 70% Up days, so predicting
  "Up" every day scores about 70%. Use AUC and the always-Up line instead.
- **Overlapping labels.** Neighbouring days share most of their 21-day outcome. The ~960 test days
  therefore hold only about 46 independent months, and confidence intervals are wide (about ±0.12 AUC).
- **First quick-mode run.** No model's test AUC was reliably different from 0.5, and the Transformer
  did not beat the LSTM. Both findings agree with the paper's conclusion that price, volume and
  volatility features carry little predictive information about next-month direction.

## Presentation

[`presentation/CS5715_LSTM_vs_Transformer.pptx`](presentation/CS5715_LSTM_vs_Transformer.pptx) is the
CS 5715 final presentation of these results, with speaker notes. Slide 6 maps the model onto the original
Transformer, and slide 12 compares the paper's conditions with this project's.

## How the Transformer relates to "Attention Is All You Need"

The Transformer here is the **encoder half** of the architecture in Vaswani et al. (2017). It uses multi-head
scaled dot-product self-attention and a position-wise feed-forward layer, with residual connections and layer
normalisation. There is no decoder, because the model outputs one probability rather than a sequence.

| | Vaswani et al. (2017), base model | This project |
|---|---|---|
| Structure | Encoder + decoder, 6 layers each | Encoder only, 1–2 layers |
| Attention | Scaled dot-product, 8 heads | Same mechanism, 4 heads |
| Width | d_model 512, feed-forward 2,048 | d_model 32–64, feed-forward 2 × d_model |
| Position information | Sinusoidal (learned embeddings gave near-identical results) | Learned position embeddings |
| Layer normalisation | After each sub-layer | Before each sub-layer (pre-norm) |
| Regularisation | Dropout 0.1, label smoothing | Dropout 0.1–0.3, AdamW weight decay |
| Scale | 65M parameters, 4.5M sentence pairs | ~20k parameters, ~7,000 overlapping daily samples |

## References

- Duemig, D. *Predicting stock prices with LSTM Networks.* Stanford CS230.
  Code: <https://github.com/dduemig/Predicting-stock-prices-with-LSTM-Networks>
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I.
  (2017). *Attention is all you need.* Advances in Neural Information Processing Systems 30.
  <https://arxiv.org/abs/1706.03762>
- Hochreiter, S., & Schmidhuber, J. (1997). *Long short-term memory.* Neural Computation, 9(8), 1735–1780.
