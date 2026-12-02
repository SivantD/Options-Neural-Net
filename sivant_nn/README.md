# sivant_nn: sequence neural networks for option pricing

This folder holds Sivant's neural networks. They estimate a TSLA option's market mid price (as `mid_over_S`) from the option's contract inputs **plus the recent history of the stock**, read as a sequence. Winston's MLP (`winston_nn/`) uses only table features; these models add a learned reading of past stock moves.

This README is the working reference for the folder: what is built, what was decided and why, and what comes next. Update it as the code changes.

## Status

| Part | File | Status |
|---|---|---|
| Stock-history sequences and datasets | `seq_data.py` | ✅ done, tested |
| Training loop, early stopping, save/load | `train_utils.py` | ✅ done, tested |
| Encoders and output heads | `models.py` | ✅ CNN encoder + direct head done, tested (LSTM encoder, vol head planned) |
| Optuna tuning | `tuning.py` | ✅ done, tested (CNN search space) |
| Differentiable pricer for the vol head | `pricing_torch.py` | planned |
| 1D-CNN notebook, historical vol (`no_lag`) | `sivant_1d_cnn_hist_vol.ipynb` | ✅ tuned (75 trials) and tested. ⚠️ Tuned with the old 7 features; see Open items |
| 1D-CNN notebook, lagged IV (`iv_lag1`) | `sivant_1d_cnn_lag_iv.ipynb` | ✅ built, all cells tested with tiny settings; full tuning run not done yet |
| LSTM/GRU notebook | `sivant_lstm.ipynb` | planned |
| Vol-output notebook | `sivant_vol_output.ipynb` | planned |

## The three models

All three share one design: an **encoder** reads the stock-history sequence and summarizes it, and a **head** combines that summary with the contract features to produce the output. Swapping encoders or heads changes only that part, so comparisons isolate one difference at a time.

```
 last `window` days of stock channels          contract features (nc.EXPERIMENTS)
            │                                   (is_call, moneyness, T, r, hist_vol, ...)
   encoder: 1D-CNN or LSTM/GRU                                │
            │                                                 │
     summary vector ────────────────┬─────────────────────────┘
                                    │
                    head: direct  → mid_over_S
                          vol     → σ (softplus) → pricer(S, K, T, r, σ) → mid_over_S
```

| Model | Encoder | Head | Notebook |
|---|---|---|---|
| 1D-CNN | Dilated, causal Conv1D layers + global average pooling | direct | `sivant_1d_cnn.ipynb` (first) |
| LSTM/GRU | Recurrent layers, last hidden state | direct | `sivant_lstm.ipynb` |
| Vol-output | CNN or LSTM (whichever is better, or both) | vol | `sivant_vol_output.ipynb` |

**Why sequences.** The binomial baselines showed that about 99% of the `hist_vol` tree's squared error comes from the volatility input. `hist_vol` is a fixed 60-day average; a sequence encoder can learn its own, more responsive reading of recent volatility.

**Why a vol head.** Outputting σ and pricing it with a formula keeps every prediction a valid option price (within no-arbitrage bounds), makes the learned σ interpretable (plot it against `hist_vol`, `iv_lag1` and `iv`), and gives a clean comparison with the baseline "binomial tree + `hist_vol`": only σ changes. Its limit: it can only fix errors that come from volatility.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Framework | PyTorch | The vol head needs a pricer that gradients pass through; simplest in PyTorch |
| Notebooks | One per model, start to finish | Three separate models; shared code lives in `.py` files here |
| Data, split, features, scoring | From `common/nn_common.py` | Same rows, dates and metrics as Winston's MLP and the baselines |
| Experiments | `no_lag` (shared `FEATURES`), `iv_lag1` (`FEATURES` + `iv_lag1`, rows where it exists; same definition as Winston's lagged-IV MLP), `lag` (`FEATURES` + `mid_over_S_lag1`, not used yet) | `iv_lag1` gives the market's own recent volatility estimate without leaking today's price |
| Split | train 2016–2020, val 2021, test 2022–2023 | Set in `common/nn_common.py` (`TRAIN_END`, `VAL_END`) |
| Tuning | Optuna, **75 trials per model** | Same budget for every model, so comparisons reflect architecture, not effort |
| Tuning metric | Validation MAE of `mid_over_S` | Scale-free; dollar MAE is dominated by expensive 2021 options |
| Final fit | **Option A**: retrain on 2016–2020, early stopping on 2021 | Every model (and the baselines) fitted on the same data |
| Seeds | **One seed (42) for now**, the same seed as tuning, so the final fit reproduces the best trial | Keeps the results simple to explain. Caveat: in the first CNN run, seeds 0/1/2 scored val MAE 0.0075–0.0077 vs 0.0065 for seed 42, so a single seed's score can be optimistic. `fit_final` / `predict_ensemble` remain available for multiple seeds. |
| Window lengths to tune | **20, 40, 60, 85** trading days | 85 is the maximum (see below) |

## Data: `seq_data.py`

### Stock channels
One number per trading day, from split-adjusted prices in `data/TSLA_stock.csv` (`load_stock()`). Choose with `channels=[...]`:

| Channel | Definition |
|---|---|
| `ret` | Daily log return of the close |
| `abs_ret` | Absolute daily log return |
| `range` | `log(high / low)`, intraday range (volatility proxy) |
| `vol_chg` | Daily change in log share volume |

### Windows
- Each window is the last `window` trading days **ending on the quote date** (inclusive), like the `rv_*` features. That day's close is `underlying_last`, so it is known when the option is quoted.
- Stored **once per trading day** (2,037 days), not per option row; each row keeps the position of its day. All options quoted on a day share that day's window.
- **Maximum window: 85 days** (`sd.MAX_WINDOW`). The stock data starts 2015-09-01, 85 trading days before the first quote date (2016-01-04). A longer window raises an error instead of silently dropping rows. For longer windows, download earlier history with `get_stock_div.py` first.

### Scaling (training data only)
- `SeqScaler`: per-channel mean/std over daily values up to `nc.TRAIN_END` (2015-09-02 to 2020-12-31).
- `nc.Scaler`: table features, fitted on the training rows. `is_call` is not scaled.
- Save both with the model: `data.save_scalers(folder)`.

### Datasets and batches
`build_datasets(train, val, test, experiment, window, channels)` returns a `SeqData` with `.train`, `.val`, `.test` (`OptionSeqDataset`) and both scalers. Each batch is a dict:

| Key | Shape | Contents |
|---|---|---|
| `seq` | (batch, window, channels) | Scaled stock window |
| `static` | (batch, n_features) | Scaled features of the experiment |
| `target` | (batch,) | `mid_over_S` |
| `pricer` | (batch, 5) | Raw `underlying_last`, `strike`, `T`, `r`, `is_call` (for the vol head) |

`make_loader(ds, batch_size, shuffle, seed)` builds whole batches at once (a full training epoch of batches takes ~0.02 s). Without shuffling, batches follow `ds.rows`, so predictions line up with `nc.score(ds.rows, preds)` and `nc.save_predictions(...)`.

| Split | Rows, no-lag | Distinct days | Rows, lag |
|---|---|---|---|
| train | 114,827 | 1,254 | 92,674 |
| val | 36,086 | 252 | 29,664 |
| test | 44,530 | 497 | 35,594 |

### Checks
`check_windows(df, window)` asserts that every quote date is a stock trading day, every quote date has a full window, and the raw `ret` windows reproduce the `rv_20d` feature (max gap 1.4e-07), which confirms each window ends on the right day.

## Training: `train_utils.py`

### Model interface
Any `torch.nn.Module` with `forward(seq, static, pricer) -> (batch,)` predicted `mid_over_S`. Direct heads ignore `pricer`; the vol head uses it.

### Functions

| Function | What it does |
|---|---|
| `get_device(prefer=None)` | `cuda`, else Apple GPU `mps`, else `cpu`; `prefer` forces one |
| `train(model, data, config, trial=None)` | AdamW; loss on `mid_over_S`; val MAE after every epoch; early stopping that restores the best epoch's weights; lr halved on plateaus; gradient clipping. With an Optuna `trial`, reports val MAE each epoch and raises `TrialPruned` when Optuna stops it. Returns a `TrainResult` (best val MAE, best epoch, history table with `train_loss`, `train_rmse`, `val_mae`, `val_rmse`, `lr`, `seconds` per epoch). `train_rmse` comes from the MSE loss (NaN with Huber) and runs slightly high because it averages over the epoch with dropout on. |
| `predict(model, ds)` | NumPy predictions in the order of `ds.rows`, for `nc.score()` / `nc.save_predictions()` |
| `predict_ensemble(models, ds)` | Average prediction of several models (the seeds of a final fit) |
| `compare(rows, preds)` | Several models' predictions (`{name: mid_over_S}`) on identical rows: `overall` (MAE × S, $ mean error / MAE / RMSE, within spread = bid ≤ price ≤ ask, within $1 of the mid), `by_type` (calls / puts) and `by_dte` (0–14, 14–30, 30–60, 60–180 days) tables |
| `fit_final(build_fn, data, config, seeds)` | Option A final fit with several seeds: trains the chosen settings once per seed, prints the mean and spread of val MAE (not used while we stay on one seed) |
| `save_run(name, model, data, config, result)` | Writes `runs/<name>/`: `model.pt`, `run.json` (settings, data settings, split dates, result), `history.csv`, both scalers |
| `load_run(name, build_fn)` | Rebuilds the model with `build_fn(config)` and loads the weights |

### Settings (`DEFAULTS`)
A config only lists what it changes; unknown keys are ignored, so one dict can hold model, data and training settings.

| Setting | Default | Notes |
|---|---|---|
| `lr`, `weight_decay` | 1e-3, 1e-5 | AdamW |
| `batch_size` | 512 | |
| `max_epochs`, `patience`, `min_delta` | 100, 10, 0 | Early stopping on val MAE |
| `lr_factor`, `lr_patience` | 0.5, 4 | ReduceLROnPlateau on val MAE (`lr_patience=0` turns it off) |
| `loss`, `huber_delta` | `'mse'`, 1.0 | Loss is computed in **percent of S** (error × 100), so `huber_delta=1` means 1% of S |
| `grad_clip` | 1.0 | Max gradient norm (0 = off) |
| `seed` | 42 | Batch order; call `nc.set_seed()` before building the model for repeatable starting weights |
| `device` | None | None = `get_device()` |

**Selection metric.** Early stopping, the lr schedule, Optuna and `TrainResult.best_val_mae` all use plain **val MAE of `mid_over_S`**, the tuning metric. The training loss (MSE or Huber) is only what the optimizer minimizes.

### Notes from testing
- Datasets are moved to the device once (`DeviceData`), so batches never copy from the CPU.
- Same seed gives exactly the same result (checked on CPU).
- **CPU vs Apple GPU:** for a tiny placeholder MLP the CPU was faster (0.06 s vs 0.39 s per epoch), but for the real CNN the Apple GPU (`mps`) is ~17× faster (see Models). Keep the default `device=None`, which picks `mps`.
- Optuna pruning works with `MedianPruner` (2 of 6 test trials stopped early).

## Models: `models.py`

`build(config)` returns a fresh, untrained `OptionNet(encoder, head)`; it is the `build_fn` for `train_utils.fit_final`, `load_run` and tuning. The config must include the input sizes: `{**models.data_dims(data), ...}`. Unknown keys (training settings) are ignored.

| Part | What it does |
|---|---|
| `CNNEncoder` | Stack of `CausalConvBlock`s with dilation 1, 2, 4, ... then pooling over time. Input `(batch, window, channels)` → `(batch, out_dim)`. |
| `CausalConvBlock` | Left-padded (causal) dilated `Conv1d` + activation + dropout, with a residual connection (1×1 conv when channel counts differ). The output at day t uses only days ≤ t. |
| `DirectHead` | MLP on `[encoder summary, static features]` → `mid_over_S`. Ignores `pricer`. |
| `OptionNet` | Encoder + head with the `forward(seq, static, pricer)` interface. |
| `count_parameters(model)` | Trainable parameter count. |

### Settings (`MODEL_DEFAULTS`)

| Setting | Default | Notes |
|---|---|---|
| `encoder`, `head` | `'cnn'`, `'direct'` | `'lstm'` and `'vol'` planned |
| `activation`, `dropout` | `'gelu'`, 0.1 | Shared by encoder and head |
| `filters` | 16 | Channels per conv layer |
| `conv_layers` | 3 | Layer i has dilation 2^i |
| `kernel_size` | 3 | |
| `pool` | `'avg'` | `'avg'` (mean over the window), `'last'` (last day only) or `'both'` (concatenated) |
| `head_size`, `head_layers` | 32, 1 | Hidden units and layers in the head |

**Receptive field** = 1 + Σ (kernel_size − 1) · 2^i: how many days one conv output sees. Defaults: 15 days; 4 layers × kernel 5: 61 days. With `pool='avg'` the model still uses the whole window (it averages features from every day); with `pool='last'` it only sees the last receptive field.

### Notes from testing
- Causality verified: changing day t leaves the conv features of all earlier days unchanged.
- Sizes: 793 parameters (2 layers × 8 filters) to 24,545 (4 layers × 32 filters × kernel 5, `pool='both'`, 2 × 64 head). Defaults: 2,465.
- **Speed (training set, 114,827 rows):** defaults 16.3 s/epoch on CPU vs **0.97 s on `mps`**; largest search setting with batch 256: 30.7 s vs **1.8 s**. Tune on `mps`.
- First run with defaults (not tuned, window 60, `ret` only): best val MAE 0.00808 × S at epoch 3, stopped at epoch 11. Val dollar MAE $6.61 (placeholder MLP: 0.0084–0.0089 × S). Validation stops improving after a few epochs, so overfitting control (dropout, weight decay, smaller models) matters in tuning.

## Tuning: `tuning.py`

Each trial: Optuna suggests settings → `models.build()` → `train_utils.train(..., trial=trial)` on 2016–2020 with early stopping on 2021 → the best val MAE of `mid_over_S` is the trial's score. The test set is never used.

| Function | What it does |
|---|---|
| `tune(model_type, experiment, channels, n_trials=75, base_config=None)` | Runs or **resumes** a study until it has `n_trials` finished trials (completed + pruned; failed trials don't count). Prints one line per trial. Returns the Optuna study. |
| `best_config(study)` | Full config of the best trial (fixed + tuned + data settings), ready for `fit_final(models.build, data, config)` |
| `trials_table(study)` | One row per trial, best first: val MAE, state, settings, seconds, epochs, parameter count |
| `load_study(name)` | Reloads a saved study |
| `SEARCH_SPACES` | `'cnn'` → `suggest_cnn` (the LSTM search space will be added here) |

**Setup:**
- **Sampler:** TPE (Optuna's default; picks new settings based on earlier trials), seeded with `seed + trials so far`. A fresh study is repeatable, and a resumed one draws new settings. (Without the offset, a resumed study repeated its first trials' settings exactly; caught in testing.)
- **Pruner:** `MedianPruner`: from trial 11 on, after epoch 5, a trial is stopped when its val MAE is worse than the median of earlier trials at the same epoch.
- **Fixed per trial** (`TRIAL_DEFAULTS`): `max_epochs=100`, `patience=10`; `base_config` adds more (e.g. `{'loss': 'huber'}`).
- **Datasets** are built once per window length and reused across trials.
- **Storage:** `runs/optuna.db` (SQLite). Study names are `<model>_<experiment>_<channels>`, e.g. `cnn_no_lag_ret`.
- **Failed trials:** a trial whose loss becomes NaN/inf is marked FAIL instead of stopping the study.

**Tested:** run, resume (new settings on resume), reload, and `best_config()` reproduces the best trial's val MAE exactly when retrained with the same seed.

## Workflow in each notebook

```python
import sys; sys.path.insert(0, '..')
from common import nn_common as nc
import seq_data as sd

nc.set_seed()
df = nc.load_data()
train, val, test = nc.split_data(df)
data = sd.build_datasets(train, val, test, experiment='no_lag', window=60, channels=['ret'])
```

1. **Build tensors and datasets** (`seq_data.py`). Build once per window length and reuse across trials.
2. **Tune** with Optuna: 75 trials, train on 2016–2020, early stopping and selection on 2021. Bad trials are stopped early (pruning). Every trial is saved.
3. **Final fit** with the best settings (Option A), one seed (42).
4. **Test once** on 2022–2023: `nc.score()`, `nc.save_predictions()`, compared on the same rows with the baselines (`nc.add_baselines()`) and Winston's MLP. Report overall, calls vs puts, and by days to expiry.

## Planned search spaces

| Setting | Range | Models |
|---|---|---|
| Learning rate | 1e-4 to 3e-3, log scale | all |
| Weight decay | 1e-6 to 1e-3, log scale | all |
| Dropout | 0 to 0.3 | all |
| Window length | 20, 40, 60, 85 | all |
| Head size | 16, 32, 64 | all |
| Batch size | 256, 512, 1024 | all |
| Filters per layer | 8, 16, 32 | CNN |
| Conv layers | 2 to 4 (dilation 1, 2, 4, 8) | CNN |
| Kernel size | 3, 5 | CNN |
| Hidden size | 8 to 64 | LSTM/GRU |
| Recurrent layers | 1 to 2 | LSTM/GRU |
| Cell type | GRU, LSTM | LSTM/GRU |
| Minimum σ | to decide | vol head |

## Rules

- **The test set (2022–2023) is used once per model**, after tuning and the final fit are fixed. If something changes after seeing test results, say so in the write-up.
- **Anything fitted uses training dates only**: both scalers, and nothing tuned on test.
- **No same-day `iv` as an input** (it is backed out of the target). Same-day `iv` may be a training *label* for the vol head, never an input. `iv_lag1` is allowed in the lag experiment.
- **Compare models on identical rows**: the same split and, for the lag experiment, only rows where the lag exists.
- **Keep models small.** Every option on a day shares one stock window, so training has only ~1,254 distinct sequences, not 114,827. Overfitting is the main risk; dropout and weight decay are tuned for that reason.

## Outputs

| What | Where | In git? |
|---|---|---|
| Trained runs (weights, scalers, settings, training history) | `sivant_nn/runs/<name>/` | no (in `.gitignore`) |
| Optuna studies | `sivant_nn/runs/` (SQLite) | no |
| Predictions | `data/predictions/<model>_<split>.parquet` via `nc.save_predictions()` | no (`data/` is ignored) |

## Open items

- **`hist_vol` CNN was tuned on old features.** Its study (`cnn_no_lag_ret`) ran with the earlier 7 features (`hist_vol`); `FEATURES` now has `hist_vol_20/60/120` (9 features, and `hist_vol_120` is missing on 1,713 early-2016 rows, which are dropped). The saved final run and any re-run use the new features with the old tuned settings. Re-tune under a new study name to make them consistent.

- Minimum σ (and its starting value, ~0.55) for the vol head.
- Black-Scholes vs a PyTorch binomial tree inside the vol head: start with Black-Scholes; switch if put errors are clearly worse than call errors.
- Loss: MSE vs Huber on `mid_over_S` (make it a setting and compare).
- Which stock channels to use: start with `ret`, try adding `range`.
- Device for tuning (CPU vs `mps`): decide after timing the real CNN.
