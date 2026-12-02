# Winston's basic MLP

Run from the repository root with an environment containing the project dependencies:

```powershell
python -m winston_nn.mlp
```

Or open `winston_nn.ipynb` and run its cells. The CLI and notebook share `mlp.py`.
The default architecture is 9 -> 64 -> 32 -> 1, with ReLU hidden layers and a
linear output. It predicts `mid_over_S`; shared scoring converts this to dollars.
Inputs come from `FEATURES` (currently the six contract/rate inputs and historical
volatility over 20, 60 and 120 days). Current option IV is excluded. This initial
model uses all three volatility windows together, rather than choosing one.

`common.nn_common` supplies the chronological split: training through 2020,
validation in 2021, testing in 2022–2023. Scaling is fitted only on usable training
rows. Missing/nonfinite inputs or targets are excluded, and scoring keeps the same
rows as the feature matrix. Early stopping selects weights by validation MSE.
The default training uses Adam, learning rate 0.001, batch size 256, at most 200
epochs and patience 15. Device selection supports CUDA, Apple MPS and CPU.

For your isolated NVIDIA environment, use:

```powershell
.\.local_gpu\venv\Scripts\python.exe -m winston_nn.mlp
```

The main no-lag experiment is the default. `--experiment lag` adds the shared
`LAG_FEATURES` (previous normalized option price); it does not add IV automatically.

For the second model, add the same contract's previous available IV:

```powershell
python -m winston_nn.mlp --experiment iv_lag1
```

This uses the nine original inputs plus `iv_lag1` (10 -> 64 -> 32 -> 1).
Missing, nonfinite or nonpositive lagged IV rows are excluded only for this model.
Current IV and the lagged option price are not inputs. Previous available IV may
be older than one trading day when observations are missing.
The split and training settings match the first model. Outputs are saved separately
under `data/models/winston_mlp_iv_lag1/`, with separate prediction filenames.
The notebook trains both models and compares validation errors on the same usable
lagged-IV rows; final test scoring remains disabled by default.

Weights, scaler, configuration and loss history go under
`data/models/winston_mlp_no_lag/`; validation predictions go under `data/predictions/`.
Both paths are Git-ignored. To restore a model, use `load_model()`, select
`config['features']` in its saved order, apply the saved scaler, and call `predict()`.

Test scoring is opt-in (`--evaluate-test`, or the separate final notebook cell).
Use it only after choosing model settings on validation data. Ordinary linear
outputs do not enforce positivity or option-price bounds; no predictions are clipped.
