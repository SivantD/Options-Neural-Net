# Feature Engineering

This folder turns the cleaned option data from `data_cleaning/` into model inputs: the features the binomial pricer and the neural networks use, and the scaled target.

**Status:** set up. `feature_engineering.py` has a `build_features()` skeleton. No features are implemented yet.

## Where it fits

```
read_db("tsla")  →  clean_options()  →  build_features()  →  train/test split  →  models
 build_database/     data_cleaning/       features/                                binominal.py, NNs
```

```python
from build_database.read_raw import save_parq, read_db
from data_cleaning.data_cleaning import clean_options
from features.feature_engineering import build_features

save_parq()
clean_df = clean_options(read_db("tsla"))
feat_df = build_features(clean_df)
```

The features live in their own module, not in `binominal.py`, so that the binomial pricer, the direct NN and the hybrid NN all use exactly the same inputs. If each script computed its own features they would drift apart and the model comparison would no longer be fair.

## Input

The cleaned DataFrame from `clean_options()`, or the saved copy at `data/cleaned/tsla_clean.parquet`. It has one row per option (call or put) per quote date. See `data_cleaning/README.md` for the columns.

## Two kinds of features

**1. Row-by-row features (go in `build_features()`).** Each one is computed from a single row, or from data known on that row's `quote_date`. They are safe to compute on the full dataset before the train/test split.

**2. Fitted transforms (do NOT go in `build_features()`).** Anything that learns from the data, such as standard scaling, min-max scaling, or averages across dates. These must be fitted on the **training dates only** and then applied to the test dates. Fitting them on all rows leaks information from the test period into training. They belong in the model code, after the split.

## Planned features

| Feature | Definition | Why |
|---|---|---|
| `is_call` | 1 for calls, 0 for puts | Option type as a number |
| `moneyness` | `strike / underlying_last` | Scale-free strike. Needed because prices are not split-adjusted (see below). |
| `log_moneyness` | `log(strike / underlying_last)` | Symmetric around 0, the usual input for pricing models |
| `T` | `dte / 365` | Time to expiry in years, the unit pricing formulas expect |
| `mid_over_S` | `mid / underlying_last` | Scale-free target. The NN predicts this; multiply by `S` to get a price back. |
| `intrinsic_over_S` | `intrinsic / underlying_last` | Scale-free intrinsic value, a lower bound on the target |
| `r` | Treasury yield for maturity `T` on `quote_date` | Risk-free rate input for the binomial pricer |
| `hist_vol` | Trailing 60-day realized volatility on `quote_date` | Volatility input that does not come from the option prices |

### Possible data sources (in `data/`, not tracked by git)

| File | Contents | Notes |
|---|---|---|
| `data/fed_rates.csv` | Daily Treasury yields: `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3` (2016–2023), as decimals | For `r`. Our `dte` is 7–180 days, so interpolate between 1, 3 and 6 months to match each option's `T`. Check whether the values are already converted to continuous compounding. |
| `data/TSLA_vol.csv` | Daily `Close` and `vol_60d` (2015–2023) | For `hist_vol`. `Close` is **split-adjusted** (about $15 in 2015), unlike `underlying_last` in the option data, so use `vol_60d` but not `Close`. Check that `vol_60d` is trailing (uses only past prices). |
| `data/TSLA_stock.csv` | Daily OHLC and volume (2016–2023) | Has two extra header rows (`Ticker`, `Date`) to skip when reading. |

`data/` is in `.gitignore`, so these files exist only on the machine that created them. Before relying on them, agree with the team on how they are generated, or add the script that builds them.

## Leakage rules

- **No feature may use information from after `quote_date`.** For example, a centered rolling window or next-day prices.
- **Be careful with `iv`.** The vendor's implied volatility is computed from the same option prices the models try to predict, so feeding it in directly can leak the answer. Research question 2 in the main README asks whether IV helps "without target leakage". Agree with the team how IV may be used (for example lagged by a day, or taken from a different contract) before adding it.
- **No quote fields from the same row as inputs.** `bid`, `ask`, `mid`, `last` and `relative_spread` all describe the price being predicted. `intrinsic` and `upper_bound` are fine as inputs because they depend only on `S` and `K`.
- **Fitted transforms only on training dates** (see above).

## Why scale-free features

The option data is not split-adjusted. TSLA split 5-for-1 on 2020-08-31 and 3-for-1 on 2022-08-25, so `strike`, `mid` and `underlying_last` jump by 5× and 3× on those dates. Using ratios to `underlying_last` (moneyness, `mid / S`) keeps the inputs and target on the same scale across the whole sample.

## Output

`build_features(clean_df)` returns a copy of the input with the feature columns added. It never removes rows. Row selection belongs in `data_cleaning/`.

## Open decisions

- Which features the first model version uses.
- How to use `iv`, if at all.
- Whether `r` and `hist_vol` come from the CSVs in `data/`, and how those files are produced.
- How to handle missing `volume` (6.8% of rows) if it becomes a feature.
