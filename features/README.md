# Feature Engineering

This folder turns the cleaned option data from `data_cleaning/` into model inputs: the features the binomial pricer and the neural networks use, and the scaled target.

**Status:** the planned features below are implemented in `build_features()`, along with the target `mid_over_S`. The exception is `r`, which `clean_options()` adds during cleaning; `build_features()` uses it as is. Model code should take its columns from the module constants rather than retyping them:

```python
from features.feature_engineering import TARGET, FEATURES, LAG_FEATURES
X = feat_df[FEATURES]                  # main no-lag models
X_lag = feat_df[FEATURES + LAG_FEATURES]  # lag experiment
# CANDIDATE_FEATURES: built, not yet chosen for a model
y = feat_df[TARGET]
```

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
| `mid_over_S_lag1` | `mid / underlying_last` for the same contract (`expire_date`, `strike`, `option_type`) on its previous `quote_date` in the data | Yesterday's scale-free price, known before today's quote. NaN when the contract has no earlier row (e.g. it was outside the ATM window): 19.2% of rows. Of the rest, 66.2% come from the previous trading day; the others are older, up to 115 trading days. Only for the lag experiment, not the main no-lag models (see the main README). |
| `intrinsic_over_S` | `intrinsic / underlying_last` | Scale-free intrinsic value, a lower bound on the target |
| `r` | **Added in cleaning** by `add_risk_free_rate()` in `data_cleaning/data_cleaning.py`, from `parquet/market_data/fed_rates.parquet`: continuously compounded Treasury yield on `quote_date`, linear in `dte` between the 1-, 3- and 6-month yields (30, 90 and 180 days), 1-month yield under 30 days | Risk-free rate input for BSM and the binomial pricer |
| `hist_vol_20`, `hist_vol_60`, `hist_vol_120` | Annualized rolling standard deviation of 20, 60, or 120 daily log returns from split-adjusted stock closes, shifted by one trading day | Historical volatility inputs, excluding the quote day return |
| `hist_vol` | Alias of `hist_vol_60` | Compatibility with existing binomial and BSM code |

**Target:** `mid_over_S = mid / underlying_last`. The NN predicts this; multiply by `S` to get a price back. It is not a feature: anything computed from the same row's `mid`, `bid` or `ask` leaks the target.

### Data sources

| File | Contents | Notes |
|---|---|---|
| `parquet/market_data/fed_rates.parquet` (tracked by git) | Daily Treasury yields 2012–2023: raw percent (`DGS1MO`, …) and continuously compounded decimals (`DGS1MO_cc_proxy`, …) | Source of `r`, read by `add_risk_free_rate()` during cleaning. |
| `data/fed_rates.csv` | The same yields for 2016–2023, continuously compounded, from `get_stock_div.py` | No longer used: `r` comes from the parquet above. |
| `data/TSLA_vol.csv` | Legacy daily `Close` and `vol_60d` export | No longer read by feature engineering; historical volatility is computed from the stock CSV. |
| `data/TSLA_stock.csv` | Daily split-adjusted OHLC and volume | Source for historical volatility and stock-history features. Has two extra header rows (`Ticker`, `Date`) to skip when reading. |

`data/` is in `.gitignore`, so the CSVs exist only on the machine that created them. `build_raw/get_stock_div.py` rebuilds them (it downloads from Yahoo Finance and FRED).

## Candidate features

Further features that could be built. This list is for **creating** possible features. Choosing which ones the models use is a separate task.

Leakage column: **safe** = uses only `S`, `K`, dates or past data. **care** = see the note in the row and the leakage rules below.

### 1. Contract and time (from the cleaned data only)

| Feature | Definition | Why | Leakage |
|---|---|---|---|
| `sqrt_T` | `sqrt(T)` | Option value and uncertainty grow with √T, not T | safe |
| `is_monthly` | Expiry is the standard third-Friday monthly expiry | Monthly and weekly expiries differ in liquidity and pricing | safe |
| `trading_days_to_expiry` | NYSE trading days between `quote_date` and `expire_date` | `dte` counts calendar days, including weekends and holidays | safe |
| `day_of_week` | Weekday of `quote_date` | Friday quotes lose a weekend of time value by Monday | safe |

### 2. Rates and forward price (needs `r`) — implemented

Built by `build_features()` and listed in `CANDIDATE_FEATURES`, not in `FEATURES`, until the team picks them for a model.

| Feature | Definition | Why | Leakage |
|---|---|---|---|
| `discount` | `exp(-r * T)` | Present value of $1 at expiry | safe |
| `fwd_log_moneyness` | `log(K / (S * exp(r * T)))` | Moneyness against the forward price, the standard input in pricing models | safe |
| `term_spread` | `DGS6MO - DGS1MO`, continuously compounded (`*_cc_proxy` columns of `parquet/market_data/fed_rates.parquet`) | Slope of the short end of the rate curve | safe |

### 3. Stock history (from `data/TSLA_stock.csv` or `underlying_last`, past data only)

**Implemented:** `ret_1d`, `ret_5d`, `ret_21d`, `rv_10d`, `rv_20d`, `vol_ratio` and `vol_scaled_moneyness`, listed in `CANDIDATE_FEATURES`. The first six use the split-adjusted `Close` in `data/TSLA_stock.csv` (from 2015-09-01, so even the 60-day window behind `vol_ratio` is full on the first quote date). Their windows **end on `quote_date`**, which is safe: that day's close is the same price as `underlying_last` (median gap 0 after the split adjustment, largest 4.8% on 2020-12-18, TSLA's S&P 500 inclusion day). `hist_vol` ends one day earlier, so `rv_*` and `hist_vol` are offset by one day.

| Feature | Definition | Why | Leakage |
|---|---|---|---|
| `ret_1d`, `ret_5d`, `ret_21d` | Trailing log returns of the stock over 1, 5 and 21 trading days | Recent momentum or crashes move option prices | safe if trailing |
| `rv_10d`, `rv_20d` | Trailing realized volatility: annualized (√252) std of daily log returns, like `hist_vol` | Short windows react faster to changes in volatility | safe if trailing |
| `vol_ratio` | `rv_10d / rv_60d`, with `rv_60d` on the same end-on-`quote_date` window (not `hist_vol`) | Whether volatility is rising or falling | safe if trailing |
| `parkinson_vol`, `garman_klass_vol` | Volatility from daily open/high/low/close | More precise than close-to-close volatility. These use price ratios, so the split adjustment in the CSV doesn't affect them. | safe if trailing |
| `drawdown_52w` | `S / (52-week high) - 1` | How far the stock is below its recent high | safe if trailing |
| `log_stock_volume` | `log` of daily share volume | Overall trading activity in the stock | safe if from the previous day, care if same day |
| `vol_scaled_moneyness` | `log(K / S) / (hist_vol * sqrt(T))` | Distance of the strike from the stock price in standard deviations. Comparable across calm and volatile periods. | safe |

Returns and the 52-week high must use split-adjusted prices (the CSV `Close`, not `underlying_last`), or the split dates show up as -80% and -67% returns.

### 4. Market-wide (needs outside data)

| Feature | Source | Why | Leakage |
|---|---|---|---|
| `vix` | VIX index, for example FRED series `VIXCLS` | Overall market fear level | safe (same-day close is public market data) |
| `qqq_ret_5d`, `qqq_rv_20d` | QQQ archives in `raw_zips/` | Tech-market moves and volatility | safe if trailing |

### 5. Events (needs outside data)

| Feature | Source | Why | Leakage |
|---|---|---|---|
| `days_to_earnings` | TSLA earnings dates | Option prices rise ahead of earnings | safe (earnings dates are announced in advance) |
| `spans_earnings` | 1 if an earnings date falls between `quote_date` and `expire_date` | Likely the largest single driver of TSLA option prices beyond the basics | safe |

### 6. Option-market information

**Implemented:** `iv_lag1`, listed in `CANDIDATE_FEATURES`. It is the vendor `iv` of the same contract (`expire_date`, `strike`, `option_type`) on its previous `quote_date` in the data, built with `lag_by_contract()` like `mid_over_S_lag1`, so it is missing on the same rows (19.2%) and is just as often older than one trading day (see `mid_over_S_lag1` above). IVs of 0 or below would be treated as missing; the cleaned data currently has none. On average it is 2.9 vol points from the same-day `iv`. The binomial tree uses it as the volatility of its lag model (`python -m model.binomial_tree`). Being a lag, it belongs only in the lag experiment, not the main no-lag models.

**Implemented:** `atm_iv_lag1`, listed in `CANDIDATE_FEATURES` and used by the `atm_iv_lag1` and `iv_lag1_atm` experiments (`common/nn_common.py`). For an option quoted on day *t* with expiry *E*, it is the **at-the-money IV of expiry *E* on the previous quote date in the data** (normally the previous trading day). Built by `atm_iv_lag1()` from `atm_iv_curve()`: per strike, the call and put IVs are averaged; the ATM IV is interpolated linearly in log(K/S) to K = S (flat beyond the quoted strikes). If expiry *E* wasn't quoted on the previous date (2.3% of date/expiry pairs, e.g. newly listed expiries), the previous date's ATM IVs are interpolated in days to expiry. Missing only on the first quote date. **No leakage:** only the previous date's quotes are used; a test confirms that changing a day's own `iv` values leaves that day's `atm_iv_lag1` unchanged. Unlike `iv_lag1` it is always one day old and exists for strikes that are new today (after a big stock move, `iv_lag1` can be weeks old, e.g. 9 March 2021). On average it is 2.7 vol points from same-day `iv` (2.4 on rows that also have `iv_lag1`, where `iv_lag1` is 2.9). Black-Scholes / tree at `atm_iv_lag1`: val 2021 MAE × S 0.00275 vs 0.00317 at `iv_lag1` (same rows); `nc.add_baselines()` adds the tree as `bin_atm_iv_lag1`.

| Feature | Leakage-safe version | Why | Leakage |
|---|---|---|---|
| `iv_lag1` | Same contract's IV on its previous quote date in the data (**implemented**, see above) | Market volatility expectation without using today's price | care: never use same-day `iv`; lag experiment only |
| `atm_iv_lag1` | Previous day's ATM IV for the same expiry (**implemented**, see above) | Same as above, available for every strike and always one day old | care: previous day only |
| `iv_term_slope_lag1`, `iv_skew_lag1` | Previous day's ATM IV at long vs short expiries, and OTM put vs call IV | Shape of the market's volatility expectations | care: previous day only |
| `log1p_volume`, `volume_missing` | `log(1 + volume)` and a flag for missing volume (6.8% of rows) | Trading activity in the contract | care: not a price, but only known at end of day |

The raw parquet also has vendor greeks (`c_delta`, `c_gamma`, `c_vega`, `c_theta`, `c_rho` and the put versions). They are computed from same-day IV, so they carry the same leakage risk as `iv`. Leave them out, or use only previous-day values.

### 7. Model-based (for the hybrid NN)

| Feature | Definition | Why | Leakage |
|---|---|---|---|
| `bs_price_over_S` | Black-Scholes price using `hist_vol` and `r`, divided by `S` | A simple model price for the NN to correct | safe |
| `bs_delta` | Black-Scholes delta using `hist_vol` and `r` | Sensitivity to the stock price, without using IV | safe |
| `binomial_price_over_S` | The binomial pricer's output divided by `S` | Input for the hybrid model (benchmark price + NN correction). Produced by `binominal.py`, not by `build_features()`. | safe if the pricer uses only safe inputs |

TSLA pays no dividends, so there is no dividend feature. Add one (for example dividend yield) if AAPL or QQQ are added later.

### Priority

The candidates with the best value for the effort:
- `fwd_log_moneyness` and `vol_scaled_moneyness`: cheap to compute and standard in pricing
- `atm_iv_lag1`: now built (see above); together with `iv_lag1` it is the leakage-safe way to test research question 2
- `spans_earnings`: earnings are a major driver of TSLA option prices

## Leakage rules

- **No feature may use information from after `quote_date`.** For example, a centered rolling window or next-day prices.
- **Be careful with `iv`.** The vendor's implied volatility is computed from the same option prices the models try to predict, so feeding it in directly can leak the answer. Research question 2 in the main README asks whether IV helps "without target leakage". Current use: `iv_lag1` (the previous quote date's IV) is the lag model's input. Same-day `iv` appears only in `model/binomial_tree.py` as a diagnostic, to measure how much of each tree's error comes from its volatility input; it is never a model input or baseline. Agree with the team before using IV any other way (for example taken from a different contract on the same day).
- **No quote fields from the same row as inputs.** `bid`, `ask`, `mid`, `last` and `relative_spread` all describe the price being predicted. `intrinsic` and `upper_bound` are fine as inputs because they depend only on `S` and `K`.
- **Fitted transforms only on training dates** (see above).

## Why scale-free features

The option data is not split-adjusted. TSLA split 5-for-1 on 2020-08-31 and 3-for-1 on 2022-08-25, so `strike`, `mid` and `underlying_last` jump by 5× and 3× on those dates. Using ratios to `underlying_last` (moneyness, `mid / S`) keeps the inputs and target on the same scale across the whole sample.

## Output

`build_features(clean_df)` returns a copy of the input with the feature columns added. It never removes rows. Row selection belongs in `data_cleaning/`.

## Open decisions

- Which features the first model version uses (planned and candidate features are both on the table).
- Where to get outside data for candidates: VIX, TSLA earnings dates.
- Whether `iv_lag1` moves from `CANDIDATE_FEATURES` into `LAG_FEATURES` for the NN lag experiment (the binomial tree already uses it). Same-day `iv` stays a diagnostic only.
- Whether the lag experiment should keep only lags from the previous trading day (66.2% of non-missing lags; applies to both `mid_over_S_lag1` and `iv_lag1`).
- How to handle missing `volume` (6.8% of rows) if it becomes a feature.

## Historical volatility windows

`build_features()` computes `hist_vol_20`, `hist_vol_60`, and `hist_vol_120`
directly from `data/TSLA_stock.csv`; `data/TSLA_vol.csv` is no longer required.
The CSV must contain daily split-adjusted closes. Each annualized sample standard
deviation uses a full window of stock log returns and is shifted by one trading
day before being matched to option quote dates. All options on a date share its
volatility values; no option rows are dropped. Missing dates or insufficient
history remain NaN, and are reported by the feature-check command.

The current `FEATURES` list contains all three windows. For single-window model
comparisons, select one `hist_vol_*` column plus the six non-volatility inputs;
choose the window on validation dates. `hist_vol` remains a 60-day alias and
`vol_scaled_moneyness` continues to use that alias.

The 120-day input needs at least 121 earlier stock closes. The existing download
start of 2015-09-01 is too late to fill this feature for the first January 2016
option dates; download earlier stock history (for example, from 2015-01-01) if
those rows must be used. Do not backfill missing volatility from future dates.
