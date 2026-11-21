# Data Cleaning

This folder turns the raw end-of-day option parquet files into a cleaned dataset that the pricing models can use. The output is a pandas DataFrame with one row per contract (call or put) per quote date.

**Status:** all seven pipeline steps are implemented in `clean_options()` in `data_cleaning.py`. The output is checked for duplicate contracts and can be saved to `data/cleaned/`. Still to do: the open decisions listed at the end.

## Input

The raw data is loaded with the helpers in `build_database/read_raw.py`:

- `save_parq()` builds `options_raw.ddb`, a DuckDB database in the repository root, with one table per ticker from `parquet/<ticker>/*.parquet`. Tables that already exist are not rebuilt, and tickers with no `parquet/<ticker>/` folder are skipped. The `.ddb` file is ignored by git.
- `read_db(ticker)` returns that ticker's table as a pandas DataFrame in the raw wide format: each row holds both the call and the put for one `(quote_date, expire_date, strike)`.

The parquet files themselves are produced by `build_parquet.py` at the repository root.

Columns returned by `read_db()`:

| Column | Description |
|---|---|
| `ticker` | Underlying symbol |
| `quote_date` | Trading date of the quote |
| `underlying_last` | Last price of the underlying |
| `expire_date` | Option expiration date |
| `dte` | Days to expiration |
| `strike` | Strike price |
| `c_bid`, `c_ask`, `c_iv`, `c_last`, `c_volume` | Call quote fields |
| `p_bid`, `p_ask`, `p_iv`, `p_last`, `p_volume` | Put quote fields |

`clean_options()` requires the bid, ask and IV columns. `ticker`, `last` and `volume` are optional and are carried into the output when present.

Changes made to `read_raw.py` for this pipeline: `root` is now the repository folder (`Path(__file__).resolve().parents[1]`) instead of a hard-coded Windows path, `save_parq()` skips tickers with no parquet folder, and `read_db()` also selects `c_last`, `p_last`, `c_volume` and `p_volume`.

## Pipeline

All steps run in pandas inside `clean_options(raw_df)`:

| Function | Role |
|---|---|
| `to_long(raw_df)` | Step 1, reshape |
| `find_atm_strikes(raw_df)` | ATM strike per expiry for step 7, from all listed strikes |
| `clean_options(raw_df, verbose=True)` | Runs steps 1–7 and prints the shape after each stage |

The settings are constants at the top of `data_cleaning.py`: `HOLIDAY_DATES`, `TOL = 1e-6`, `MIN_DTE = 7`, `MAX_DTE = 180`, `MAX_REL_SPREAD = 0.2`, `ATM_WINDOW = 0.025` and `ATM_MAX_GAP = 0.05`.

Row counts for TSLA after each stage:

| After step | Rows |
|---|---|
| 1. Reshape | 7,813,554 |
| 2–4. Calendar, quote and maturity filters | 4,183,832 |
| 5. Price bounds | 3,902,672 |
| 6. Liquidity and data quality | 3,258,842 |
| 7. ATM strike window (±2.5%) | **195,443** |

### 1. Reshape calls and puts

`to_long()` splits each raw row into two rows:

| Column | Values |
|---|---|
| `ticker`, `quote_date`, `underlying_last`, `expire_date`, `dte`, `strike` | Shared contract and market fields |
| `option_type` | `'call'` or `'put'` |
| `bid`, `ask`, `iv`, `last`, `volume` | Taken from `c_*` for calls and `p_*` for puts. `last` and `volume` are included only if `raw_df` has them. |

This doubles the row count (for TSLA, 3,906,777 → 7,813,554).

### 2. Trading-calendar filter

Drop quote dates when the market was closed. There are no weekend dates, but TSLA has rows on **10 NYSE closure days**: the National Day of Mourning for George H.W. Bush (2018-12-05) and nine 2022 holidays. These look like vendor snapshots rather than real trading days.

The dates are hard-coded in `HOLIDAY_DATES` at the top of `data_cleaning.py`, and rows whose `quote_date` falls on one of them are dropped. The list was checked against the full NYSE calendar from `pandas_market_calendars` for 2016–2023, and it matches the data's non-trading dates exactly. Before adding another ticker, recheck the list, because other archives may have different stray dates.

Nine NYSE trading days are missing from the TSLA data (for example 2016-04-18 and 2020-11-27). This does not affect the filter, but those dates have no rows.

Half-days (day after Thanksgiving, Christmas Eve, July 3) were real trading sessions with a 1pm close. They are kept. An `early_close` flag column is optional.

### 3. Quote sanity checks

Keep rows where the bid and ask are usable:

- `bid` and `ask` are not NULL
- `bid > 0`, which drops no-bid quotes
- `ask >= bid`, which drops crossed quotes

The target price is the midpoint, `mid = (bid + ask) / 2`.

### 4. Maturity filter

- `dte >= 7`, which drops options in their last week before expiry
- `dte <= 180`, which caps maturity at about 6 months (assuming 30 days per month)

### 5. No-arbitrage price bounds

With `S = underlying_last` and `K = strike`, intrinsic value is `max(S - K, 0)` for a call and `max(K - S, 0)` for a put. Both bounds are applied to `mid`, the target price:

| Option | Rule |
|---|---|
| Call | `intrinsic <= mid <= S` |
| Put | `intrinsic <= mid <= K` |

**Lower bound (intrinsic value).** An American option can be exercised immediately, so it should not be worth less than its intrinsic value. If the ask were below intrinsic value, buying the option and exercising it at once would be a risk-free profit.

**Upper bound (S for calls, K for puts).** These are the most the option could ever be worth. A call gives the right to buy the stock for `K`, so it is never worth more than the stock itself. A put pays at most `K`, when the stock goes to $0. An American put can be exercised at any time, so this bound is `K` rather than its discounted value. A price above either bound would let a seller sell the option, hold the stock (call) or cash `K` (put) against it, and keep the difference without risk.

**Why `mid` and not `bid` or `ask`.** Strictly, the lower-bound arbitrage happens at the ask (buying) and the upper-bound arbitrage at the bid (selling). The filter uses `mid` because it is the training target. An American pricer can only output prices between these bounds, so a target outside them gives an error that no model can fix. Since `bid <= mid <= ask`, the mid rule also covers both strict arbitrage checks. A bid rule would be too strict: a bid below intrinsic value is normal, because a market maker buying at that bid only profits by exercising, which has costs.

**Implementation.** `intrinsic` and `upper_bound` are computed for every row with `np.where` on `option_type`, so calls and puts are handled in one vectorized step. The filter is `mid.between(intrinsic - TOL, upper_bound + TOL)` with `TOL = 1e-6`. The tolerance is needed because `S - K` is computed in floating point. For example, `212.37 - 210` gives `2.3700000000000045`, which would wrongly drop a mid of exactly `2.37`. Without it, 947 rows at exactly intrinsic value were dropped.

Rows below intrinsic value, measured before the ATM window with the earlier `dte > 0` cutoff:

| Strikes | `ask` | `mid` | `bid` |
|---|---|---|---|
| Near ATM (within $7.50 of `S`) | 0.00% | 0.01% | 0.09% |
| All other strikes | 0.57% | 8.09% | 25.11% |

The violations are mostly deep in-the-money contracts, where the underlying price and the option quotes were not taken at the same moment. The upper bounds are far from real near-the-money prices and only catch broken quotes, such as $1-strike calls with a mid above the stock price. After the ATM window, these filters remove very little and serve as safety checks.

`mid`, `intrinsic` and `upper_bound` stay in the output as columns.

### 6. Liquidity and data-quality filters

- **Relative spread:** `relative_spread = (ask - bid) / mid`, keep `<= 0.2` (`MAX_REL_SPREAD`).
- **Implied volatility:** keep `iv` not NULL and `iv > 0`.

**Why relative spread.** The true price lies somewhere between the bid and the ask, so the wider the spread, the noisier `mid` is as a training target. The spread is divided by `mid` because spreads grow with price: a $0.50 spread is tight on a $50 option and useless on a $0.60 option. A cutoff of 0.2 means the bid is at least about 82% of the ask, so the price is known to within ±10% of the mid. The cutoff was first set to a looser 0.5 (bid 60% of ask, ±25% of mid) and later tightened to 0.2.

Relative spread, measured before the ATM window with the earlier `dte > 0` cutoff:

| Strikes | Median | 90th percentile | % > 0.5 | % > 0.2 |
|---|---|---|---|---|
| Near ATM (within $7.50 of `S`) | 2.6% | 7.8% | 0.04% | 0.70% |
| All other strikes | 3.2% | 43.9% | 9.14% | 16.65% |

Near the money, TSLA quotes are tight, so the 0.2 cutoff removes about 0.7% of near-the-money rows. `relative_spread` is kept as a column for weighting training rows or for judging model errors against the spread.

**Volume is not used as a hard filter.** About 14% of near-the-money rows have zero or NULL volume. The target is the bid/ask midpoint, which is still a live market quote on days with no trades. Only `last` goes stale. Requiring `volume > 0` would drop that 14% and tilt the sample toward busier days, so `volume` is kept as a feature column instead. Add `volume > 0` if the project ends up using `last`.

### 7. At-the-money strike window (last filter)

For each `quote_date` and `expire_date`:

1. Find the **ATM strike**, the listed strike closest to `underlying_last`.
2. Drop the expiry if its ATM strike is more than **5% away from `underlying_last`** (`ATM_MAX_GAP = 0.05`).
3. Keep every strike within **±2.5% of `underlying_last`** of the ATM strike, inclusive: `|strike - ATM| <= 0.025 * underlying_last` (with the same `TOL`). Because the window is centred on the ATM strike rather than on `S`, moneyness `K / S` can extend a little beyond 0.975–1.025. In the TSLA output, 94.8% of rows have `K / S` between 0.975 and 1.025, and all but 30 rows are between 0.95 and 1.05 (overall range 0.928–1.070).

Examples:

| `underlying_last` | Window (±2.5% of S) | Listed strikes nearby | ATM | Kept strikes |
|---|---|---|---|---|
| 212 | ±$5.30 | 205, 210, 215, 220 | 210 | 205, 210, 215 |
| 212 | ±$5.30 | 207.5, 210, 212.5, 215, 217.5 | 212.5 | 207.5, 210, 212.5, 215, 217.5 |
| 800 | ±$20 | 780, 790, 800, 810, 820, 830 | 800 | 780, 790, 800, 810, 820 |
| 2,000 | ±$50 | 1,950, 1,975, 2,000, 2,025, 2,050 | 2,000 | 1,950 to 2,050 |

**Why a percentage window and why 2.5%.** The data is not split-adjusted, and TSLA traded anywhere from about $100 to $2,240. A fixed ±$5 window was ±0.2% of the stock price at $2,240 and ±5% at $100, so "near the money" meant very different things over time. A percentage window selects the same moneyness range throughout.

The width has to be at least the gap between strikes, or most expiries keep only the ATM strike. Near-the-money TSLA strike spacing as a percentage of the stock price:

| Era | Median spacing | 90th percentile |
|---|---|---|
| Before the 2020 split | 0.88% | 1.84% |
| 2020–2022 | 0.62% | 1.53% |
| After the 2022 split | 1.34% | 2.72% |

Share of expiries for each window width (after steps 1–6, measured with the earlier 0.5 spread cutoff):

| Window | Rows | Median strikes | Only 1 strike | ≥3 strikes: pre-2020 | 2020–22 | post-2022 |
|---|---|---|---|---|---|---|
| $5 (previous) | 135,022 | 3 | 12.9% | 91% | 66% | 98% |
| 2.0% | 153,172 | 3 | 17.9% | 84% | 88% | 59% |
| **2.5% (chosen)** | **196,150** | **5** | **8.0%** | **94%** | **94%** | **80%** |
| 3.0% | 234,534 | 5 | 3.3% | 97% | 97% | 93% |

2.5% keeps strikes close to the money while giving at least 80% of expiries in every era 3 or more strikes. 2% leaves 37% of post-2022 expiries with a single strike. 3% gives the most even coverage but keeps a median of 9 strikes per expiry in 2020–22, when strikes were finely spaced.

**How the ATM strike is chosen.**
- It is picked from **all listed strikes** in the raw data, not only the rows that passed steps 2–6, so a bad quote can't shift the ATM.
- Calls and puts share the same ATM strike, which keeps them aligned for put–call parity checks.
- On an exact tie, the lower strike wins.

**Why the 5% guard.** Some expiries have no listed strike near the money, so the closest strike isn't really at the money:
- **Adjusted SolarCity contracts** (2016–2018, 113 expiries, 410 rows). After the Nov 2016 SolarCity merger, its options were converted to deliver about 11 TSLA shares instead of 100, so their strikes ($11–$46) and prices aren't comparable to normal TSLA options. Their "ATM" is more than 50% from the stock price.
- **Newly listed expiries during large price moves** (mostly 2020–2021, 17 expiries, 64 rows). These are real TSLA contracts whose strikes were set before a large price move, so their ATM is 5–14% from the stock price.

The guard removes both groups (130 expiries and 474 rows, measured with the earlier 0.5 spread cutoff). Every kept ATM is within 4.9% of the stock price.

**Strikes per expiry.** The number of strikes depends on how finely they are listed. If a strike in the range isn't listed or was removed by an earlier filter, the expiry keeps whatever remains. With the 2.5% window, the median TSLA expiry keeps 5 strikes, the 90th percentile 9, and 8.1% of expiries keep only 1. The maximum is 21, on late-2022 expiries with the 0.33-wide strikes created by the split adjustment.

## Output

`clean_options()` returns a pandas DataFrame of 195,443 TSLA rows (97,721 calls and 97,722 puts across 18,992 expiries), with 17 columns:

`ticker`, `quote_date`, `underlying_last`, `expire_date`, `dte`, `strike`, `option_type`, `bid`, `ask`, `iv`, `last`, `volume`, `mid`, `intrinsic`, `upper_bound`, `relative_spread`, `atm_strike`

`volume` is missing (NaN) on 13,256 rows (6.8%) because it is missing in the raw data. Decide how to handle it before using it as a feature, for example by filling with 0 or adding a missing-value flag.

### Checks on the output

- **No duplicate contracts.** At the end of `clean_options()`, `check_no_duplicates()` raises a `ValueError` if any `(ticker, quote_date, expire_date, strike, option_type)` appears more than once, and shows examples. The raw archives overlap for some tickers (for example annual and quarterly files for the same period), so this guards against the same quote being counted twice. TSLA passes with no duplicates.

### Saving the output

`save_clean_data(df, ticker)` writes the cleaned DataFrame to `data/cleaned/<ticker>_clean.parquet` (for TSLA, `data/cleaned/tsla_clean.parquet`, about 195k rows) and returns the path. The folder is created if needed. `data/` is in `.gitignore`, so the file is never committed. Rerun the pipeline to regenerate it.

Parquet keeps the column types, including dates. To load it without rerunning the cleaning:

```python
import pandas as pd
clean_df = pd.read_parquet("data/cleaned/tsla_clean.parquet")
```

Both `python -m data_cleaning.data_cleaning` and `python binominal.py` save the file on every run.

### Known data issue: TSLA stock splits

The data is **not split-adjusted**. TSLA split twice in this period:

| Date | Split | `underlying_last` |
|---|---|---|
| **2020-08-31** | 5-for-1 | 2,213.40 → 498.41 |
| **2022-08-25** | 3-for-1 | about 900 → about 300 |

Before the 2020 split TSLA traded above $2,000, which is why strikes such as $2,250 appear in the output. The highest `underlying_last` is 2,239.76 on 2020-08-27.

Consequences:
- **Prices are not comparable across the splits.** Strikes, `mid` and `underlying_last` jump by 5× in 2020 and 3× in 2022. Models should use scale-free inputs and targets, such as moneyness `K / S` and `mid / S`.
- **The ATM window is a percentage of the stock price** for this reason. A fixed dollar window would cover ±0.2% of the stock price at $2,240 and ±5% at $100.
- **Split-adjusted strikes are valid.** After the 2022 split, existing contracts had their strikes divided by 3, which creates strikes such as 233.33. These are ordinary contracts and are kept.

## Running

From the repository root, run it as a module so that `build_database` can be imported:

```bash
source .venv/bin/activate
python -m data_cleaning.data_cleaning
```

This calls `save_parq()`, then `read_db("tsla")`, then `clean_options()`, saves the result with `save_clean_data()`, and prints the shape after each step and a summary of the output. `python data_cleaning/data_cleaning.py` does not work, because Python then can't find `build_database`.

From another script, for example `binominal.py`:

```python
from build_database.read_raw import save_parq, read_db
from data_cleaning.data_cleaning import clean_options, save_clean_data

save_parq()
tsla_df = read_db("tsla")
clean_df = clean_options(tsla_df)
save_clean_data(clean_df, "tsla")   # optional
```

## Open decisions

- Whether to require a minimum number of strikes per expiry (8.1% of expiries keep only one with the 2.5% window).
- Whether to require `volume > 0` (current choice: no, keep volume as a feature).
- How to handle missing `volume` (6.8% of output rows) if it is used as a feature.
