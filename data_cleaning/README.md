# Data Cleaning

This folder turns the raw end-of-day option parquet files into a cleaned dataset that the pricing models can use. The output is a pandas DataFrame with one row per contract (call or put) per quote date.

**Status:** in progress. The reshape step, the trading-calendar filter, the quote sanity checks and the maturity filter are implemented in `data_cleaning.py`. The price bounds, liquidity filters and the ATM strike window are planned.

## Input

`parquet/<ticker>/*.parquet` is produced by `build_parquet.py` at the repository root. Each raw row holds both the call and the put for one `(quote_date, expire_date, strike)`.

DuckDB reads these columns:

| Column | Description |
|---|---|
| `quote_date` | Trading date of the quote |
| `underlying_last` | Last price of the underlying |
| `expire_date` | Option expiration date |
| `dte` | Days to expiration |
| `strike` | Strike price |
| `c_bid`, `c_ask`, `c_last`, `c_iv`, `c_volume` | Call quote fields |
| `p_bid`, `p_ask`, `p_last`, `p_iv`, `p_volume` | Put quote fields |

## Pipeline

All steps run in DuckDB. The result is converted to pandas only at the end.

### 1. Reshape calls and puts (implemented)

The `options_long` view splits each raw row into two rows:

| Column | Values |
|---|---|
| `quote_date`, `underlying_last`, `expire_date`, `dte`, `strike` | Shared contract and market fields |
| `option_type` | `'call'` or `'put'` |
| `bid`, `ask`, `last`, `iv`, `volume` | Taken from `c_*` for calls and `p_*` for puts |

This doubles the row count (for TSLA, 3,906,777 → 7,813,554).

### 2. Trading-calendar filter (implemented)

Drop quote dates when the market was closed. There are no weekend dates, but TSLA has rows on **10 NYSE closure days**: the National Day of Mourning for George H.W. Bush (2018-12-05) and nine 2022 holidays. These look like vendor snapshots rather than real trading days.

The dates are hard-coded in `HOLIDAY_DATES` at the top of `data_cleaning.py`, loaded into a DuckDB `holidays` table, and excluded with `quote_date NOT IN holidays`. The list was checked against the full NYSE calendar from `pandas_market_calendars` for 2016–2023, and it matches the data's non-trading dates exactly. Before adding another ticker, recheck the list, because other archives may have different stray dates. Removing these dates drops 28,318 rows after the quote and DTE filters.

Nine NYSE trading days are missing from the TSLA data (for example 2016-04-18 and 2020-11-27). This does not affect the filter, but those dates have no rows.

Half-days (day after Thanksgiving, Christmas Eve, July 3) were real trading sessions with a 1pm close. They are kept. An `early_close` flag column is optional.

### 3. Quote sanity checks

Keep rows where the bid and ask are usable:

- `bid` and `ask` are not NULL *(implemented)*
- `bid > 0`, which drops no-bid quotes *(implemented)*
- `ask >= bid`, which drops crossed quotes *(implemented)*

The target price will be the midpoint, `mid = (bid + ask) / 2`.

### 4. Maturity filter (implemented)

- `dte > 0`, which drops options on their expiration day
- `dte <= 180`, which caps maturity at about 6 months (assuming 30 days per month)

### 5. No-arbitrage price bounds (planned)

With `S = underlying_last` and `K = strike`, intrinsic value is `max(S - K, 0)` for a call and `max(K - S, 0)` for a put. Both bounds are applied to `mid`, the target price:

| Option | Rule |
|---|---|
| Call | `intrinsic <= mid <= S` |
| Put | `intrinsic <= mid <= K` |

**Lower bound (intrinsic value).** An American option can be exercised immediately, so it should not be worth less than its intrinsic value. If the ask were below intrinsic value, buying the option and exercising it at once would be a risk-free profit.

**Upper bound (S for calls, K for puts).** These are the most the option could ever be worth. A call gives the right to buy the stock for `K`, so it is never worth more than the stock itself. A put pays at most `K`, when the stock goes to $0. An American put can be exercised at any time, so this bound is `K` rather than its discounted value. A price above either bound would let a seller sell the option, hold the stock (call) or cash `K` (put) against it, and keep the difference without risk.

**Why `mid` and not `bid` or `ask`.** Strictly, the lower-bound arbitrage happens at the ask (buying) and the upper-bound arbitrage at the bid (selling). The filter uses `mid` because it is the training target. An American pricer can only output prices between these bounds, so a target outside them gives an error that no model can fix. Since `bid <= mid <= ask`, the mid rule also covers both strict arbitrage checks. A bid rule would be too strict: a bid below intrinsic value is normal, because a market maker buying at that bid only profits by exercising, which has costs.

Rows below intrinsic value (after the calendar, quote and DTE filters):

| Strikes | `ask` | `mid` | `bid` |
|---|---|---|---|
| Near ATM (within $7.50 of `S`) | 0.00% | 0.01% | 0.09% |
| All other strikes | 0.57% | 8.09% | 25.11% |

The violations are mostly deep in-the-money contracts, where the underlying price and the option quotes were not taken at the same moment. The upper bounds are far from real near-the-money prices and only catch broken quotes (about 0.04% of calls across all strikes fail even `ask <= S`). After the ATM window, these filters remove very little and serve as safety checks.

### 6. Liquidity and data-quality filters (planned)

- **Relative spread:** `(ask - bid) / mid <= 0.5`. This removes about 8% of rows across all strikes, and fewer near the money.
- **Implied volatility:** `iv IS NOT NULL AND iv > 0`, if IV is used as a model input. About 8.7% of rows fail this across all strikes, and none near the money.

**Volume is not used as a hard filter.** About 14% of near-the-money rows have zero or NULL volume. The target is the bid/ask midpoint, which is still a live market quote on days with no trades. Only `last` goes stale. Requiring `volume > 0` would drop that 14% and tilt the sample toward busier days, so `volume` is kept as a feature column instead. Add `volume > 0` if the project ends up using `last`.

### 7. At-the-money strike window (planned)

For each `quote_date` and `expire_date`:

1. Find the **ATM strike**, the listed strike closest to `underlying_last`.
2. Keep every listed strike within **±$5 of the ATM strike**, inclusive: `ATM - 5 <= strike <= ATM + 5`.

Examples:

| `underlying_last` | Listed strikes nearby | ATM | Kept strikes |
|---|---|---|---|
| 212 | 205, 210, 215, 220 | 210 | 205, 210, 215 |
| 212 | 207.5, 210, 212.5, 215, 217.5 | 212.5 | 207.5, 210, 212.5, 215, 217.5 |

On a $5 strike grid this gives 3 strikes per expiry. Where strikes are listed more finely, for example every $2.50 or $1, more strikes fall inside the ±$5 range and all of them are kept. Near-the-money TSLA strikes are frequently off the $5 grid (about 15–37% of them, depending on the year).

This window is the **last** filter and runs after all the filters above. If a strike in the range isn't listed or was removed by an earlier filter, the expiry keeps whatever strikes remain in the range.

## Output

A pandas DataFrame with the `options_long` columns, after all of the filters above.

### Checks on the output

- No duplicate `(quote_date, expire_date, strike, option_type)` rows. None were found in TSLA, but the raw archives overlap for some tickers, so the script should assert this.

### Known data issue: TSLA stock split

TSLA had a 3-for-1 stock split on **2022-08-25**, and strikes and `underlying_last` drop by about two-thirds on that date. This is not filtered out, but the ±$5 ATM window is a fixed dollar width. Before the split it covers a much smaller share of the stock price than after it. A window measured as a percentage of the underlying would be steadier across the split.

## Running

From the repository root, so that the relative `parquet/` path resolves:

```bash
source .venv/bin/activate
python data_cleaning/data_cleaning.py
```

## Open decisions

- Whether calls and puts share one ATM strike (proposed) or get separate windows. Sharing one keeps call and put rows aligned for put–call parity checks.
- Whether the ATM strike is picked from all listed strikes or only from strikes that pass the quote filters (proposed: all listed strikes, so a bad quote doesn't move the ATM).
- How to break ties when the underlying is exactly halfway between two strikes.
- The relative-spread cutoff (0.5 proposed).
- Whether to require `volume > 0` (proposed: no, keep volume as a feature).
- Whether to keep the ±$5 ATM window in dollars or switch to a percentage of the underlying because of the 2022 split.
