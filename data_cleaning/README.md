# Data Cleaning

This folder turns the raw end-of-day option parquet files into a cleaned dataset that the pricing models can use. The output is a pandas DataFrame with one row per contract (call or put) per quote date.

**Status:** in progress. The reshape step and the basic quote filters are implemented in `data_cleaning.py`. The DTE cap and the ATM strike window are planned.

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

### 2. Quote sanity checks

Keep rows where the bid and ask are usable:

- `bid` and `ask` are not NULL *(implemented)*
- `bid > 0`, which drops no-bid quotes *(implemented)*
- `ask >= bid`, which drops crossed quotes *(implemented)*

The target price will be the midpoint, `(bid + ask) / 2`.

### 3. Maturity filter

- `dte > 0`, which drops options on their expiration day *(implemented)*
- `dte <= 180`, which caps maturity at about 6 months *(Assuming 30 days per month)*

### 4. At-the-money strike window (planned)

For each `quote_date` and `expire_date`:

1. Find the **ATM strike**, the listed strike closest to `underlying_last`.
2. Keep every listed strike within **±$5 of the ATM strike**, inclusive: `ATM - 5 <= strike <= ATM + 5`.

Examples:

| `underlying_last` | Listed strikes nearby | ATM | Kept strikes |
|---|---|---|---|
| 212 | 205, 210, 215, 220 | 210 | 205, 210, 215 |
| 212 | 207.5, 210, 212.5, 215, 217.5 | 212.5 | 207.5, 210, 212.5, 215, 217.5 |

On a $5 strike grid this gives 3 strikes per expiry. Where strikes are listed more finely, for example every $2.50 or $1, more strikes fall inside the ±$5 range and all of them are kept. Near-the-money TSLA strikes are frequently off the $5 grid (about 15–37% of them, depending on the year).

This window is applied after the quote filters. If a strike in the range isn't listed or was removed by the quote filters, the expiry keeps whatever strikes remain in the range.

## Output

A pandas DataFrame with the `options_long` columns, after all of the filters above.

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
- Whether to add further liquidity filters, for example on `volume`, relative spread, or stale `last`.
