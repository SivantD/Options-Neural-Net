# Baseline Models

This folder holds the conventional (non-ML) pricing models that the neural networks are benchmarked against. Per the project README, the baseline is an American option pricer that uses only permitted volatility information; the hybrid NN later learns a correction on top of its prices.

**Current baseline:** Cox-Ross-Rubinstein (CRR) binomial tree for American options, implemented with [QuantLib](https://www.quantlib.org/) (`QuantLib` Python package).

## Files

| File | Role | Status |
|---|---|---|
| `binomialtree.py` | Pricing logic only. Takes contract and market inputs, returns an American option price from a QuantLib binomial tree. No data loading. | In progress |
| `run_binomialtree.py` | Driver script. Reads option rows from the Parquet files with DuckDB, maps columns to pricer inputs, calls `binomialtree.py`, and saves model prices next to market quotes. | Planned |
| `baseline.md` | This document. | — |

Keeping pricing separate from data loading lets the same pricer be reused by the hybrid NN pipeline and tested on hand-made inputs.

## Workflow

```
parquet/<ticker>/<ticker>_<year>.parquet
        │
        │  DuckDB query (filter ticker, dates, DTE, liquidity)
        ▼
run_binomialtree.py ──► builds one input record per contract
        │
        │  calls price_american(...) per row
        ▼
binomialtree.py (QuantLib CRR tree)
        │
        ▼
model price per contract  ──►  compare with market mid = (bid + ask) / 2
```

### 1. `binomialtree.py` — the pricer

Expose a function along the lines of:

```python
def price_american(
    spot: float,            # underlying price
    strike: float,
    valuation_date: date,   # quote date
    expiry_date: date,
    vol: float,             # annualized volatility (decimal, e.g. 0.45)
    rate: float,            # continuously compounded risk-free rate
    div_yield: float,       # continuous dividend yield
    option_type: str,       # "call" or "put"
    steps: int = 500,       # number of tree steps
) -> float:
```

QuantLib building blocks:

- `ql.Settings.instance().evaluationDate = valuation_date`
- Payoff: `ql.PlainVanillaPayoff(ql.Option.Call | ql.Option.Put, strike)`
- Exercise: `ql.AmericanExercise(valuation_date, expiry_date)`
- Market data: `ql.SimpleQuote` for spot; `ql.FlatForward` curves for rate and dividend yield; `ql.BlackConstantVol` for volatility
- Process: `ql.BlackScholesMertonProcess(spot, div_curve, rate_curve, vol_surface)`
- Engine: `ql.BinomialVanillaEngine(process, "crr", steps)`
- Instrument: `ql.VanillaOption(payoff, exercise)` → `option.NPV()`

Conventions to fix and keep consistent:

- Day count: `ql.Actual365Fixed()`; calendar: `ql.UnitedStates(ql.UnitedStates.NYSE)`.
- Volatility and rates as decimals, not percents.
- Contracts with `dte == 0` (expiring on the quote date) return intrinsic value instead of building a tree.
- Optionally expose Greeks (delta, gamma, theta via `option.delta()` etc.) for later hedging comparisons.

### 2. `run_binomialtree.py` — data extraction and pricing

Read the Parquet output of `build_parquet.py` with DuckDB, e.g.:

```python
import duckdb

con = duckdb.connect()
df = con.sql("""
    SELECT quote_date, expire_date, dte, underlying_last, strike,
           c_bid, c_ask, c_iv, p_bid, p_ask, p_iv
    FROM read_parquet('parquet/*/*.parquet', union_by_name = true)
    WHERE ticker = 'TSLA' AND year = 2023
      AND dte > 0
      AND c_bid > 0 AND c_ask >= c_bid
""").df()
```

Each Parquet row holds **both** a call and a put at the same strike/expiry, so the script splits each row into a call record and a put record before pricing.

Column → pricer input mapping:

| Pricer input | Parquet source |
|---|---|
| `spot` | `underlying_last` |
| `strike` | `strike` |
| `valuation_date` | `quote_date` |
| `expiry_date` | `expire_date` |
| `option_type` | `"call"` for `c_*` columns, `"put"` for `p_*` columns |
| `vol` | see *Volatility input* below |
| `rate` | **not in the data** — constant assumption for now, later a Treasury curve by date |
| `div_yield` | **not in the data** — 0 for TSLA/NVDA initially; needs a source for AAPL/QQQ |
| market target | `(c_bid + c_ask) / 2` or `(p_bid + p_ask) / 2` |

Output: a table (Parquet/CSV) with contract identifiers, inputs used, model price, market mid, and error, written to a results folder rather than back into `parquet/`.

## Volatility input and leakage

The README rules out using the target contract's own same-day IV as a predictor: plugging `c_iv` / `p_iv` from the same row into the tree largely reproduces the quote being estimated.

Planned options, in order of implementation:

1. **Sanity check only:** same-row `c_iv` / `p_iv`. Useful to confirm the pricer and conventions are right (prices should land near the mid), but **not** a valid benchmark result.
2. **Historical volatility:** annualized std. dev. of past daily log returns of `underlying_last` (e.g. 20- or 60-day window), using only data before `quote_date`.
3. **Lagged IV:** the same contract's (or nearest surface point's) IV from the previous trading date.
4. **Same-day surface from other contracts:** fit IV across the day's chain excluding the target contract.

Note that the vendor `*_iv` fields come from an unknown model; their methodology should be documented before relying on them.

## Data filters (initial)

- `dte > 0`
- Bid > 0, ask ≥ bid (no crossed or zero quotes)
- Non-null `underlying_last`, `strike`, and the chosen vol input
- Further liquidity / moneyness / stale-quote filters to be decided after the field audit

## Evaluation

Compare model price to market mid on the chronological validation/test periods only, reporting RMSE, MAE, and percentage error, broken down by moneyness, DTE bucket, and call/put. Also record pricing time per contract, since speed is a secondary comparison against the NNs.

## Dependencies

Add to `requirements.txt` (QuantLib isn't installed in the current `.venv`):

```
QuantLib>=1.30
duckdb>=1.0
```

## Open questions

- Source for the risk-free rate (FRED Treasury yields by date?) and dividend yields.
- Number of tree steps: trade-off between accuracy and runtime (check convergence at 100 / 500 / 1000).
- Whether to also add a finite-difference engine (`ql.FdBlackScholesVanillaEngine`) as a second baseline.
