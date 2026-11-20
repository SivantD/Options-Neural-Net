# ARCHIVED: binomial-tree baseline

**Status:** paused 2026-11-20. Shelved in favor of a new extension; kept so it can be revived.
**Archive tag:** `archive/binomial-baseline` (branch: `sivant/binomial-baseline`)
**Reason paused:** TODO (add a line here)

## What it is
CRR binomial-tree American option pricer (QuantLib, 500 steps) used as the conventional benchmark
for the neural-network models. Prices each call/put from the Parquet data and compares to the
market mid = (bid + ask) / 2. See `README.md` in this folder for the design and the leakage notes on vol inputs.

## Files
- `binomialtree.py`: pricer (`price_chunk`, QuantLib CRR tree; intrinsic value when dte == 0)
- `rates.py`: adds a risk-free rate per option (FRED rates, interpolated at dte/365)
- `run_binomialtree.py`: driver. DuckDB -> filter quotes -> split calls/puts -> merge 60-day rolling
  historical vol -> add rates -> (div yield; 0 for TSLA/NVDA) -> parallel pricing -> write results
- `test_binomialtree.py`: tests for the pricer
- `results.ipynb`: analysis of the output (`results/binomial_crr500.parquet`)
- Repo root helpers used by the baseline: `get_stock_div.py`, `build_parquet.py`, `build_csvs.py`

## How to run
```
git worktree add ../binomial-baseline archive/binomial-baseline   # or: git switch -c sivant/binomial-baseline archive/binomial-baseline
cd ../binomial-baseline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # needs QuantLib, duckdb, pandas, pyarrow, py7zr, yfinance
# data is NOT in git (gitignored): rebuild parquet/ from raw_zips/ with build_parquet.py first
cd "baseline models"
python run_binomialtree.py --sample 10000   # quick test
python run_binomialtree.py --workers 8      # full run
```

## Not in git (gitignored; must be regenerated or copied)
`raw_zips/` source archives, `data/`, `eod_data/`, `parquet/`, `baseline models/results/`
(the full run output was a ~7.35M-row table), and `.venv/`.

## Environment at time of archiving
Python 3.12; see `requirements.txt` (pandas 3.0.5, pyarrow 26.0.0, py7zr 1.1.3 tested; QuantLib>=1.30).
