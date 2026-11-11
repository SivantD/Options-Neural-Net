### Run the Binomial Tree Option Pricing
### The workflow is as follows:
### 1. use duckdb to query the data from the parquet files
### 2. Drop the bad dates (holiday dates) if they exist
### 3. filter quotes per side: bid > 0 and ask >= bid and compute mid (can add more filters later as needed)
### 4. split each row into call and put records (can then easily price call and put)
### 5. extract the vol and merge using quote_date matching (drop rows with no vol)
### 6. Extract FRED data (fed rate), interpolate at dte/365 per unique (quote_date, dte) pair and then join
### 7. IF APPLICABLE: Attach div_yield (0 for TSLA and NVDA)
### 8. Call pricer for each record in parallel and in chunks
### 9. write the results (make a results directiory)

import pandas as pd
import numpy as np
import os
from pathlib import Path
from binomialtree import price_american
import duckdb
from rates import add_rate_column

OUT = Path(__file__).resolve().parent/"results"
if not os.path.exists(OUT):
    os.makedirs(OUT)
    print(f'Directory {OUT} created ✅')
    
## -- Useful objects for querying and cleaning -----------------------------
# List of holidays - remove from data if they exist (markets closed on this date)
HOLIDAY_DATES = [
    "2018-12-05",  # National Day of Mourning (George H.W. Bush)
    "2022-01-17",  # Martin Luther King Jr. Day
    "2022-02-21",  # Presidents' Day
    "2022-04-15",  # Good Friday
    "2022-05-30",  # Memorial Day
    "2022-06-20",  # Juneteenth (observed). See the note below.
    "2022-07-04",  # Independence Day
    "2022-09-05",  # Labor Day
    "2022-11-24",  # Thanksgiving
    "2022-12-26",  # Christmas Day (observed)
]

# List of col names to extract data from parquet
# add c_iv, p_iv, c_volume, p_volume later
COL_LIST = [
    'ticker',
    'quote_date',
    'underlying_last',
    'expire_date',
    'dte',
    'c_bid',
    'c_ask',
    'strike',
    'p_bid',
    'p_ask'
]

## -- DUCKDB QUERY ----------------------------------
# Build the parquet path from this file's location so the script works from any directory
ROOT = Path(__file__).resolve().parent.parent           # project root
PARQUET_GLOB = (ROOT / "parquet" / "*" / "*.parquet").as_posix()

con = duckdb.connect()
cols = ", ".join(COL_LIST)                               # -> "ticker, quote_date, ..."
holidays = ", ".join(f"DATE '{d}'" for d in HOLIDAY_DATES)  # -> "DATE '2018-12-05', ..."

# Step 1-2: read the columns we need and drop holiday dates
con.sql(f"""
CREATE OR REPLACE VIEW options AS
SELECT {cols}
FROM read_parquet('{PARQUET_GLOB}', union_by_name = true)
WHERE CAST(quote_date AS DATE) NOT IN ({holidays})
""")

# Step 3-4: split each row into a call and a put record, filter each side on its own
# quotes (bid > 0, ask >= bid), and compute the mid price.
# Filtering per side keeps a valid call even when the put on the same row is bad.
con.sql("""
CREATE OR REPLACE VIEW quotes AS
SELECT ticker, quote_date, expire_date, dte, underlying_last, strike,
       'call' AS option_type, c_bid AS bid, c_ask AS ask, (c_bid + c_ask) / 2 AS mid
FROM options
WHERE c_bid > 0 AND c_ask >= c_bid

UNION ALL

SELECT ticker, quote_date, expire_date, dte, underlying_last, strike,
       'put' AS option_type, p_bid AS bid, p_ask AS ask, (p_bid + p_ask) / 2 AS mid
FROM options
WHERE p_bid > 0 AND p_ask >= p_bid
""")

df = con.sql("SELECT * FROM quotes").df()                # pull the filtered records into pandas
# print(df.shape)
# print(df.head())

## -- add volatility to options data ----------------------------------
df_vol = pd.read_csv(
    ROOT / "data" / "TSLA_vol.csv",      # path from project root, works from any folder
    usecols=["Date", "vol_60d"],         # only the columns we need
    parse_dates=["Date"],                # text -> datetime, so it matches quote_date
).rename(columns={"Date": "quote_date"}) # same name as in df

# # CHECKS (COMMENT OUT WHEN NEEDED)
# print(df_vol.shape)
# print(df_vol.head())

# merge vols to df
df = df.merge(df_vol, on="quote_date", how="left")
df = df.dropna(subset=["vol_60d"]) 

# # CHECKS 2 (COMMENT OUT WHEN NEEDED)
# print(df.shape) # should be (rows, 11) now
# print(df.head()) # should have vol_60d

## -- add risk free rates to options data ---------------------------
rates = pd.read_csv(
    ROOT / "data" / "fed_rates.csv",
    parse_dates=["observation_date"],
    index_col="observation_date"
)
df = add_rate_column(df=df, rates=rates)

# # CHECKS 2 (COMMENT OUT WHEN NEEDED)
# print(df.shape) # should be (rows, 12) now
# print(df.head()) # should have rates
# print(df.isna().sum())
