### File to make cleaned data for options project
###
###

import numpy as np
import pandas as pd
import duckdb

## -- Constant data ------------------------------------------------------
HOLIDAY_DATES = [
    "2018-12-05",  # National Day of Mourning (George H.W. Bush)
    "2022-01-17",  # Martin Luther King Jr. Day
    "2022-02-21",  # Presidents' Day
    "2022-04-15",  # Good Friday
    "2022-05-30",  # Memorial Day
    "2022-06-20",  # Juneteenth (observed)
    "2022-07-04",  # Independence Day
    "2022-09-05",  # Labor Day
    "2022-11-24",  # Thanksgiving
    "2022-12-26",  # Christmas Day (observed)
]

TOL = 1e-6
ATM_WINDOW = 0.025 # keep strikes within +- 2.5% of the underlying price around the ATM strike
ATM_MAX_GAP = 0.05 # drop expiries whose ATM strike is > 5% away from the underlying

## -----------------------------------------------------------------------
con = duckdb.connect()

# Market-closed dates as a DuckDB table, used by the trading-calendar filter
con.sql("CREATE OR REPLACE TABLE holidays (holiday_date DATE)")
con.executemany("INSERT INTO holidays VALUES (?)", [[d] for d in HOLIDAY_DATES])

con.sql("""
    CREATE OR REPLACE VIEW options AS SELECT quote_date, underlying_last, expire_date, dte, c_iv, c_volume, c_last, c_bid, c_ask,
    strike, p_bid, p_ask, p_last, p_iv, p_volume FROM read_parquet('parquet/*/*.parquet', union_by_name = true)
    """)

# Split each row into a call row and a put row (wide -> long)
con.sql("""
    CREATE OR REPLACE VIEW options_long AS
    SELECT quote_date, underlying_last, expire_date, dte, strike,
           'call' AS option_type,
           c_bid AS bid, c_ask AS ask, c_last AS last, c_iv AS iv, c_volume AS volume
    FROM options
    UNION ALL
    SELECT quote_date, underlying_last, expire_date, dte, strike,
           'put' AS option_type,
           p_bid AS bid, p_ask AS ask, p_last AS last, p_iv AS iv, p_volume AS volume
    FROM options
    """)

## Testing connections -- uncomment when needed
# con.sql("DESCRIBE options").show() # column names and types
# con.sql("SUMMARIZE options").show() # min, max, nulls, approx
# con.sql("SELECT * FROM options LIMIT 5").show() # a peek

## Build the pandas df
# 1. bid > 0
# 2. 
df = con.sql("""
    SELECT * FROM options_long
    WHERE CAST(quote_date AS DATE) NOT IN (SELECT holiday_date FROM holidays)  -- trading-calendar filter
      AND bid IS NOT NULL AND ask IS NOT NULL
      AND bid > 0 AND ask >= bid AND dte >= 7 AND dte <= 180
""").df()

print(f'df shape till maturity filtering = {df.shape}')
# print(df.columns)

# Create the mid price of an option
df['mid'] = (df['bid'] + df['ask']) / 2
# print(df.head().to_string())

## -- 5. No Arbitrage price bounds --------------------------------------
is_call = df['option_type'].eq('call')      # boolean -- True if option type is `call` else False
# Define underlying price (S) and strike (K)
S, K = df['underlying_last'], df['strike']
# Get intrinsic and upper bound values for each option
df['intrinsic'] = np.where(is_call, S - K, K - S).clip(min=0)
df['upper_bound'] = np.where(is_call, S, K)
# Filter: intrinsic <= mid <= upper bound
df = df[df['mid'].between(df['intrinsic'] - TOL, df['upper_bound'] + TOL)]

print(f'df shape after no-arbitrage pricing = {df.shape}')
# print(df.head().to_string())

## -- 6. Liquidity and Data Quality filters ------------------------------
# Relative spread filters
df['relative_spread'] = (df['ask'] - df['bid']) / df['mid']         # relative spread for each option
df = df[df['relative_spread'] <= 0.2]

# IV filter
df = df[df['iv'].notna() & (df['iv'] > 0)]   # parentheses needed: & binds tighter than >

print(f'df shape after liquidity filter = {df.shape}')
print(f'iv nans = {df['iv'].isna().sum()}')

## -- 7. ATM strike window (last filter) ---------------------------------
# The ATM strike is picked from ALL listed strikes for each (quote_date, expire_date),
# not only the ones that survived the filters above, so a bad quote can't shift the ATM.
# Calls and puts share the same ATM strike.
listed = con.sql("""
    SELECT DISTINCT quote_date, expire_date, strike, underlying_last
    FROM options
""").df()
listed['dist'] = (listed['strike'] - listed['underlying_last']).abs()

# Closest strike per expiry; on an exact tie the lower strike wins (sort by dist, then strike)
atm = (listed.sort_values(['quote_date', 'expire_date', 'dist', 'strike'])
             .drop_duplicates(['quote_date', 'expire_date'])
             [['quote_date', 'expire_date', 'strike']]
             .rename(columns={'strike': 'atm_strike'}))

df = df.merge(atm, on=['quote_date', 'expire_date'], how='left')

# Guard: some expiries have no strike near the money, so their "ATM" isn't at the money.
# These are adjusted SolarCity contracts (2016-18, ATM > 50% from S) and newly listed
# expiries during big price moves (2020-21, ATM 5-14% from S).
atm_gap = (df['atm_strike'] - df['underlying_last']).abs() / df['underlying_last']
df = df[atm_gap <= ATM_MAX_GAP]

# Window: |K - ATM| <= 2.5% of S (a % window, since prices span ~$100-$2,240 across the splits)
df = df[(df['strike'] - df['atm_strike']).abs() <= ATM_WINDOW * df['underlying_last'] + TOL]

print(f'df shape after ATM window = {df.shape}')

print(df.describe())