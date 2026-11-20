### File to make cleaned data for options project
###
###

import numpy as np
import pandas as pd
import duckdb

con = duckdb.connect()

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
    WHERE bid IS NOT NULL AND ask IS NOT NULL
      AND bid > 0 AND ask >= bid AND dte > 0 AND dte <= 180
""").df()

print(df.shape)