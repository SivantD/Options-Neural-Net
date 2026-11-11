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
from binomialtree import price_american
import duckdb

OUT = "results"
if not os.path.exists(OUT):
    os.makedirs(OUT)
    print(f'Directory {OUT} created ✅')