import yfinance as yf
import pandas as pd
import numpy as np
import os

OUT = "data"
if not os.path.exists(OUT):
    os.makedirs(OUT)
    print("Directory created.")

## -- TSLA Stock Extraction ------------------------------------------------------------------
## -- Uncommet when need to extract again --
##
# tsla = yf.download(tickers="TSLA", start="2015-09-01", end="2023-12-31", auto_adjust=True)
# print(tsla.head())
# print(tsla.tail())
# tsla.to_csv(f'{OUT}/TSLA_stock.csv')    # save all the tsla data

# filter out the TSLA close and make the 60 day rolling volatility
# The yfinance CSV has 3 header rows (Price / Ticker / Date): keep the first, skip the other two
df_tsla = pd.read_csv(
    f'{OUT}/TSLA_stock.csv',
    skiprows=[1, 2],
    usecols=['Price', 'Close'],
    parse_dates=['Price'],
).rename(columns={'Price': 'Date'}).set_index('Date')
df_tsla['vol_60d'] = (np.log(df_tsla['Close']).diff()
                        .rolling(60).std() * np.sqrt(252)).shift(1)
df_tsla = df_tsla.dropna()
# print(df_tsla.head())
df_tsla.to_csv(f'{OUT}/TSLA_vol.csv')

## -- Risk Free (SOFR) from FRED -----------------------------------------
def fred(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce")   # FRED uses "." for missing days

rates = pd.concat({k: fred(k) for k in ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3"]}, axis=1, sort=True)
rates = rates.ffill()          # weekends/holidays -> last available value
rate_cc = np.log(1 + rates / 100) ["2016-01-01":"2023-12-31"]  # percent -> continuous

# print(rate_cc.head())
# print(rate_cc.tail())
rate_cc.to_csv(f'{OUT}/fed_rates.csv')      # save the fed rates csv
