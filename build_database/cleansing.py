"""
This file mainly for filtering out the data we used for training models

first test: 
-- 0.8 <= Moneyness <= 1.2
-- 7 <= dte <= trade_days_m * 6
-- intrinsic value (sivant)
-- mid >= 0.5 
-- ask-bid/mid >= 0.2 #only those traded tight

"""

from  build_database.read_raw import read_db
import pandas as pd
import numpy as np

def avg_month_traday(df):
    # estimate how many days for trading a month in dataset
    df['quote_date'] = pd.to_datetime(df['quote_date'])
    dates = df['quote_date'].dt.normalize().drop_duplicates()
    monthly = dates.dt.to_period("M").value_counts().sort_index()

    return monthly.mean()


def filter(df):
    # before filter df size
    print('original df size: ', df.shape)
    
    # Moneyness
    df['moneyness'] = df['strike'] / df['underlying_last']
    # upper interval of dte
    six_month = round(avg_month_traday(df)) * 6
    # mid
    df['c_mid'] = (df['c_bid'] + df['c_ask'])/2
    df['p_mid'] = (df['p_bid'] + df['p_ask'])/2 

    base_mask = (
        df['moneyness'].between(0.8,1.2)
        & df['dte'].between(7,six_month)
    )

    call_mask = (
        base_mask
        & (df['c_mid'] >= 0.5)
        & (df["c_bid"] > 0)
        & (df["c_ask"] >= df["c_bid"])
        & ((df["c_ask"] - df["c_bid"]) / df["c_mid"] <= 0.50)
    )

    put_mask = (
        base_mask
        & (df['p_mid'] >= 0.5)
        & (df["p_bid"] > 0)
        & (df["p_ask"] >= df["p_bid"])
        & ((df["p_ask"] - df["p_bid"]) / df["p_mid"] <= 0.50)
    )

    return base_mask, call_mask, put_mask


def data_test(df, features, targets):
    columns = list(dict.fromkeys(features + targets))
    data = df[columns]

    numeric = data.select_dtypes(include="number")

    summary = pd.DataFrame({
        "dtype": data.dtypes,
        "missing": data.isna().sum(),
        "missing_pct": data.isna().mean() * 100,
        "unique_values": data.nunique(),
    })

    summary["infinite"] = 0
    summary.loc[numeric.columns, "infinite"] = (
        np.isinf(numeric).sum()
    )

    print("\nFeature and target summary:")
    print(summary)

    print("\nNumeric distributions:")
    print(numeric.describe(percentiles=[0.01, 0.50, 0.99]).T)

    # check duplicates
    keys = ["ticker", "quote_date", "expire_date", "strike"]

    if "is_call" in df.columns:
        keys.append("is_call")

    print("Duplicate contract records:", df.duplicated(subset=keys).sum())


    if "quote_date" in df.columns:
        dates = pd.to_datetime(df["quote_date"], errors="coerce")

        print("\nDate range:", dates.min(), "to", dates.max())
        print("Number of distinct quote dates:", dates.dt.normalize().nunique())
        print("Invalid/missing dates:", dates.isna().sum())
        print("\nRows by year:")
        print(dates.dt.year.value_counts().sort_index())

    return summary
