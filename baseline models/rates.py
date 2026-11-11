### rates.py
###
### This file holds the functions that will be used to find the risk free
### rate via interpolation for an option given valuation_date and the days to expiry (dte).

import pandas as pd
import numpy as np

RATE_COLS = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3"]
TENORS = np.array([1/12, 3/12, 6/12, 1.0, 2.0, 3.0])    # years, same order as RATE_COLS


def rates_interpol(data: pd.DataFrame, quote_date, dte: float) -> float:
    """
    Risk-free rate for one option: linear interpolation along that day's
    Treasury curve at maturity dte / 365.

    Args:
        data (pd.DataFrame):  Rates table indexed by date (DatetimeIndex) with the
                              RATE_COLS columns, already continuously compounded
                              decimals (as saved in data/fed_rates.csv).
        quote_date:           Valuation date (pd.Timestamp, datetime.date or str).
        dte (float):          Days to expiry.

    Returns:
        float: continuously compounded rate as a decimal. Maturities shorter than
        1 month or longer than 3 years get the nearest end rate (no extrapolation).
    """
    r_cc = data.loc[pd.Timestamp(quote_date), RATE_COLS].values
    return float(np.interp(dte / 365, TENORS, r_cc))


def add_rate_column(df: pd.DataFrame, rates: pd.DataFrame,
                    date_col: str = "quote_date", dte_col: str = "dte",
                    out_col: str = "rate") -> pd.DataFrame:
    """
    Adds a rate column to df. The rate only depends on (quote_date, dte), so it is
    computed once per unique pair and merged back instead of once per contract.
    """
    pairs = df[[date_col, dte_col]].drop_duplicates()
    pairs[out_col] = [rates_interpol(rates, d, t)
                      for d, t in zip(pairs[date_col], pairs[dte_col])]
    return df.merge(pairs, on=[date_col, dte_col], how="left")
