### File to make cleaned data for options project
###
### Usage (from the repository root):
###     python -m data_cleaning.data_cleaning
###
### Or from another script:
###     from build_database.read_raw import save_parq, read_db
###     from data_cleaning.data_cleaning import clean_options
###     save_parq()
###     tsla_df = read_db("tsla")
###     clean_df = clean_options(tsla_df)
###     save_clean_data(clean_df, "tsla")   # -> data/cleaned/tsla_clean.parquet

from pathlib import Path

import numpy as np
import pandas as pd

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
MIN_DTE, MAX_DTE = 7, 180   # maturity window in days
MAX_REL_SPREAD = 0.2        # max (ask - bid) / mid
ATM_WINDOW = 0.025          # keep strikes within +- 2.5% of the underlying price around the ATM strike
ATM_MAX_GAP = 0.05          # drop expiries whose ATM strike is > 5% away from the underlying

# Cleaned output goes to <repo>/data/cleaned/ (data/ is git-ignored)
CLEAN_DIR = Path(__file__).resolve().parents[1] / 'data' / 'cleaned'
RATE_PATH = Path(__file__).resolve().parents[1] / 'parquet' / 'market_data' / 'fed_rates.parquet'

# One row per contract per quote date in the output
UNIQUE_KEY = ['quote_date', 'expire_date', 'strike', 'option_type']

# Columns shared by the call and put of the same (quote_date, expire_date, strike)
SHARED_COLS = ['ticker', 'quote_date', 'underlying_last', 'expire_date', 'dte', 'strike']
# Per-option fields: output name -> raw column c_<name> for calls, p_<name> for puts
OPTION_FIELDS = ['bid', 'ask', 'iv', 'last', 'volume']


## -- 1. Reshape: one row per call and one row per put ---------------------
def to_long(raw_df):
    """Split each raw row (call + put side by side) into a call row and a put row.

    Fields missing from raw_df (e.g. `last`, `volume` when read_db doesn't select them)
    are simply left out.
    """
    shared = [c for c in SHARED_COLS if c in raw_df.columns]
    fields = [f for f in OPTION_FIELDS if f'c_{f}' in raw_df.columns and f'p_{f}' in raw_df.columns]

    parts = []
    for option_type, prefix in [('call', 'c_'), ('put', 'p_')]:
        part = raw_df[shared + [prefix + f for f in fields]].rename(columns={prefix + f: f for f in fields})
        part.insert(len(shared), 'option_type', option_type)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


## -- 7 (helper). ATM strike per expiry -----------------------------------
def find_atm_strikes(raw_df):
    """ATM strike for each (quote_date, expire_date): the listed strike closest to underlying_last.

    Uses ALL listed strikes in raw_df, not only the ones that survive the filters,
    so a bad quote can't shift the ATM. Calls and puts share the same ATM strike.
    On an exact tie the lower strike wins (sort by dist, then strike).
    """
    listed = raw_df[['quote_date', 'expire_date', 'strike', 'underlying_last']].drop_duplicates()
    listed = listed.assign(dist=(listed['strike'] - listed['underlying_last']).abs())
    return (listed.sort_values(['quote_date', 'expire_date', 'dist', 'strike'])
                  .drop_duplicates(['quote_date', 'expire_date'])
                  [['quote_date', 'expire_date', 'strike']]
                  .rename(columns={'strike': 'atm_strike'}))


def add_risk_free_rate(df, rates_path=RATE_PATH):
    """Add annual decimal `r` from same-date continuous Treasury rate proxies.

    Use approximate maturity anchors of 30, 90, and 180 calendar days.
    Hold the 1-month rate flat below 30 days; interpolate linearly above it.
    These are par-yield-based proxies, not bootstrapped continuous zero rates.
    Missing quote dates raise rather than silently using future observations.
    """
    # 1. Read the rates and match each option to its quote date.
    rate_cols = ['DGS1MO_cc_proxy', 'DGS3MO_cc_proxy', 'DGS6MO_cc_proxy']
    rates = pd.read_parquet(rates_path, columns=['quote_date', *rate_cols])
    rates['quote_date'] = pd.to_datetime(rates['quote_date']).dt.normalize()
    if rates['quote_date'].isna().any() or rates['quote_date'].duplicated().any():
        raise ValueError('Rate data must have one valid row per quote date')

    dates = pd.to_datetime(df['quote_date']).dt.normalize()
    matched = rates.set_index('quote_date').reindex(dates)
    yields = matched[rate_cols].to_numpy(dtype=float)
    if not np.isfinite(yields).all():
        raise ValueError('Missing or non-finite Treasury rates for option quote dates')

    dte = df['dte'].to_numpy(dtype=float)
    if not np.isfinite(dte).all() or ((dte < 0) | (dte > 180)).any():
        raise ValueError('Rate interpolation requires finite DTE between 0 and 180 days')

    rate_1m = yields[:, 0]
    rate_3m = yields[:, 1]
    rate_6m = yields[:, 2]

    # 2. Start with the 1-month rate (also used for options below 30 days).
    result = df.copy()
    result['r'] = rate_1m

    # 3. Between 30 and 90 days, move from the 1-month to the 3-month rate.
    # Example: 60 days is halfway, so weight = 0.5.
    between_1m_3m = (dte > 30) & (dte <= 90)
    weight = (dte[between_1m_3m] - 30) / (90 - 30)
    result.loc[between_1m_3m, 'r'] = (
        rate_1m[between_1m_3m]
        + weight * (rate_3m[between_1m_3m] - rate_1m[between_1m_3m])
    )

    # 4. Between 90 and 180 days, move from the 3-month to the 6-month rate.
    between_3m_6m = dte > 90
    weight = (dte[between_3m_6m] - 90) / (180 - 90)
    result.loc[between_3m_6m, 'r'] = (
        rate_3m[between_3m_6m]
        + weight * (rate_6m[between_3m_6m] - rate_3m[between_3m_6m])
    )

    return result


## -- Full pipeline ---------------------------------------------------------
def clean_options(raw_df, verbose=True):
    """Clean a raw wide options DataFrame (e.g. read_db("tsla")) into one row per option.

    raw_df needs: quote_date, expire_date, underlying_last, strike, dte,
                  c_bid, c_ask, p_bid, p_ask, c_iv, p_iv
    Optional:     ticker, c_last, p_last, c_volume, p_volume
    """
    def log(step, d):
        if verbose:
            print(f'{step:<32} {d.shape}')

    # 1. Reshape
    df = to_long(raw_df)
    log('1. reshape', df)

    # 2. Trading-calendar filter: drop quote dates when the market was closed
    holidays = pd.to_datetime(HOLIDAY_DATES)
    df = df[~df['quote_date'].dt.normalize().isin(holidays)]

    # 3. Quote sanity checks
    df = df[df['bid'].notna() & df['ask'].notna() & (df['bid'] > 0) & (df['ask'] >= df['bid'])]

    # 4. Maturity filter
    df = df[df['dte'].between(MIN_DTE, MAX_DTE)]
    log('2-4. calendar, quotes, maturity', df)

    # Mid price of an option (the training target)
    df = df.assign(mid=(df['bid'] + df['ask']) / 2)

    # 5. No-arbitrage price bounds: intrinsic <= mid <= upper bound
    is_call = df['option_type'].eq('call')
    S, K = df['underlying_last'], df['strike']
    df = df.assign(intrinsic=np.where(is_call, S - K, K - S).clip(min=0),
                   upper_bound=np.where(is_call, S, K))
    df = df[df['mid'].between(df['intrinsic'] - TOL, df['upper_bound'] + TOL)]
    log('5. no-arbitrage bounds', df)

    # 6. Liquidity and data-quality filters
    df = df.assign(relative_spread=(df['ask'] - df['bid']) / df['mid'])
    df = df[df['relative_spread'] <= MAX_REL_SPREAD]
    df = df[df['iv'].notna() & (df['iv'] > 0)]   # parentheses needed: & binds tighter than >
    log('6. liquidity, iv', df)

    # 7. ATM strike window (last filter)
    df = df.merge(find_atm_strikes(raw_df), on=['quote_date', 'expire_date'], how='left')

    # Guard: some expiries have no strike near the money, so their "ATM" isn't at the money.
    # These are adjusted SolarCity contracts (2016-18, ATM > 50% from S) and newly listed
    # expiries during big price moves (2020-21, ATM 5-14% from S).
    atm_gap = (df['atm_strike'] - df['underlying_last']).abs() / df['underlying_last']
    df = df[atm_gap <= ATM_MAX_GAP]

    # Window: |K - ATM| <= 2.5% of S (a % window, since prices span ~$100-$2,240 across the splits)
    df = df[(df['strike'] - df['atm_strike']).abs() <= ATM_WINDOW * df['underlying_last'] + TOL]
    log('7. ATM window', df)

    df = df.reset_index(drop=True)
    check_no_duplicates(df)
    df = add_risk_free_rate(df)
    log('8. interpolate risk-free rate', df)
    return df


## -- Output checks and saving ----------------------------------------------
def check_no_duplicates(df):
    """Raise if any contract appears more than once on the same quote date.

    The raw archives can overlap (e.g. annual and quarterly files for the same period),
    which would put the same (quote_date, expire_date, strike, option_type) in twice.
    """
    key = (['ticker'] if 'ticker' in df.columns else []) + UNIQUE_KEY
    dup = df.duplicated(key, keep=False)
    if dup.any():
        raise ValueError(
            f'{dup.sum()} rows share a {key} with another row. Examples:\n'
            f'{df.loc[dup, key].head(10).to_string()}'
        )


def save_clean_data(df, ticker, out_dir=CLEAN_DIR):
    """Save the cleaned DataFrame as parquet: <out_dir>/<ticker>_clean.parquet. Returns the path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{ticker.lower()}_clean.parquet'
    df.to_parquet(path, index=False)
    print(f'Saved {len(df):,} rows to {path}')
    return path


def main():
    from build_database.read_raw import save_parq, read_db

    save_parq()
    tsla_df = read_db("tsla")
    clean_df = clean_options(tsla_df)
    save_clean_data(clean_df, "tsla")

    pd.set_option('display.width', 160)
    pd.set_option('display.max_columns', 8)
    pd.set_option('display.precision', 4)

    print(clean_df.describe())
    return clean_df

if __name__ == "__main__":
    main()
