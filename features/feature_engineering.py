### Feature engineering for the options project
###
### Check the output (from the repository root):
###     python -m features.feature_engineering            # uses data/cleaned/tsla_clean.parquet
###     python -m features.feature_engineering --rebuild  # reruns the cleaning first
###
### Usage from another script:
###     from features.feature_engineering import build_features
###     feat_df = build_features(clean_df)      # clean_df from clean_options()
###
### Only row-by-row features belong here (see features/README.md).
### Fitted transforms such as scaling go in the model code, after the train/test split.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
STOCK_PATH = DATA_DIR / 'TSLA_stock.csv'  # daily split-adjusted OHLC from yfinance
HIST_VOL_WINDOWS = (20, 60, 120)

# Model columns (see features/README.md and the main README's lag experiment)
TARGET = 'mid_over_S'
FEATURES = ['is_call', 'moneyness', 'log_moneyness', 'T', 'intrinsic_over_S', 'r', 'hist_vol_20', 'hist_vol_60', 'hist_vol_120']
LAG_FEATURES = ['mid_over_S_lag1']        # lag experiment only, not the main no-lag models
# Built but not yet chosen for a model (candidate features in features/README.md)
CANDIDATE_FEATURES = ['discount', 'fwd_log_moneyness', 'term_spread',
                      'ret_1d', 'ret_5d', 'ret_21d', 'rv_10d', 'rv_20d', 'vol_ratio',
                      'vol_scaled_moneyness', 'iv_lag1', 'atm_iv_lag1']

# One option contract across quote dates
CONTRACT_KEY = ['expire_date', 'strike', 'option_type']

def build_features(clean_df):
    """Add model features and the scaled target to the cleaned options DataFrame.

    Returns a copy of clean_df with the TARGET, FEATURES, LAG_FEATURES and
    CANDIDATE_FEATURES columns added.
    Never removes rows. The feature `r` is not computed here: clean_options() adds it
    (add_risk_free_rate() in data_cleaning.py), so all models share the cleaning's rate.
    """
    if 'r' not in clean_df.columns:
        raise KeyError("clean_df has no 'r' column. It comes from add_risk_free_rate() in "
                       "clean_options(); a saved parquet from before that change needs "
                       "rebuilding: python -m features.feature_engineering --rebuild")
    df = clean_df.copy()
    S, K = df['underlying_last'], df['strike']
    dates = df['quote_date'].dt.normalize()

    # Target (not a feature): scale-free mid price
    df[TARGET] = df['mid'] / S

    # Contract and time
    df['is_call'] = df['option_type'].eq('call').astype(int)
    df['moneyness'] = K / S
    df['log_moneyness'] = np.log(K / S)
    df['T'] = df['dte'] / 365
    df['intrinsic_over_S'] = df['intrinsic'] / S

    # Market inputs (r is already in clean_df, see the docstring)
    close = load_close()
    hist_vols = historical_volatility(close)
    for col in hist_vols.columns:
        df[col] = dates.map(hist_vols[col]).to_numpy()
    # Compatibility for existing BSM/binomial code: hist_vol remains the 60-day input.
    df['hist_vol'] = df['hist_vol_60']

    # Rates and forward price. TSLA pays no dividends, so the forward is S * exp(r T).
    df['discount'] = np.exp(-df['r'] * df['T'])
    df['fwd_log_moneyness'] = np.log(K / (S * np.exp(df['r'] * df['T'])))
    rates = load_rates()
    df['term_spread'] = dates.map(rates['DGS6MO_cc_proxy'] - rates['DGS1MO_cc_proxy']).to_numpy()

    # Stock history: trailing windows ending on quote_date. The same-day close is the
    # price in underlying_last, so it is known at quote time (unlike future closes).
    # All hist_vol_* windows instead end the previous trading day.
    history = stock_history_features(close)
    for col in history.columns:
        df[col] = dates.map(history[col]).to_numpy()
    df['vol_scaled_moneyness'] = df['log_moneyness'] / (df['hist_vol'] * np.sqrt(df['T']))

    # Lag experiment: same contract's target on its previous quote date in the data
    df['mid_over_S_lag1'] = lag_by_contract(df, TARGET)
    # Same contract's IV on its previous quote date (iv <= 0 is a bad quote -> NaN).
    # Never use same-day iv as an input: it is backed out of today's mid.
    df['iv_lag1'] = lag_by_contract(df.assign(iv=df['iv'].where(df['iv'] > 0)), 'iv')
    # At-the-money IV of the same expiry on the previous quote date: always one day old,
    # and exists for strikes that are new today (see atm_iv_lag1()).
    df['atm_iv_lag1'] = atm_iv_lag1(df)

    return df


## -- Helpers ---------------------------------------------------------------
def load_rates():
    """Daily Treasury yields indexed by date: the same parquet add_risk_free_rate() uses for r."""
    from data_cleaning.data_cleaning import RATE_PATH
    rates = pd.read_parquet(RATE_PATH)
    return rates.set_index(pd.to_datetime(rates['quote_date']).dt.normalize())


def load_close():
    """Daily split-adjusted close indexed by date. Prices must be split-adjusted here:
    underlying_last is not, so its returns would show -80% and -67% on the split dates."""
    stock = pd.read_csv(STOCK_PATH, skiprows=[1, 2], usecols=['Price', 'Close'],  # rows 1-2: yfinance
                        parse_dates=['Price'])                                     # Ticker/Date headers
    close = stock.rename(columns={'Price': 'Date'}).set_index('Date')['Close']
    close.index = close.index.normalize()
    close = close.sort_index()
    if close.index.has_duplicates or close.index.isna().any():
        raise ValueError('Stock CSV must have exactly one valid row per trading date')
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError('Stock closes must be finite and positive')
    return close


def stock_history_features(close):
    """Trailing returns and realized vols per stock date. Each window ends on that date.

    Returns are log returns over 1, 5 and 21 trading days. Realized vols are the
    annualized (sqrt 252) std of daily log returns, like vol_60d.
    """
    log_close = np.log(close)
    daily = log_close.diff()
    rv = lambda n: daily.rolling(n).std() * np.sqrt(252)
    out = pd.DataFrame({f'ret_{n}d': log_close.diff(n) for n in (1, 5, 21)})
    out['rv_10d'] = rv(10)
    out['rv_20d'] = rv(20)
    out['vol_ratio'] = out['rv_10d'] / rv(60)
    return out


def historical_volatility(close):
    """Annualized stock-return volatility, ending the previous trading day.

    Full windows are required; insufficient stock history stays NaN. Compute on
    daily split-adjusted closes, never on repeated option rows.
    """
    close = close.sort_index()
    daily = np.log(close).diff()
    return pd.DataFrame({
        f'hist_vol_{window}': (
            daily.rolling(window, min_periods=window).std() * np.sqrt(252)
        ).shift(1)
        for window in HIST_VOL_WINDOWS
    })


def load_hist_vol(window=60):
    """Compatibility helper: one historical-volatility series indexed by date."""
    if window not in HIST_VOL_WINDOWS:
        raise ValueError(f'window must be one of {HIST_VOL_WINDOWS}')
    return historical_volatility(load_close())[f'hist_vol_{window}']


def lag_by_contract(df, col):
    """Value of col for the same contract on its previous quote date in df (NaN if none).

    The previous row can be more than one trading day back if the contract was
    filtered out in between. Works by position, so df's index doesn't matter.
    """
    order = np.lexsort([df['quote_date'], *[df[c] for c in reversed(CONTRACT_KEY)]])
    ordered = df.iloc[order]
    lagged = ordered.groupby(CONTRACT_KEY, sort=False)[col].shift(1).to_numpy()
    out = np.empty(len(df))
    out[order] = lagged
    return out

def atm_iv_curve(df):
    """At-the-money IV per (quote_date, expire_date), from that day's quotes only.

    Per strike, the call and put IVs are averaged (iv <= 0 is a bad quote and skipped);
    the ATM IV is then interpolated linearly in log(K/S) to K = S. If the strikes don't
    bracket S, the nearest strike's IV is used. Returns quote_date, expire_date, dte, atm_iv.
    """
    q = df.loc[df['iv'] > 0, ['quote_date', 'expire_date', 'strike', 'underlying_last', 'dte', 'iv']]
    q = (q.groupby(['quote_date', 'expire_date', 'strike'], as_index=False)
          .agg(iv=('iv', 'mean'), S=('underlying_last', 'first'), dte=('dte', 'first')))
    q['x'] = np.log(q['strike'] / q['S'])
    q = q.sort_values(['quote_date', 'expire_date', 'x'])

    def atm(g):
        return np.interp(0.0, g['x'].to_numpy(), g['iv'].to_numpy())   # flat beyond the strikes

    keys = ['quote_date', 'expire_date']
    curve = q.groupby(keys).apply(atm, include_groups=False).rename('atm_iv').reset_index()
    return curve.merge(q.groupby(keys, as_index=False)['dte'].first(), on=keys)


def atm_iv_lag1(df):
    """At-the-money IV of the option's expiry on the previous quote date in df.

    No leakage: only the previous date's quotes are used, never today's. The previous
    date is the last earlier quote_date in the data (normally the previous trading day).
    If the expiry wasn't quoted that day (e.g. a newly listed expiry), the previous day's
    ATM IVs are interpolated linearly in days to expiry (flat beyond the listed expiries).
    NaN only on the first quote date.
    """
    curve = atm_iv_curve(df)
    dates = np.sort(df['quote_date'].unique())
    prev_of = dict(zip(dates[1:], dates[:-1]))
    by_date = {d: g.sort_values('dte') for d, g in curve.groupby('quote_date')}

    out = np.full(len(df), np.nan)
    qd = df['quote_date'].to_numpy()
    for d, idx in pd.Series(np.arange(len(df))).groupby(qd):
        prev = prev_of.get(d)
        if prev is None or prev not in by_date:
            continue
        c = by_date[prev]
        exp = df['expire_date'].to_numpy()[idx.to_numpy()]
        exact = dict(zip(c['expire_date'], c['atm_iv']))
        # days to expiry as seen on the previous date, for expiries not quoted that day
        dte_prev = (pd.to_datetime(exp) - pd.Timestamp(prev)).days.to_numpy()
        interp = np.interp(dte_prev, c['dte'].to_numpy(), c['atm_iv'].to_numpy())
        out[idx.to_numpy()] = [exact.get(e, v) for e, v in zip(exp, interp)]
    return out

## -- Check outputs ----------------------------------------------------------
def load_clean_df(ticker="tsla", rebuild=False):
    """Cleaned data: the saved parquet if it exists (fast), otherwise rerun the cleaning."""
    from data_cleaning.data_cleaning import CLEAN_DIR, clean_options, save_clean_data

    path = CLEAN_DIR / f"{ticker}_clean.parquet"
    if path.exists() and not rebuild:
        print(f"Loading {path}")
        return pd.read_parquet(path)

    from build_database.read_raw import save_parq, read_db
    save_parq()
    clean_df = clean_options(read_db(ticker))
    save_clean_data(clean_df, ticker)
    return clean_df

def main():
    clean_df = load_clean_df(rebuild="--rebuild" in sys.argv)
    feat_df = build_features(clean_df)

    new_cols = [c for c in feat_df.columns if c not in clean_df.columns]
    print(f"\nclean_df: {clean_df.shape}  ->  feat_df: {feat_df.shape}")
    print(f"New feature columns ({len(new_cols)}): {new_cols}")

    # build_features must keep every row (row selection belongs in data_cleaning)
    assert len(feat_df) == len(clean_df), "build_features changed the number of rows"

    if not new_cols:
        print("No features yet - add them in build_features().")
        return feat_df

    # Also report model columns that come from clean_df (r)
    feats = feat_df[new_cols + [c for c in FEATURES if c not in new_cols]]
    print("\n-- Summary --")
    print(feats.describe().T.to_string())

    print("\n-- Problems --")
    numeric = feats.select_dtypes("number")
    problems = pd.DataFrame({
        "nan": feats.isna().sum(),
        "inf": np.isinf(numeric).sum().reindex(feats.columns, fill_value=0),
    })
    problems = problems[problems.sum(axis=1) > 0]
    print(problems.to_string() if len(problems) else "No NaN or inf values in the new columns.")

    # How stale is the lag? (it is the previous row for the contract, not always yesterday)
    order = np.lexsort([feat_df['quote_date'], *[feat_df[c] for c in reversed(CONTRACT_KEY)]])
    ordered = feat_df.iloc[order]
    prev_date = ordered.groupby(CONTRACT_KEY, sort=False)['quote_date'].shift(1)
    trading_days = pd.Series(np.sort(feat_df['quote_date'].unique()))
    pos = pd.Series(trading_days.index, index=trading_days)
    gap = (ordered['quote_date'].map(pos) - prev_date.map(pos)).dropna()
    print("\n-- mid_over_S_lag1 --")
    print(f"Missing (no earlier row for the contract): {feat_df['mid_over_S_lag1'].isna().mean():.1%}")
    print(f"Of the rest, from the previous trading day: {(gap == 1).mean():.1%}  "
          f"(max gap {int(gap.max())} trading days)")

    print("\n-- Sample rows --")
    show = ["quote_date", "option_type", "underlying_last", "strike", "dte", "mid"] + list(feats.columns)
    print(feat_df[show].sample(5, random_state=0).to_string())

    return feat_df


if __name__ == "__main__":
    main()
