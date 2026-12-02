"""
Cox-Ross-Rubinstein (CRR) binomial tree option pricer.

Independent of Black-Scholes-Merton: prices are built by backward induction
on a recombining stock-price lattice. Supports American (early exercise)
and European options.

Inputs: S (underlying), K (strike), T (years), r (risk-free rate),
sigma (volatility), is_call, N (steps), q (continuous dividend yield).

Three trees, differing only in the volatility input (see VOL_INPUTS):
    hist_vol  no-lag model: 60-day realized vol through the previous day
    iv_lag1   lag model: the contract's IV on its previous quote date
    iv        diagnostic only: today's IV, backed out of today's mid (leaks the
              answer). Used to explain the other two trees' errors, never as a model.

Run on its own to check the pricer (from the repository root):
    python -m model.binomial_tree                    # random sample of 2000 rows
    python -m model.binomial_tree --sample 0         # every row
    python -m model.binomial_tree --workers 1        # no parallel processes (for debugging)
    python -m model.binomial_tree --steps 200        # change the number of tree steps

author: Sivant
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def payoff(S, K, is_call):
    return np.maximum(S - K, 0.0) if is_call else np.maximum(K - S, 0.0)


def binomial_price(S, K, T, r, sigma, is_call, N=500, q=0.0, american=True):
    # Expired or zero-vol: option is worth intrinsic value
    if T <= 0 or sigma <= 0:
        return float(payoff(S, K, is_call))

    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"risk-neutral probability out of [0, 1]: p={p:.4f}; increase N")
    disc = np.exp(-r * dt)

    # Option values at expiry; j = number of up moves
    j = np.arange(N + 1)
    V = payoff(S * u**j * d**(N - j), K, is_call)

    # Backward induction
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if american:
            j = np.arange(i + 1)
            V = np.maximum(V, payoff(S * u**j * d**(i - j), K, is_call))

    return float(V[0])


# Volatility column -> role of the tree priced with it
VOL_INPUTS = {
    'hist_vol': 'no-lag model',
    'iv_lag1': 'lag model',
    'iv': 'diagnostic (same-day IV, leaks)',
}


def evaluate(df, price_col='bin_price', title=None, within_dollars=1.0):
    """
    Compare model prices to market quotes, split into calls, puts and all.

    Needs columns: price_col, 'mid', 'bid', 'ask', 'option_type'.
    Error is model - mid, so a positive mean error means the model overprices.
    within_spread: share with bid <= price <= ask. within_$1: share within
    `within_dollars` of the mid. Rows with no model price are skipped. Returns the summary DataFrame and prints it.
    """
    df = df.dropna(subset=[price_col, 'mid', 'bid', 'ask'])
    groups = [
        ('Calls', df[df['option_type'] == 'call']),
        ('Puts', df[df['option_type'] == 'put']),
        ('All', df),
    ]

    rows = {}
    for label, g in groups:
        err = g[price_col] - g['mid']
        rows[label] = {
            'n': len(g),
            'mean_error': err.mean(),
            'MAE': err.abs().mean(),
            'RMSE': np.sqrt((err ** 2).mean()),
            'within_spread': g[price_col].between(g['bid'], g['ask']).mean(),
            f'within_${within_dollars:g}': (err.abs() <= within_dollars).mean(),
        }

    summary = pd.DataFrame(rows).T
    summary['n'] = summary['n'].astype(int)

    print(f'\n{title or f"Binomial tree vs market mid ({price_col})"}:')
    print(summary.to_string(formatters={
        'mean_error': '${:.3f}'.format,
        'MAE': '${:.3f}'.format,
        'RMSE': '${:.3f}'.format,
        'within_spread': '{:.1%}'.format,
        f'within_${within_dollars:g}': '{:.1%}'.format,
    }))
    return summary


def explain_errors(df, vol_col):
    """
    How much of a tree's error comes from its volatility input?

    Compares the tree priced with vol_col to the tree priced with today's iv
    (which nearly reproduces the mid). Needs columns bin_<vol_col>, bin_iv, mid,
    vol_col and iv. Prints and returns a dict.
    """
    price, ref = f'bin_{vol_col}', 'bin_iv'
    d = df.dropna(subset=[price, ref])
    err = d[price] - d['mid']
    vol_gap = d[vol_col] - d['iv']
    out = {
        'n': len(d),
        'MAE': err.abs().mean(),
        'MAE with today\'s iv': (d[ref] - d['mid']).abs().mean(),
        'mean |vol gap| (vs iv)': vol_gap.abs().mean(),
        'corr(error, vol gap)': err.corr(vol_gap),
        # Share of the squared error removed by swapping in the right volatility
        'error explained by vol': 1 - ((d[ref] - d['mid']) ** 2).sum() / (err ** 2).sum(),
    }
    print(f'\nWhy {vol_col} misses (compared with today\'s iv):')
    for k, v in out.items():
        if k == 'n':
            print(f'  {k:<26}{v:,}')
        elif 'MAE' in k:
            print(f'  {k:<26}${v:.3f}')
        elif k.startswith('mean |vol'):
            print(f'  {k:<26}{v:.3f} ({v:.1%} vol points)')
        elif k.startswith('error explained'):
            print(f'  {k:<26}{v:.1%}')
        else:
            print(f'  {k:<26}{v:.3f}')
    return out


def price_batch(S, K, T, r, sigma, is_call, N=500, q=0.0, american=True):
    """
    Price many options at once with the same CRR tree as binomial_price().

    All inputs are 1-D arrays of the same length (q may be a scalar). Every option
    steps back through its tree together, so the Python loop runs N times per
    batch instead of N times per option. Rows with sigma <= 0 or missing get NaN;
    rows with T <= 0 get intrinsic value; rows whose risk-neutral probability
    falls outside [0, 1] get NaN (binomial_price() raises an error instead).
    """
    S, K, T, r, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma))
    q = np.broadcast_to(np.asarray(q, dtype=float), S.shape)
    sign = np.where(np.asarray(is_call, dtype=bool), 1.0, -1.0)  # call: S - K, put: K - S
    out = np.full(S.shape, np.nan)

    expired = (T <= 0) & (sigma > 0)
    out[expired] = np.maximum(sign[expired] * (S[expired] - K[expired]), 0.0)

    live = (T > 0) & (sigma > 0)  # NaN sigma fails sigma > 0, so it stays NaN
    if not live.any():
        return out
    s, k, sg, col = S[live], K[live], sign[live], live.nonzero()[0]

    dt = T[live] / N
    u = np.exp(sigma[live] * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r[live] - q[live]) * dt) - d) / (u - d)
    disc = np.exp(-r[live] * dt)

    # Column vectors so each option's parameters broadcast across its tree nodes
    u, p, disc, k, sg = (x[:, None] for x in (u, p, disc, k, sg))
    j = np.arange(N + 1)
    St = s[:, None] * u**j * (1.0 / u)**(N - j)  # stock at expiry, j = up moves
    V = np.maximum(sg * (St - k), 0.0)

    for _ in range(N):
        V = disc * (p * V[:, 1:] + (1.0 - p) * V[:, :-1])
        if american:
            St = St[:, :-1] * u  # node prices one step earlier: S u^j d^(i-j)
            np.maximum(V, sg * (St - k), out=V)

    prices = V[:, 0]
    prices[(p[:, 0] < 0) | (p[:, 0] > 1)] = np.nan
    out[col] = prices
    return out


def _price_chunk(args):
    """Worker for price_df(): unpacks one chunk for price_batch() (must be top level to pickle)."""
    arrays, N, american = args
    return price_batch(*arrays, N=N, american=american)


def price_df(df, vol_col='hist_vol', N=500, american=True, workers=None, chunk_size=2000):
    """
    Price every row with the binomial tree, using vol_col as sigma.
    Returns a Series named bin_<vol_col>; NaN where the volatility is missing or <= 0.

    Rows are split into chunks of chunk_size and priced by price_batch() in
    `workers` processes in parallel (None = all CPU cores, 1 = no extra processes).
    Needs columns: underlying_last, strike, T, r, is_call and vol_col
    (all added by clean_options() + build_features()).
    TSLA paid no dividends in the sample, so q = 0.
    """
    cols = ['underlying_last', 'strike', 'T', 'r', vol_col, 'is_call']
    data = [df[c].to_numpy(dtype=float) for c in cols]
    chunks = [
        ([x[i:i + chunk_size] for x in data], N, american)
        for i in range(0, len(df), chunk_size)
    ]

    workers = min(workers or os.cpu_count() or 1, len(chunks))
    if workers <= 1:
        results = [_price_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_price_chunk, chunks))  # keeps chunk order

    prices = np.concatenate(results) if results else np.array([])
    return pd.Series(prices, index=df.index, name=f'bin_{vol_col}')


def run_binomial(feat_df, N=500, sample=None, seed=0, workers=None):
    """
    Price options with the three trees in VOL_INPUTS and print the results.

    feat_df: output of build_features(). sample: number of random rows to price
    (None or 0 = all rows). workers: processes for price_df() (None = all CPU cores).
    Returns the priced rows with bin_hist_vol, bin_iv_lag1 and bin_iv columns added.
    """
    df = feat_df
    if sample and sample < len(df):
        df = df.sample(sample, random_state=seed)
    df = df.copy()

    for vol_col, role in VOL_INPUTS.items():
        print(f'Pricing {len(df):,} options with {vol_col} ({role}), N={N}...', end=' ', flush=True)
        start = time.perf_counter()
        df[f'bin_{vol_col}'] = price_df(df, vol_col, N=N, workers=workers)
        missing = df[f'bin_{vol_col}'].isna().sum()
        print(f'{time.perf_counter() - start:.1f}s ({missing:,} rows without a usable {vol_col})')

    # 1. Each tree on every row it can price
    print('\n=== All priceable rows ===')
    for vol_col, role in VOL_INPUTS.items():
        evaluate(df, f'bin_{vol_col}', title=f'{vol_col} tree, {role}')

    # 2. Same rows for every tree (iv_lag1 is missing when the contract has no earlier
    #    row), so the no-lag vs lag comparison is like for like
    common = df.dropna(subset=[f'bin_{v}' for v in VOL_INPUTS])
    print(f'\n=== Common rows (all three trees priced): {len(common):,} ===')
    for vol_col, role in VOL_INPUTS.items():
        evaluate(common, f'bin_{vol_col}', title=f'{vol_col} tree, {role}')

    # 3. How much of each model's error is just the wrong volatility
    print('\n=== Error explained by the volatility input (common rows) ===')
    for vol_col in ('hist_vol', 'iv_lag1'):
        explain_errors(common, vol_col)

    return df


def main():
    parser = argparse.ArgumentParser(description='Price TSLA options with CRR trees and score them')
    parser.add_argument('--sample', type=int, default=2000, help='rows to price (0 = all rows)')
    parser.add_argument('--steps', type=int, default=500, help='number of tree steps N')
    parser.add_argument('--seed', type=int, default=0, help='random seed for the sample')
    parser.add_argument('--workers', type=int, default=None, help='processes to use (default: all CPU cores)')
    args = parser.parse_args()

    from features.feature_engineering import build_features

    root = Path(__file__).resolve().parents[1]
    clean_df = pd.read_parquet(root / 'data' / 'cleaned' / 'tsla_clean.parquet')
    return run_binomial(build_features(clean_df), N=args.steps, sample=args.sample, seed=args.seed,
                        workers=args.workers)


if __name__ == '__main__':
    main()
