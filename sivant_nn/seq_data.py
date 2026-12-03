"""
Stock-history sequences and PyTorch datasets for Sivant's sequence models
(1D-CNN, LSTM/GRU, vol-output network).

Each option row gets:
    seq      the last `window` trading days of TSLA stock features, ending on its
             quote_date (that day's close is underlying_last, so it is known)
    static   the experiment's table features (common.nn_common.EXPERIMENTS), scaled
    target   mid_over_S
    pricer   raw S, K, T, r, is_call, for the vol-output head's pricing formula

Windows are stored once per trading day (~2,000 days), not once per option row
(~195k rows); each row keeps the position of its day. Every option quoted on a
day shares that day's window.

Usage from a notebook in sivant_nn/:
    import sys; sys.path.insert(0, '..')
    from common import nn_common as nc
    import seq_data as sd

    df = nc.load_data()
    train, val, test = nc.split_data(df)
    data = sd.build_datasets(train, val, test, experiment='no_lag', window=60, channels=['ret'])
    data.train, data.val, data.test        # OptionSeqDataset
    loader = sd.make_loader(data.train, batch_size=512, shuffle=True)

author: Sivant
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from common import nn_common as nc
from features.feature_engineering import STOCK_PATH, TARGET

## -- Daily stock channels ------------------------------------------------------
# Each channel is one number per trading day, from split-adjusted prices.
CHANNELS = {
    'ret': 'daily log return of the close',
    'abs_ret': '|daily log return| (size of the move, either direction)',
    'range': 'log(high / low): intraday range, a volatility proxy',
    'vol_chg': 'daily change in log share volume',
}
PRICER_COLS = ['underlying_last', 'strike', 'T', 'r', 'is_call']
# Allowed base volatilities for the vol head (raw, unscaled). All leakage-safe: never
# same-day 'iv', which is backed out of the target.
BASE_VOLS = ('iv_lag1', 'atm_iv_lag1', 'hist_vol', 'hist_vol_20', 'hist_vol_60', 'hist_vol_120')
# Longest window every quote date can have: data/TSLA_stock.csv starts 2015-09-01.
# For longer windows, download earlier stock history (get_stock_div.py) first.
MAX_WINDOW = 85


def load_stock(path=STOCK_PATH):
    """Daily split-adjusted OHLCV from yfinance, indexed by date (from 2015-09-01)."""
    stock = pd.read_csv(path, skiprows=[1, 2], parse_dates=['Price'])  # rows 1-2: Ticker/Date headers
    return stock.rename(columns={'Price': 'Date'}).set_index('Date').sort_index()


def daily_channels(stock, channels):
    """DataFrame of the chosen channels, one row per trading day (first day dropped: no return)."""
    unknown = set(channels) - set(CHANNELS)
    if unknown:
        raise ValueError(f'unknown channels {sorted(unknown)}; choose from {list(CHANNELS)}')
    ret = np.log(stock['Close']).diff()
    all_channels = pd.DataFrame({
        'ret': ret,
        'abs_ret': ret.abs(),
        'range': np.log(stock['High'] / stock['Low']),
        'vol_chg': np.log(stock['Volume']).diff(),
    })
    return all_channels[list(channels)].iloc[1:]


def build_windows(daily, window):
    """
    Rolling windows of `window` days, ending on (and including) each date.

    Returns (dates, windows): dates are the window end dates with a full window,
    windows is a float32 array of shape (n_dates, window, n_channels), oldest day first.
    """
    values = daily.to_numpy(dtype=np.float32)
    if np.isnan(values).any():
        raise ValueError('stock channels contain NaN; check data/TSLA_stock.csv')
    if len(values) < window:
        raise ValueError(f'only {len(values)} stock days, fewer than window={window}')
    # sliding_window_view gives (n_dates, n_channels, window); move time to axis 1
    windows = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
    windows = np.ascontiguousarray(windows.transpose(0, 2, 1))
    return daily.index[window - 1:], windows


## -- Sequence scaling --------------------------------------------------------------
class SeqScaler:
    """
    Per-channel standard scaling for the stock windows, fitted on training days only.
    (Separate from nc.Scaler, which scales the table features.)
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, daily, end=nc.TRAIN_END):
        """Fit on the daily channel values up to `end` (default: last training date)."""
        train_days = daily.loc[:end]
        self.mean_ = train_days.mean().astype(np.float32)
        self.std_ = train_days.std().replace(0, 1.0).astype(np.float32)
        return self

    def transform(self, windows):
        """Scale an array of windows (n, window, n_channels)."""
        if self.mean_ is None:
            raise RuntimeError('SeqScaler is not fitted')
        return (windows - self.mean_.to_numpy()) / self.std_.to_numpy()

    def save(self, path):
        Path(path).write_text(json.dumps({'mean': self.mean_.to_dict(), 'std': self.std_.to_dict()}, indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        scaler = cls()
        scaler.mean_ = pd.Series(d['mean'], dtype=np.float32)
        scaler.std_ = pd.Series(d['std'], dtype=np.float32)
        return scaler


## -- Dataset -------------------------------------------------------------------------
class OptionSeqDataset(Dataset):
    """
    Option rows with their stock window, static features, target and pricer inputs.

    Indexing with a list of row positions returns a whole batch at once (see
    make_loader()), which is much faster than building batches row by row.
    `rows` is the DataFrame of the rows used, in dataset order: pass it to
    nc.score() / nc.save_predictions() together with the model's predictions.
    """

    def __init__(self, rows, windows, day_pos, static, target, pricer):
        self.rows = rows
        self.windows = torch.as_tensor(windows)                  # (n_days, window, C), shared
        # torch.tensor copies: pandas can hand back read-only arrays
        self.day_pos = torch.tensor(day_pos, dtype=torch.long)       # (n,) row -> day
        self.static = torch.tensor(static, dtype=torch.float32)      # (n, n_features)
        self.target = torch.tensor(target, dtype=torch.float32)      # (n,)
        self.pricer = torch.tensor(pricer, dtype=torch.float32)      # (n, 5): S, K, T, r, is_call

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long)
        return {
            'seq': self.windows[self.day_pos[idx]],
            'static': self.static[idx],
            'target': self.target[idx],
            'pricer': self.pricer[idx],
        }

    @property
    def n_static(self):
        return self.static.shape[1]

    @property
    def n_channels(self):
        return self.windows.shape[2]

    @property
    def n_days(self):
        """Distinct trading days (= distinct sequences) behind this dataset's rows."""
        return int(self.day_pos.unique().numel())


def make_loader(ds, batch_size=512, shuffle=False, seed=None):
    """
    DataLoader yielding whole batches (dicts of tensors) from an OptionSeqDataset.
    Use shuffle=True for training; keep shuffle=False for predicting, so predictions
    stay in the order of ds.rows.
    """
    if shuffle:
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        sampler = RandomSampler(ds, generator=gen)
    else:
        sampler = SequentialSampler(ds)
    batches = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
    # batch_size=None: the dataset already returns a full batch for each list of indices
    return DataLoader(ds, sampler=batches, batch_size=None)


@dataclass
class SeqData:
    """Everything build_datasets() makes; save the scalers and settings with the model."""
    train: OptionSeqDataset
    val: OptionSeqDataset
    test: OptionSeqDataset
    static_scaler: nc.Scaler
    seq_scaler: SeqScaler
    experiment: str
    window: int
    channels: list
    base_vol: str = None

    def save_scalers(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.static_scaler.save(folder / 'static_scaler.json')
        self.seq_scaler.save(folder / 'seq_scaler.json')


def build_datasets(train, val, test, experiment='no_lag', window=60, channels=('ret',), stock=None,
                   base_vol=None):
    """
    Build train / val / test OptionSeqDatasets from nc.split_data() output.

    experiment: 'no_lag' or 'lag' (nc.EXPERIMENTS); 'lag' keeps only rows with lags.
    window:     trading days of stock history per sequence, ending on the quote date.
                At most MAX_WINDOW: the stock data starts 2015-09-01, 85 trading days
                before the first quote date (2016-01-04).
    channels:   daily stock channels, keys of CHANNELS.
    base_vol:   for the vol head: a column of BASE_VOLS (e.g. 'iv_lag1') whose raw value
                is added as a 6th `pricer` column. The head scales it up or down. Rows
                must have it (use an experiment that includes it).
    Both scalers are fitted on training data only.
    """
    channels = list(channels)
    if base_vol is not None and base_vol not in BASE_VOLS:
        raise ValueError(f'base_vol must be one of {BASE_VOLS} (never same-day iv), not {base_vol!r}')
    pricer_cols = PRICER_COLS + ([base_vol] if base_vol else [])
    stock = load_stock() if stock is None else stock
    daily = daily_channels(stock, channels)
    dates, windows = build_windows(daily, window)
    # Fit on training days only (up to TRAIN_END); val/test days are never used for scaling
    seq_scaler = SeqScaler().fit(daily, end=nc.TRAIN_END)
    windows = seq_scaler.transform(windows).astype(np.float32)
    pos_of_date = pd.Series(np.arange(len(dates)), index=dates)

    splits = {name: nc.experiment_rows(part, experiment) for name, part in zip(nc.SPLITS, (train, val, test))}
    features = nc.EXPERIMENTS[experiment]
    static_scaler = nc.Scaler().fit(splits['train'][features])

    datasets = {}
    for name, rows in splits.items():
        day_pos = rows['quote_date'].dt.normalize().map(pos_of_date)
        if day_pos.isna().any():
            missing = rows.loc[day_pos.isna(), 'quote_date'].dt.date.unique()
            raise ValueError(f'{name}: {len(missing)} quote dates have no full {window}-day stock '
                             f'window, e.g. {missing[:3]}')
        if base_vol and (rows[base_vol].isna().any() or (rows[base_vol] <= 0).any()):
            raise ValueError(f'{name}: {base_vol} is missing or <= 0 on some rows; use an experiment '
                             f'that includes it (e.g. experiment={base_vol!r})')
        datasets[name] = OptionSeqDataset(
            rows=rows,
            windows=windows,
            day_pos=day_pos.to_numpy(dtype=np.int64),
            static=static_scaler.transform(rows[features]).to_numpy(dtype=np.float32),
            target=rows[TARGET].to_numpy(dtype=np.float32),
            pricer=rows[pricer_cols].to_numpy(dtype=np.float32),
        )

    return SeqData(**datasets, static_scaler=static_scaler, seq_scaler=seq_scaler,
                   experiment=experiment, window=window, channels=channels, base_vol=base_vol)


## -- Checks ------------------------------------------------------------------------
def check_windows(df, window=60, stock=None):
    """
    Sanity checks; raises AssertionError if one fails, prints a summary otherwise.
        1. every option quote date has a stock date (same trading calendar)
        2. every quote date has a full window (no missing days at the start)
        3. raw 'ret' windows reproduce the rv_20d feature from features/ (same
           returns, same dates), i.e. the windows end on the right day
    """
    stock = load_stock() if stock is None else stock
    daily = daily_channels(stock, ['ret'])
    quote_dates = pd.DatetimeIndex(df['quote_date'].dt.normalize().unique())

    missing = quote_dates.difference(daily.index)
    assert missing.empty, f'{len(missing)} quote dates are not stock trading days, e.g. {list(missing[:3])}'

    dates, windows = build_windows(daily, window)
    short = quote_dates.difference(dates)
    assert short.empty, f'{len(short)} quote dates lack a full {window}-day window, e.g. {list(short[:3])}'

    # rv_20d = std (ddof=1) of the 20 daily log returns ending on quote_date, x sqrt(252)
    if window >= 20:
        pos = pd.Series(np.arange(len(dates)), index=dates)
        per_day = df.groupby(df['quote_date'].dt.normalize())['rv_20d'].first()
        rv = windows[pos[per_day.index].to_numpy(), -20:, 0].std(axis=1, ddof=1) * np.sqrt(252)
        gap = np.abs(rv - per_day.to_numpy()).max()
        assert gap < 1e-4, f'windows disagree with rv_20d (max gap {gap:.2e}): window end date is off'
    else:
        gap = float('nan')

    print(f'check_windows OK: {len(quote_dates):,} quote dates, all with a full {window}-day window; '
          f'max gap vs rv_20d {gap:.1e}')
