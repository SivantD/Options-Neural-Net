"""
Shared setup for every neural network in the project (winston_nn/, sivant_nn/, ...).

Everything that must match for models to be compared fairly lives here:
    - the data (cleaned options + build_features())
    - the chronological train / validation / test split
    - the target and the feature set of each experiment (no-lag, lag)
    - a scaler fitted on training dates only
    - converting predictions back to prices and scoring them
    - the baselines, scored on exactly the same rows
    - saving predictions in one format so models can be compared later

Model definitions do NOT go here: each person's architecture and its own
preprocessing live in their own folder.

Usage from a notebook in winston_nn/ or sivant_nn/:
    import sys; sys.path.insert(0, '..')          # repo root, so `common` imports
    from common import nn_common as nc

    df = nc.load_data()
    train, val, test = nc.split_data(df)          # test: only for final results
    X_train, y_train = nc.get_xy(train, 'no_lag')
    scaler = nc.Scaler().fit(X_train)
    ...
    nc.score(val, pred_over_S, name='my model (val)')

author: Sivant
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from features.feature_engineering import TARGET, FEATURES, LAG_FEATURES, CONTRACT_KEY, build_features

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / 'data' / 'cleaned' / 'tsla_clean.parquet'
PREDICTIONS_DIR = ROOT / 'data' / 'predictions'  # data/ is git-ignored

SEED = 42

## -- Chronological split ------------------------------------------------------
# Split by quote_date, never randomly: rows from the same day are highly related,
# so a random split would put near-copies of test rows into training.
#   train: 2016-01-04 .. 2020-12-31  (~59% of rows)
#   val:   2021-01-01 .. 2021-12-31  (~18%)  tuning, early stopping, model choice
#   test:  2022-01-01 .. 2023-12-29  (~23%)  final results only, once design is fixed
# No gap is needed between periods: features only use past data, and the target is
# the same day's quote, not a future price.
TRAIN_END = pd.Timestamp('2020-12-31')
VAL_END = pd.Timestamp('2021-12-31')
SPLITS = ('train', 'val', 'test')

## -- Experiments --------------------------------------------------------------
# no_lag:  the main result, same information as the BSM and binomial baselines.
# lag:     adds the contract's previous price; only rows where the lag exists.
# iv_lag1: adds the contract's previous IV (not its previous price); only rows where
#          iv_lag1 exists. Same definition as in winston_nn/mlp.py.
EXPERIMENTS = {
    'no_lag': FEATURES,
    'lag': FEATURES + LAG_FEATURES,
    'iv_lag1': FEATURES + ['iv_lag1'],
    # Previous day's at-the-money IV of the same expiry: every row has it (except the
    # first date), and it is always one day old (iv_lag1 can be weeks old after a big move)
    'atm_iv_lag1': FEATURES + ['atm_iv_lag1'],
    # Both: the expiry's fresh vol level plus the contract's own (possibly stale) IV.
    # Same rows as 'iv_lag1'.
    'iv_lag1_atm': FEATURES + ['iv_lag1', 'atm_iv_lag1'],
}


def load_data(path=CLEAN_PATH):
    """Cleaned TSLA options with all features (build_features()), sorted by date."""
    df = build_features(pd.read_parquet(path))
    return df.sort_values(['quote_date', *CONTRACT_KEY]).reset_index(drop=True)


def split_of(dates):
    """'train', 'val' or 'test' for each quote_date."""
    dates = pd.to_datetime(dates)
    return np.select([dates <= TRAIN_END, dates <= VAL_END], ['train', 'val'], 'test')


def split_data(df):
    """Return (train, val, test) DataFrames, split by quote_date."""
    split = split_of(df['quote_date'])
    return tuple(df[split == s] for s in SPLITS)


def experiment_rows(df, experiment):
    """Rows usable in an experiment: only rows where every feature it uses exists
    (for 'lag' and 'iv_lag1', the lag must exist)."""
    cols = EXPERIMENTS[experiment]
    return df.dropna(subset=cols)


def get_xy(df, experiment='no_lag'):
    """
    Feature matrix X (DataFrame) and target y (Series, mid_over_S) for an experiment.
    Drops rows the experiment can't use (see experiment_rows()).
    """
    rows = experiment_rows(df, experiment)
    return rows[EXPERIMENTS[experiment]], rows[TARGET]


## -- Scaling ------------------------------------------------------------------
class Scaler:
    """
    Standard scaling (subtract mean, divide by std), fitted on training rows only.

    Binary columns (default: is_call) are left as they are. Save the fitted scaler
    with the model, so the testing notebook transforms data exactly as training did.
    """

    def __init__(self, skip=('is_call',)):
        self.skip = list(skip)
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        cols = [c for c in X.columns if c not in self.skip]
        self.mean_ = X[cols].mean()
        self.std_ = X[cols].std().replace(0, 1.0)  # constant column: leave unscaled
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError('Scaler is not fitted; call fit() on the training rows first')
        X = X.copy()
        cols = list(self.mean_.index)
        X[cols] = (X[cols] - self.mean_) / self.std_
        return X

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def save(self, path):
        Path(path).write_text(json.dumps({
            'skip': self.skip,
            'mean': self.mean_.to_dict(),
            'std': self.std_.to_dict(),
        }, indent=2))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        scaler = cls(skip=d['skip'])
        scaler.mean_ = pd.Series(d['mean'])
        scaler.std_ = pd.Series(d['std'])
        return scaler


## -- Predictions and scoring --------------------------------------------------
def to_price(df, pred_over_S):
    """Convert predictions of mid_over_S back to dollar prices (× underlying_last)."""
    return pd.Series(np.asarray(pred_over_S, dtype=float), index=df.index) * df['underlying_last']


def score(df, pred_over_S, name='model', within_dollars=1.0):
    """
    Score predictions of mid_over_S against the market on df's rows.

    Prints and returns the same table as the baselines (MAE, RMSE, within bid-ask
    spread, within $1 of the mid, split into calls / puts / all), so every model is
    reported the same way. within_dollars changes the $1 tolerance.
    """
    from model.binomial_tree import evaluate
    scored = df[['option_type', 'mid', 'bid', 'ask']].assign(pred_price=to_price(df, pred_over_S))
    return evaluate(scored, 'pred_price', title=name, within_dollars=within_dollars)


def add_baselines(df, workers=None, N=500):
    """
    Add baseline prices to df's rows (returns a copy):
        bin_hist_vol  binomial tree with hist_vol  (no-lag baseline)
        bin_iv_lag1   binomial tree with iv_lag1   (lag baseline)
        bin_atm_iv_lag1  binomial tree with atm_iv_lag1 (previous day's ATM IV of the expiry)
        persistence   mid_over_S_lag1 × today's S  (lag baseline: yesterday's price)
    Score them with score(df, df[col] / df['underlying_last'], ...) or evaluate().
    Same-day iv is not included: it is a diagnostic, not a baseline.
    """
    from model.binomial_tree import price_df
    df = df.copy()
    for vol_col in ('hist_vol', 'iv_lag1', 'atm_iv_lag1'):
        df[f'bin_{vol_col}'] = price_df(df, vol_col, N=N, workers=workers)
    df['persistence'] = df['mid_over_S_lag1'] * df['underlying_last']
    return df


def save_predictions(df, pred_over_S, model_name, split):
    """
    Save one model's predictions on one split to data/predictions/<model>_<split>.parquet.

    Rows are identified by quote_date + contract, so different people's models can
    be joined and compared on exactly the same rows later.
    """
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}')
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out = df[['quote_date', *CONTRACT_KEY, 'underlying_last', 'mid', 'bid', 'ask']].copy()
    out['pred_over_S'] = np.asarray(pred_over_S, dtype=float)
    out['pred_price'] = out['pred_over_S'] * out['underlying_last']
    path = PREDICTIONS_DIR / f'{model_name}_{split}.parquet'
    out.to_parquet(path, index=False)
    return path


def set_seed(seed=SEED):
    """Seed Python, NumPy and (if installed) PyTorch / TensorFlow, for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
