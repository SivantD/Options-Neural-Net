"""
Optuna hyperparameter tuning for Sivant's sequence models.

Each trial: Optuna suggests settings -> models.build() -> train_utils.train() on
2016-2020 with early stopping on 2021 -> best val MAE of mid_over_S is the score.
Optuna's pruner stops trials that are clearly worse than earlier ones at the
same epoch. The test set (2022-2023) is never touched here.

Every trial is saved in a SQLite database (runs/optuna.db), so a study that
stops partway can be resumed, and finished studies can be reloaded and plotted.

Usage from a notebook in sivant_nn/:
    import tuning
    study = tuning.tune('cnn', experiment='no_lag', channels=['ret'])   # 75 trials
    tuning.trials_table(study).head()
    config = tuning.best_config(study)        # -> train_utils.fit_final(models.build, ...)

author: Sivant
"""

import time

import optuna

from common import nn_common as nc
import models
import seq_data as sd
import train_utils as tu

N_TRIALS = 75                         # same budget for every model
STORAGE = f"sqlite:///{tu.RUNS_DIR / 'optuna.db'}"
WINDOWS = [20, 40, 60, 85]            # 85 = sd.MAX_WINDOW

# Training settings fixed for every trial (not tuned)
TRIAL_DEFAULTS = {
    'max_epochs': 100,
    'patience': 10,
}


## -- Search spaces ------------------------------------------------------------------
# Learning-rate ranges. A vol head built on a lagged IV (iv_lag1, atm_iv_lag1) starts at
# an already good price and
# only learns a small correction: at lr 1e-3 it overfits the training years' call/put
# bias within one epoch, so it gets smaller steps. Everything else (direct head, vol head
# without a base or with a historical-vol base) uses the normal range; with lr 1e-5 a
# hist_vol-based vol head barely moves from its start.
LR_RANGES = {'normal': (1e-4, 3e-3), 'small': (1e-5, 1e-3)}


def lr_range_for(head, base_vol):
    lagged_iv = base_vol in ('iv_lag1', 'atm_iv_lag1')
    return LR_RANGES['small' if head == 'vol' and lagged_iv else 'normal']


def suggest_common(trial, head='direct', base_vol=None):
    """Settings tuned for every model (plus the correction cap for a vol head with a base)."""
    lo, hi = lr_range_for(head, base_vol)
    params = {
        'lr': trial.suggest_float('lr', lo, hi, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
        'dropout': trial.suggest_float('dropout', 0.0, 0.3),
        'window': trial.suggest_categorical('window', WINDOWS),
        'head_size': trial.suggest_categorical('head_size', [16, 32, 64]),
        'batch_size': trial.suggest_categorical('batch_size', [256, 512, 1024]),
    }
    if head == 'vol' and base_vol is not None:
        # Largest allowed |log(sigma / base)|: 0.25 lets sigma move about +-28% from the base
        params['vol_adj_max'] = trial.suggest_categorical('vol_adj_max', [0.25, 0.5, 1.0])
    return params


def suggest_cnn(trial, head='direct', base_vol=None):
    return {
        **suggest_common(trial, head, base_vol),
        'encoder': 'cnn',
        'filters': trial.suggest_categorical('filters', [8, 16, 32]),
        'conv_layers': trial.suggest_int('conv_layers', 2, 4),
        'kernel_size': trial.suggest_categorical('kernel_size', [3, 5]),
    }


SEARCH_SPACES = {
    'cnn': suggest_cnn,
    # 'lstm': suggest_lstm,   # with the LSTM encoder
}


## -- Tuning ---------------------------------------------------------------------------
class _DataCache:
    """Builds the datasets once per window length and reuses them across trials."""

    def __init__(self, experiment, channels, base_vol=None):
        df = nc.load_data()
        self.splits = nc.split_data(df)
        self.experiment, self.channels, self.base_vol = experiment, list(channels), base_vol
        self.stock = sd.load_stock()
        self._cache = {}

    def get(self, window):
        if window not in self._cache:
            self._cache[window] = sd.build_datasets(*self.splits, experiment=self.experiment,
                                                    window=window, channels=self.channels,
                                                    stock=self.stock, base_vol=self.base_vol)
        return self._cache[window]


def study_name_for(model_type, experiment, channels, head='direct'):
    """e.g. cnn_no_lag_ret (direct head) or cnn_iv_lag1_ret_vol (vol head)."""
    name = f"{model_type}_{experiment}_{'-'.join(channels)}"
    return name if head == 'direct' else f'{name}_{head}'


def tune(model_type='cnn', experiment='no_lag', channels=('ret',), n_trials=N_TRIALS,
         study_name=None, storage=STORAGE, base_config=None, seed=nc.SEED, base_vol=None,
         verbose=True):
    """
    Run (or resume) an Optuna study until it has n_trials finished trials.

    model_type:  key of SEARCH_SPACES ('cnn').
    experiment:  'no_lag' or 'lag'. channels: stock channels (seq_data.CHANNELS).
    base_config: fixed settings applied to every trial (e.g. {'loss': 'huber'},
                 {'head': 'vol'}); tuned settings override them.
    base_vol:    vol head only: base volatility column (e.g. 'iv_lag1'); sets
                 vol_base and adds the raw column to the batches.
    Resuming: calling tune() again with the same study name continues the study;
    finished and pruned trials count towards n_trials, failed ones don't.
    Returns the optuna Study.
    """
    if model_type not in SEARCH_SPACES:
        raise ValueError(f'unknown model_type {model_type!r}; available: {list(SEARCH_SPACES)}')
    channels = list(channels)
    base = {**TRIAL_DEFAULTS, **(base_config or {}), 'seed': seed}
    if base_vol is not None:
        base['vol_base'] = base_vol
    head = base.get('head', 'direct')
    if head != 'vol' and base_vol is not None:
        raise ValueError("base_vol is only used by the vol head; add 'head': 'vol' to base_config")
    study_name = study_name or study_name_for(model_type, experiment, channels, head)
    tu.RUNS_DIR.mkdir(parents=True, exist_ok=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Don't prune during the first 10 trials (no reference yet) or the first 5 epochs
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
    study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True,
                                direction='minimize', pruner=pruner)
    # Seed the sampler with seed + trials so far: a fresh study is repeatable, and a
    # resumed one draws new settings instead of repeating the first trials' draws.
    study.sampler = optuna.samplers.TPESampler(seed=seed + len(study.trials))
    # Stored with the study so best_config() can rebuild the full config later
    study.set_user_attr('model_type', model_type)
    study.set_user_attr('experiment', experiment)
    study.set_user_attr('channels', channels)
    study.set_user_attr('base_vol', base_vol)
    study.set_user_attr('base_config', base)

    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
               for t in study.trials)
    remaining = n_trials - done
    if remaining <= 0:
        if verbose:
            print(f'{study_name}: already has {done} finished trials; best val MAE {study.best_value:.5f}')
        return study

    cache = _DataCache(experiment, channels, base_vol)
    suggest = SEARCH_SPACES[model_type]

    def objective(trial):
        cfg = {**base, **suggest(trial, head, base_vol)}
        data = cache.get(cfg['window'])
        nc.set_seed(seed)
        model = models.build({**models.data_dims(data), **cfg})
        trial.set_user_attr('n_params', models.count_parameters(model))
        start = time.perf_counter()
        try:
            result = tu.train(model, data, cfg, trial=trial, verbose=False)
        finally:
            trial.set_user_attr('seconds', round(time.perf_counter() - start, 1))
        trial.set_user_attr('best_epoch', result.best_epoch)
        trial.set_user_attr('epochs_run', result.epochs_run)
        return result.best_val_mae

    def progress(study, trial):
        if not verbose:
            return
        value = f'{trial.value:.5f}' if trial.value is not None else '-'
        best = f'{study.best_value:.5f}' if any(
            t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else '-'
        print(f"trial {trial.number:3d} {trial.state.name:8s} val MAE {value}  best {best}  "
              f"{trial.user_attrs.get('seconds', 0):5.0f}s  {trial.params}")

    if verbose:
        print(f'{study_name}: {done} trials done, running {remaining} more')
    # A trial whose loss blows up (FloatingPointError) is marked FAIL and doesn't count
    study.optimize(objective, n_trials=remaining, callbacks=[progress], catch=(FloatingPointError,))
    if verbose:
        print(f'{study_name}: best val MAE {study.best_value:.5f} (trial {study.best_trial.number})')
    return study


## -- Results -------------------------------------------------------------------------
def load_study(study_name, storage=STORAGE):
    return optuna.load_study(study_name=study_name, storage=storage)


def best_config(study):
    """
    Full config of the best trial (fixed settings + tuned settings + data settings),
    ready for train_utils.fit_final(models.build, data, config). Build the datasets
    with the same experiment, window, channels and base_vol.
    """
    attrs = study.user_attrs
    return {**attrs['base_config'], **study.best_trial.params,
            'encoder': attrs['model_type'], 'experiment': attrs['experiment'],
            'channels': attrs['channels'], 'base_vol': attrs.get('base_vol')}


def trials_table(study):
    """One row per trial, best first: score, state, settings, time, epochs, size."""
    df = study.trials_dataframe(attrs=('number', 'value', 'state', 'params', 'user_attrs'))
    df.columns = [c.replace('params_', '').replace('user_attrs_', '') for c in df.columns]
    return df.rename(columns={'value': 'val_mae'}).sort_values('val_mae').reset_index(drop=True)
