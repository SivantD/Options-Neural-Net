"""
Training, prediction and saving for Sivant's sequence models.

One training loop for every model (1D-CNN, LSTM/GRU, vol-output), so they differ
only in architecture. A model is any torch.nn.Module with

    forward(seq, static, pricer) -> tensor of shape (batch,)   # predicted mid_over_S

(see seq_data.py for the batch contents). Direct heads ignore `pricer`; the vol
head uses it to turn sigma into a price.

Usage:
    import train_utils as tu
    result = tu.train(model, data, config)            # data = sd.build_datasets(...)
    pred = tu.predict(model, data.val)                # in the order of data.val.rows
    nc.score(data.val.rows, pred, name='CNN (val)')
    tu.save_run('cnn_v1', model, data, config, result)

author: Sivant
"""

import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import nn_common as nc

RUNS_DIR = Path(__file__).resolve().parent / 'runs'  # git-ignored

# Defaults for every setting train() reads; a config only needs what it changes.
DEFAULTS = {
    'lr': 1e-3,
    'weight_decay': 1e-5,
    'batch_size': 512,
    'max_epochs': 100,
    'patience': 10,          # epochs without val improvement before stopping
    'min_delta': 0.0,        # val MAE must improve by more than this to count
    'lr_factor': 0.5,        # ReduceLROnPlateau: multiply lr by this...
    'lr_patience': 4,        # ...after this many epochs without improvement (0 = off)
    'loss': 'mse',           # 'mse' or 'huber'
    'huber_delta': 1.0,      # in percent of S (see LOSS_SCALE)
    'grad_clip': 1.0,        # max gradient norm (0 = off); matters most for LSTMs
    'seed': nc.SEED,
    'device': None,          # None = get_device()
}

# mid_over_S is ~0.01-0.2, so errors are tiny numbers. The loss is computed in
# percent of S (error x 100): MSE stays well scaled and huber_delta=1 means 1% of S.
# Selection and early stopping use plain MAE of mid_over_S, the tuning metric.
LOSS_SCALE = 100.0


def get_device(prefer=None):
    """'cuda' if available, else Apple GPU 'mps', else 'cpu'. `prefer` forces one."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def full_config(config):
    """config with DEFAULTS filled in for every setting it leaves out."""
    return {**DEFAULTS, **(config or {})}


## -- Data on the device --------------------------------------------------------
class DeviceData:
    """
    An OptionSeqDataset's tensors moved to the device once. The datasets are small
    (a few MB), so keeping them there avoids copying every batch from the CPU.
    """

    def __init__(self, ds, device):
        self.device = device
        self.windows = ds.windows.to(device)
        self.day_pos = ds.day_pos.to(device)
        self.static = ds.static.to(device)
        self.target = ds.target.to(device)
        self.pricer = ds.pricer.to(device)
        self.n = len(ds)

    def batches(self, batch_size, shuffle=False, generator=None):
        """Yield (seq, static, pricer, target) batches; unshuffled order = dataset order."""
        order = torch.randperm(self.n, generator=generator) if shuffle else torch.arange(self.n)
        for start in range(0, self.n, batch_size):
            idx = order[start:start + batch_size].to(self.device)
            yield (self.windows[self.day_pos[idx]], self.static[idx], self.pricer[idx], self.target[idx])


def _as_device_data(ds, device):
    return ds if isinstance(ds, DeviceData) else DeviceData(ds, device)


## -- Loss and evaluation -----------------------------------------------------------
def make_loss(config):
    if config['loss'] == 'mse':
        base = nn.MSELoss()
    elif config['loss'] == 'huber':
        base = nn.HuberLoss(delta=config['huber_delta'])
    else:
        raise ValueError(f"loss must be 'mse' or 'huber', not {config['loss']!r}")
    return lambda pred, target: base(pred * LOSS_SCALE, target * LOSS_SCALE)


@torch.no_grad()
def _predict_device(model, dd, batch_size=8192):
    model.eval()
    return torch.cat([model(seq, static, pricer) for seq, static, pricer, _ in dd.batches(batch_size)])


@torch.no_grad()
def _val_metrics(model, dd):
    """(MAE, RMSE) of mid_over_S on a DeviceData. MAE is the tuning and early-stopping metric."""
    err = _predict_device(model, dd) - dd.target
    return err.abs().mean().item(), err.pow(2).mean().sqrt().item()


## -- Training ------------------------------------------------------------------------
@dataclass
class TrainResult:
    best_val_mae: float                 # MAE of mid_over_S at the best epoch
    best_epoch: int                     # 0 = the untrained model was best
    epochs_run: int
    stopped_early: bool
    seconds: float
    history: pd.DataFrame = field(repr=False)  # one row per epoch

    def summary(self):
        return (f'best val MAE {self.best_val_mae:.5f} (x S) at epoch {self.best_epoch}/{self.epochs_run}'
                f'{", stopped early" if self.stopped_early else ""}, {self.seconds:.0f}s')


def train(model, data, config=None, trial=None, verbose=True):
    """
    Train `model` on data.train with early stopping on data.val; returns a TrainResult.

    data:    SeqData from seq_data.build_datasets() (needs .train and .val).
    config:  settings (see DEFAULTS); unknown keys are ignored, so the same dict can
             also hold model and data settings.
    trial:   an Optuna trial. If given, val MAE is reported after every epoch and
             the trial is stopped (optuna.TrialPruned) when Optuna judges it hopeless.

    The model ends up with the weights of its best epoch (lowest val MAE). The
    untrained model is scored as epoch 0 and can be kept: for the vol head it is
    the baseline (sigma = base vol), so training can't leave it worse than that.
    Seeds torch from config['seed'] for the batch order; seed before building the
    model (nc.set_seed) so its starting weights are repeatable too.
    """
    cfg = full_config(config)
    device = get_device(cfg['device'])
    model.to(device)
    train_dd = _as_device_data(data.train, device)
    val_dd = _as_device_data(data.val, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=cfg['lr_factor'], patience=cfg['lr_patience'])
        if cfg['lr_patience'] > 0 else None)
    loss_fn = make_loss(cfg)
    gen = torch.Generator().manual_seed(int(cfg['seed']))

    history, bad_epochs, stopped_early = [], 0, False
    start = time.perf_counter()

    # Epoch 0: score the untrained model, so it can be kept if training never beats it
    val_mae, val_rmse = _val_metrics(model, val_dd)
    best_mae, best_epoch, best_state = val_mae, 0, copy.deepcopy(model.state_dict())
    history.append({'epoch': 0, 'train_loss': float('nan'), 'train_rmse': float('nan'),
                    'val_mae': val_mae, 'val_rmse': val_rmse,
                    'lr': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - start})
    if verbose:
        print(f'epoch   0  (untrained)          val MAE {val_mae:.5f}')

    for epoch in range(1, cfg['max_epochs'] + 1):
        t0 = time.perf_counter()
        model.train()
        total, n = 0.0, 0
        for seq, static, pricer, target in train_dd.batches(cfg['batch_size'], shuffle=True, generator=gen):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(seq, static, pricer), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'loss became {loss.item()} in epoch {epoch}; '
                                         'try a lower lr or check the inputs')
            loss.backward()
            if cfg['grad_clip'] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()
            total += loss.item() * len(target)
            n += len(target)

        val_mae, val_rmse = _val_metrics(model, val_dd)
        lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            scheduler.step(val_mae)
        # train_rmse comes free from the MSE loss (in mid_over_S units). It averages over
        # the epoch while the weights change and dropout is on, so it runs slightly high.
        # With the Huber loss it isn't available (NaN).
        train_rmse = math.sqrt(total / n) / LOSS_SCALE if cfg['loss'] == 'mse' else float('nan')
        history.append({'epoch': epoch, 'train_loss': total / n, 'train_rmse': train_rmse,
                        'val_mae': val_mae, 'val_rmse': val_rmse,
                        'lr': lr, 'seconds': time.perf_counter() - t0})

        improved = val_mae < best_mae - cfg['min_delta']
        if improved:
            best_mae, best_epoch, bad_epochs = val_mae, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

        if verbose:
            print(f'epoch {epoch:3d}  train loss {total / n:.5f}  val MAE {val_mae:.5f}'
                  f'  lr {lr:.1e}  {history[-1]["seconds"]:.1f}s{"  *" if improved else ""}')

        if trial is not None:
            import optuna
            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f'pruned at epoch {epoch} (val MAE {val_mae:.5f})')

        if bad_epochs >= cfg['patience']:
            stopped_early = True
            break

    model.load_state_dict(best_state)
    result = TrainResult(best_val_mae=best_mae, best_epoch=best_epoch, epochs_run=epoch,
                         stopped_early=stopped_early, seconds=time.perf_counter() - start,
                         history=pd.DataFrame(history))
    if verbose:
        print(result.summary())
    return result


## -- Prediction ----------------------------------------------------------------------
def predict(model, ds, device=None):
    """Predicted mid_over_S as a NumPy array, in the order of ds.rows."""
    device = get_device(device) if device else next(model.parameters()).device
    return _predict_device(model, _as_device_data(ds, device)).cpu().numpy()


@torch.no_grad()
def predict_sigma(model, ds, device=None, batch_size=8192):
    """Volatility sigma a vol-head model uses for each row, as NumPy, in the order of ds.rows."""
    if not hasattr(model, 'sigma'):
        raise TypeError('model has no vol head (build it with head="vol")')
    device = get_device(device) if device else next(model.parameters()).device
    dd = _as_device_data(ds, device)
    model.eval()
    return torch.cat([model.sigma(seq, static, pricer)
                      for seq, static, pricer, _ in dd.batches(batch_size)]).cpu().numpy()


def predict_ensemble(models, ds, device=None):
    """Average prediction of several models (e.g. the same settings with different seeds)."""
    return np.mean([predict(m, ds, device) for m in models], axis=0)


def fit_final(build_fn, data, config, seeds=(0, 1, 2), verbose=False):
    """
    Final fit (Option A): train the chosen settings once per seed on 2016-2020 with
    early stopping on 2021. build_fn(config) must return a new, untrained model.

    Returns (models, results). Score with predict_ensemble(models, ds); the spread of
    results[i].best_val_mae shows how much a single seed can vary.
    """
    models, results = [], []
    for seed in seeds:
        cfg = {**config, 'seed': seed}
        nc.set_seed(seed)
        model = build_fn(cfg)
        result = train(model, data, cfg, verbose=verbose)
        print(f'seed {seed}: {result.summary()}')
        models.append(model)
        results.append(result)
    maes = [r.best_val_mae for r in results]
    print(f'val MAE over {len(seeds)} seeds: mean {np.mean(maes):.5f}, std {np.std(maes):.5f}')
    return models, results


## -- Comparing models ----------------------------------------------------------------
DTE_BINS = (0, 14, 30, 60, 180)   # days to expiry buckets for compare()
WITHIN_DOLLARS = 1.0              # tolerance for compare()'s within_$ column


def compare(rows, preds, dte_bins=DTE_BINS, within_dollars=WITHIN_DOLLARS):
    """
    Compare several models' predictions on the same rows.

    rows:  DataFrame of option rows (e.g. ds.rows) with mid, bid, ask, mid_over_S,
           underlying_last, option_type, dte.
    preds: {name: predicted mid_over_S}, each aligned with rows. Rows where any
           model has no prediction (NaN) are dropped for every model, so all models
           are scored on identical rows.
    Returns {'overall', 'by_type', 'by_dte'} DataFrames, one row per model:
        overall: n, MAE of mid_over_S, mean error / MAE / RMSE in $, share inside bid-ask
                 (bid <= price <= ask), share within `within_dollars` of the mid (within_$1)
        by_type: MAE in $ for calls and puts
        by_dte:  MAE in $ per days-to-expiry bucket
    """
    P = pd.DataFrame({name: np.asarray(p, dtype=float) for name, p in preds.items()}, index=rows.index)
    keep = P.notna().all(axis=1)
    rows, P = rows[keep], P[keep]
    S, mid = rows['underlying_last'], rows['mid']
    dte_bucket = pd.cut(rows['dte'], list(dte_bins))

    overall, by_type, by_dte = {}, {}, {}
    for name in P.columns:
        price = P[name] * S
        err = price - mid
        overall[name] = {
            'n': len(rows),
            'MAE_over_S': (P[name] - rows['mid_over_S']).abs().mean(),
            'mean_error_$': err.mean(),
            'MAE_$': err.abs().mean(),
            'RMSE_$': np.sqrt((err ** 2).mean()),
            'within_spread': price.between(rows['bid'], rows['ask']).mean(),
            f'within_${within_dollars:g}': (err.abs() <= within_dollars).mean(),
        }
        by_type[name] = err.abs().groupby(rows['option_type']).mean()
        by_dte[name] = err.abs().groupby(dte_bucket, observed=True).mean()

    out = {
        'overall': pd.DataFrame(overall).T.astype({'n': int}),
        'by_type': pd.DataFrame(by_type).T.add_prefix('MAE_$_'),
        'by_dte': pd.DataFrame(by_dte).T,
    }
    out['by_dte'].columns = [f'MAE_$ dte {c}' for c in out['by_dte'].columns]
    return out


## -- Saving and loading --------------------------------------------------------------
def save_run(name, model, data, config, result=None):
    """
    Save a trained model to runs/<name>/: weights, settings, both scalers and the
    training history, so it can be reloaded and used without retraining.
    """
    folder = RUNS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / 'model.pt')
    meta = {
        'config': full_config(config),
        'data': {'experiment': data.experiment, 'window': data.window, 'channels': data.channels,
                 'base_vol': data.base_vol,
                 'train_end': str(nc.TRAIN_END.date()), 'val_end': str(nc.VAL_END.date())},
    }
    if result is not None:
        meta['result'] = {'best_val_mae': result.best_val_mae, 'best_epoch': result.best_epoch,
                          'epochs_run': result.epochs_run, 'stopped_early': result.stopped_early,
                          'seconds': result.seconds}
        result.history.to_csv(folder / 'history.csv', index=False)
    (folder / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    data.save_scalers(folder)
    return folder


def load_run(name, build_fn, device=None):
    """
    Reload a saved run. build_fn(config) must build the same (untrained) architecture.
    Returns (model, meta); meta['data'] holds the experiment, window and channels to
    rebuild the datasets with (sd.build_datasets(..., **meta['data'] settings)).
    """
    folder = RUNS_DIR / name
    meta = json.loads((folder / 'run.json').read_text())
    model = build_fn(meta['config'])
    device = get_device(device)
    model.load_state_dict(torch.load(folder / 'model.pt', map_location=device))
    model.to(device).eval()
    return model, meta
