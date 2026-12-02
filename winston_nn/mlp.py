"""Basic PyTorch MLP using the project's shared chronological split.

Run from the repo root: python -m winston_nn.mlp
Test evaluation is opt-in: python -m winston_nn.mlp --evaluate-test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import nn_common as nc

# Keep shared experiments unchanged: 'lag' means previous option price there.
# This additional experiment uses previous IV, without the lagged-price feature.
EXPERIMENTS = {
    **{name: list(columns) for name, columns in nc.EXPERIMENTS.items()},
    'iv_lag1': list(nc.FEATURES) + ['iv_lag1'],
}


class MLP(nn.Module):
    """Two ReLU hidden layers and one linear normalized-price output."""

    def __init__(self, input_size, hidden_sizes=(64, 32)):
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = tuple(hidden_sizes)
        layers = []
        previous = input_size
        for width in hidden_sizes:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, X):
        return self.layers(X).squeeze(-1)


def choose_device(device='auto'):
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable in this Python environment')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('Apple MPS unavailable in this Python environment')
    return torch.device(device)


def prepare_data(df, experiment='no_lag'):
    """Keep aligned, finite rows; fit the shared scaler on training rows only."""
    columns = list(EXPERIMENTS[experiment])
    parts = {}
    for label, split in zip(nc.SPLITS, nc.split_data(df)):
        X, y = split[columns], split[nc.TARGET]
        valid = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
        valid &= np.isfinite(y.to_numpy(dtype=float))
        if 'iv_lag1' in columns:
            valid &= X['iv_lag1'].to_numpy() > 0
        rows = split.loc[X.index[valid]].copy()
        if rows.empty:
            raise ValueError(f'No usable {label} rows for {experiment}')
        parts[label] = {'rows': rows, 'X': X.loc[rows.index], 'y': y.loc[rows.index]}
        print(f'{label}: {len(rows):,} usable / {len(split):,} rows')
    scaler = nc.Scaler().fit(parts['train']['X'])
    for part in parts.values():
        part['X'] = scaler.transform(part['X']).astype('float32')
        part['y'] = part['y'].astype('float32')
        if not np.isfinite(part['X'].to_numpy()).all():
            raise ValueError('Non-finite scaled inputs')
    return parts, scaler, columns


@torch.inference_mode()
def predict(model, X, batch_size=4096):
    """Predict in input order, with no clipping or postprocessing."""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    device = next(model.parameters()).device
    values = np.asarray(X, dtype=np.float32)
    model.eval()
    output = []
    for start in range(0, len(values), batch_size):
        batch = torch.from_numpy(values[start:start + batch_size]).to(device)
        output.append(model(batch).cpu().numpy())
    return np.concatenate(output) if output else np.empty(0, dtype=np.float32)


def train_mlp(parts, epochs=200, batch_size=256, learning_rate=1e-3,
              patience=15, device='auto', seed=nc.SEED):
    """Train with MSE on mid_over_S; restore the lowest validation-loss weights."""
    if epochs < 1 or batch_size < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError('epochs, batch_size, patience and learning_rate must be positive')
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device)
    train, val = parts['train'], parts['val']
    model = MLP(train['X'].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    dataset = TensorDataset(torch.from_numpy(train['X'].to_numpy(copy=True)),
                            torch.from_numpy(train['y'].to_numpy(copy=True)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    best_loss, best_state, best_epoch, stale = float('inf'), None, 0, 0
    history = []
    print(f'Device: {device}; architecture: {model.input_size} -> 64 -> 32 -> 1')
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(X), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(X)
        val_pred = predict(model, val['X'])
        val_loss = float(np.mean((val_pred.astype(float) - val['y'].to_numpy()) ** 2))
        if not np.isfinite(val_loss):
            raise RuntimeError('Non-finite validation loss')
        history.append({'epoch': epoch, 'train_mse': total / len(dataset), 'val_mse': val_loss})
        print(f'Epoch {epoch:3d}: train MSE={total / len(dataset):.8f}, val MSE={val_loss:.8f}')
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f'Early stopping; best epoch: {best_epoch}')
                break
    model.load_state_dict(best_state)
    model.eval()
    history = pd.DataFrame(history)
    history.attrs['best_epoch'] = best_epoch
    return model, history


def save_model(model, scaler, columns, history, output_dir, experiment='no_lag',
               training_config=None):
    """Save weights, scaler, feature order, split dates and training history."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(weights, output_dir / 'weights.pt')
    scaler.save(output_dir / 'scaler.json')
    config = {
        'features': list(columns), 'target': nc.TARGET, 'experiment': experiment,
        'hidden_sizes': list(model.hidden_sizes), 'train_end': str(nc.TRAIN_END.date()),
        'val_end': str(nc.VAL_END.date()), 'best_epoch': history.attrs.get('best_epoch'),
        'training': training_config or {},
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    history.to_csv(output_dir / 'history.csv', index=False)
    print('Saved model to', output_dir)


def load_model(output_dir, device='auto'):
    """Reload the complete inference setup, including its original column order."""
    output_dir = Path(output_dir)
    config = json.loads((output_dir / 'config.json').read_text(encoding='utf-8'))
    model = MLP(len(config['features']), config['hidden_sizes']).to(choose_device(device))
    model.load_state_dict(torch.load(output_dir / 'weights.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, nc.Scaler.load(output_dir / 'scaler.json'), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--seed', type=int, default=nc.SEED)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--experiment', choices=list(EXPERIMENTS), default='no_lag')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--evaluate-test', action='store_true', help='Only after model choices are final')
    args = parser.parse_args()
    parts, scaler, columns = prepare_data(nc.load_data(), args.experiment)
    settings = dict(epochs=args.epochs, batch_size=args.batch_size,
                    learning_rate=args.learning_rate, patience=args.patience,
                    device=args.device, seed=args.seed)
    model, history = train_mlp(parts, **settings)
    output = args.output_dir or nc.ROOT / 'data/models' / f'winston_mlp_{args.experiment}'
    save_model(model, scaler, columns, history, output, args.experiment, settings)
    for label in (('val', 'test') if args.evaluate_test else ('val',)):
        part = parts[label]
        predictions = predict(model, part['X'])
        nc.score(part['rows'], predictions, name=f'Winston MLP ({label})')
        nc.save_predictions(part['rows'], predictions, f'winston_mlp_{args.experiment}', label)


if __name__ == '__main__':
    main()
