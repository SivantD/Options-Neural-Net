"""
Network architectures for Sivant's sequence models.

A model is an encoder (reads the stock-history sequence) plus a head (combines
the encoder's summary with the static contract features):

    OptionNet(encoder, head).forward(seq, static, pricer) -> (batch,) mid_over_S

Encoders: 'cnn' (CNNEncoder). Planned: 'lstm'.
Heads:    'direct' (DirectHead): predicts mid_over_S itself.
          'vol' (VolHead): predicts a volatility sigma, which pricing_torch turns
          into mid_over_S. With a base volatility (vol_base='iv_lag1'),
          sigma = base x exp(correction) and the untrained model equals the
          Black-Scholes price at the base volatility.

build(config) turns a config dict into a fresh, untrained model; train_utils,
tuning and load_run all use it as their build_fn. Only architecture lives here:
data is in seq_data.py, training in train_utils.py.

Usage:
    import models
    config = {**models.data_dims(data), 'filters': 16, 'conv_layers': 3}
    model = models.build(config)

author: Sivant
"""

import math

import torch
from torch import nn

import pricing_torch as pt

# Defaults for every architecture setting; a config only needs what it changes.
MODEL_DEFAULTS = {
    'encoder': 'cnn',
    'head': 'direct',
    'activation': 'gelu',    # 'gelu' or 'relu'
    'dropout': 0.1,
    # CNN encoder
    'filters': 16,           # channels per conv layer
    'conv_layers': 3,        # layer i has dilation 2**i: 1, 2, 4, 8, ...
    'kernel_size': 3,
    'pool': 'avg',           # 'avg' (mean over time), 'last' (last time step) or 'both'
    # Head
    'head_size': 32,         # units per hidden layer
    'head_layers': 1,        # hidden layers before the output
    # Vol head
    'vol_base': None,        # raw base vol in pricer column 6 (e.g. 'iv_lag1'); needs
                             # sd.build_datasets(..., base_vol=...) with the same name
    'vol_adj_max': 1.0,      # with a base: |log(sigma / base)| <= this (e^1: x0.37 to x2.7)
    'sigma_init': 0.55,      # without a base: starting sigma (about TSLA's average)
    'pricer': 'bs',          # 'bs' (Black-Scholes) or 'crr' (binomial tree), see pricing_torch
    'crr_steps': 100,
}

ACTIVATIONS = {'gelu': nn.GELU, 'relu': nn.ReLU}


def data_dims(data):
    """The input sizes build() needs, from a SeqData (seq_data.build_datasets())."""
    return {'n_static': data.train.n_static, 'n_channels': data.train.n_channels}


def full_model_config(config):
    return {**MODEL_DEFAULTS, **config}


## -- CNN encoder -----------------------------------------------------------------
class CausalConvBlock(nn.Module):
    """
    One dilated causal conv layer with a residual connection:
        out = x + dropout(act(conv(left-padded x)))
    Left padding only, so the output at day t uses days <= t (never later days).
    """

    def __init__(self, in_ch, out_ch, kernel_size, dilation, activation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout)
        # 1x1 conv to match channel counts for the residual when they differ
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):                      # x: (batch, channels, time)
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return self.skip(x) + self.drop(self.act(y))


class CNNEncoder(nn.Module):
    """
    Stack of dilated causal conv blocks (dilation 1, 2, 4, ...), then pooling over time.

    Input (batch, window, channels) -> output (batch, out_dim). Each output day
    sees `receptive_field` days of history.
    """

    def __init__(self, n_channels, filters=16, conv_layers=3, kernel_size=3, pool='avg',
                 activation='gelu', dropout=0.1):
        super().__init__()
        if pool not in ('avg', 'last', 'both'):
            raise ValueError(f"pool must be 'avg', 'last' or 'both', not {pool!r}")
        self.pool = pool
        self.blocks = nn.Sequential(*[
            CausalConvBlock(n_channels if i == 0 else filters, filters, kernel_size,
                            dilation=2 ** i, activation=activation, dropout=dropout)
            for i in range(conv_layers)
        ])
        self.receptive_field = 1 + sum((kernel_size - 1) * 2 ** i for i in range(conv_layers))
        self.out_dim = filters * (2 if pool == 'both' else 1)

    def features(self, seq):
        """Per-day conv features before pooling: (batch, filters, window)."""
        return self.blocks(seq.transpose(1, 2))

    def forward(self, seq):
        h = self.features(seq)
        if self.pool == 'avg':
            return h.mean(dim=2)
        if self.pool == 'last':
            return h[:, :, -1]
        return torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1)


## -- Heads -----------------------------------------------------------------------
class DirectHead(nn.Module):
    """MLP on [encoder summary, static features] -> mid_over_S."""

    def __init__(self, in_dim, head_size=32, head_layers=1, activation='gelu', dropout=0.1):
        super().__init__()
        layers, width = [], in_dim
        for _ in range(head_layers):
            layers += [nn.Linear(width, head_size), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            width = head_size
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z, pricer):              # pricer unused: the direct head predicts the price itself
        return self.net(z).squeeze(1)


class VolHead(nn.Module):
    """
    MLP on [encoder summary, static features] -> volatility sigma -> pricer -> mid_over_S.

    With a base volatility (pricer column 6, e.g. iv_lag1):
        sigma = base * exp(vol_adj_max * tanh(output))
    The network learns a bounded correction to the base. Without a base:
        sigma = softplus(output), starting at sigma_init.
    The output layer starts at zero, so the untrained model prices every option at
    the base volatility (or sigma_init): it starts from the baseline, not from noise.
    """

    def __init__(self, in_dim, head_size=32, head_layers=1, activation='gelu', dropout=0.1,
                 use_base=True, vol_adj_max=1.0, sigma_init=0.55, pricer='bs', crr_steps=100):
        super().__init__()
        if pricer not in pt.PRICERS:
            raise ValueError(f'pricer must be one of {pt.PRICERS}, not {pricer!r}')
        layers, width = [], in_dim
        for _ in range(head_layers):
            layers += [nn.Linear(width, head_size), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            width = head_size
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        # softplus(b) = sigma_init  <=>  b = log(exp(sigma_init) - 1)
        nn.init.constant_(self.out.bias, 0.0 if use_base else math.log(math.expm1(sigma_init)))
        self.net = nn.Sequential(*layers, self.out)
        self.use_base, self.vol_adj_max = use_base, vol_adj_max
        self.pricer, self.crr_steps = pricer, crr_steps

    def sigma(self, z, pricer):
        a = self.net(z).squeeze(1)
        if self.use_base:
            if pricer.shape[-1] < 6:
                raise ValueError('vol_base is set but the batch has no base-vol column; build the '
                                 'datasets with sd.build_datasets(..., base_vol=...)')
            return pricer[:, 5] * torch.exp(self.vol_adj_max * torch.tanh(a))
        return nn.functional.softplus(a)

    def forward(self, z, pricer):
        return pt.price_over_S(pricer, self.sigma(z, pricer), method=self.pricer, steps=self.crr_steps)


## -- Full model ------------------------------------------------------------------
class OptionNet(nn.Module):
    """Encoder + head, with the forward(seq, static, pricer) interface train_utils expects."""

    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def _summary(self, seq, static):
        return torch.cat([self.encoder(seq), static], dim=1)

    def forward(self, seq, static, pricer):
        return self.head(self._summary(seq, static), pricer)

    @property
    def has_vol_head(self):
        return isinstance(self.head, VolHead)

    def sigma(self, seq, static, pricer):
        """Volatility the vol head uses for each row (vol head only)."""
        if not self.has_vol_head:
            raise TypeError('sigma() needs a vol head (head="vol")')
        return self.head.sigma(self._summary(seq, static), pricer)


def build(config):
    """
    New, untrained OptionNet from a config dict (MODEL_DEFAULTS fill in the rest).
    The config must include n_static and n_channels (see data_dims()). Unknown keys,
    such as training settings, are ignored.
    """
    cfg = full_model_config(config)
    for key in ('n_static', 'n_channels'):
        if key not in cfg:
            raise KeyError(f'config needs {key!r}; add models.data_dims(data) to it')

    if cfg['encoder'] == 'cnn':
        encoder = CNNEncoder(cfg['n_channels'], filters=cfg['filters'], conv_layers=cfg['conv_layers'],
                             kernel_size=cfg['kernel_size'], pool=cfg['pool'],
                             activation=cfg['activation'], dropout=cfg['dropout'])
    else:
        raise ValueError(f"unknown encoder {cfg['encoder']!r} (available: 'cnn')")

    in_dim = encoder.out_dim + cfg['n_static']
    if cfg['head'] == 'direct':
        head = DirectHead(in_dim, head_size=cfg['head_size'], head_layers=cfg['head_layers'],
                          activation=cfg['activation'], dropout=cfg['dropout'])
    elif cfg['head'] == 'vol':
        head = VolHead(in_dim, head_size=cfg['head_size'], head_layers=cfg['head_layers'],
                       activation=cfg['activation'], dropout=cfg['dropout'],
                       use_base=cfg['vol_base'] is not None, vol_adj_max=cfg['vol_adj_max'],
                       sigma_init=cfg['sigma_init'], pricer=cfg['pricer'], crr_steps=cfg['crr_steps'])
    else:
        raise ValueError(f"unknown head {cfg['head']!r} (available: 'direct', 'vol')")

    return OptionNet(encoder, head)


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
