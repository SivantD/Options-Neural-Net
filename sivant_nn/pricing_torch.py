"""
Option pricers written in PyTorch, for the vol-output head.

The vol head outputs a volatility sigma; these functions turn it into a price
using tensor operations only, so PyTorch can backpropagate from the pricing
error through the price into sigma and the network (a "differentiable pricer").

Prices are returned divided by S (the target mid_over_S), and are computed in
terms of moneyness K/S, so the 5-for-1 and 3-for-1 splits don't matter.

    black_scholes   European Black-Scholes. Exact for TSLA calls (no dividends,
                    so early exercise never pays); leaves out the small
                    early-exercise premium of puts. Fast.
    crr             Cox-Ross-Rubinstein binomial tree, American by default, the
                    same model as model/binomial_tree.py. Exact for puts too,
                    slower and uses more memory (gradients pass through every step).
    price_over_S    picks one of the two from a batch's `pricer` tensor.

author: Sivant
"""

import math

import torch

SIGMA_MIN = 0.01        # sigma floor: keeps d1/d2 finite and gradients usable
T_MIN = 1.0 / 365.0     # time floor (one day), same reason
PRICERS = ('bs', 'crr')


def norm_cdf(x):
    """Standard normal CDF, via erf (differentiable)."""
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def intrinsic_over_S(m, is_call):
    """Exercise value / S: max(1 - K/S, 0) for calls, max(K/S - 1, 0) for puts."""
    return torch.where(is_call, torch.clamp(1.0 - m, min=0.0), torch.clamp(m - 1.0, min=0.0))


def black_scholes(m, T, r, sigma, is_call, q=0.0):
    """
    European Black-Scholes price divided by S.

    m: moneyness K/S. T: years. r: continuously compounded rate. sigma: volatility.
    is_call: bool tensor. q: dividend yield (0 for TSLA). All tensors broadcast.
    sigma and T are floored at SIGMA_MIN and T_MIN.
    """
    sigma = torch.clamp(sigma, min=SIGMA_MIN)
    T = torch.clamp(T, min=T_MIN)
    vol_sqrt_t = sigma * torch.sqrt(T)
    d1 = (-torch.log(m) + (r - q + 0.5 * sigma ** 2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc_q, disc_r = torch.exp(-q * T), torch.exp(-r * T)
    call = disc_q * norm_cdf(d1) - m * disc_r * norm_cdf(d2)
    put = m * disc_r * norm_cdf(-d2) - disc_q * norm_cdf(-d1)
    return torch.where(is_call, call, put)


def crr(m, T, r, sigma, is_call, steps=100, american=True):
    """
    Cox-Ross-Rubinstein binomial tree price divided by S (stock starts at 1, strike m).

    Same model as model/binomial_tree.price_batch(), batched over options and
    differentiable. Memory grows with batch x steps^2 because autograd keeps every
    step, so keep steps modest (100-200) inside training.
    """
    sigma = torch.clamp(sigma, min=SIGMA_MIN)
    T = torch.clamp(T, min=T_MIN)
    dt = T / steps
    u = torch.exp(sigma * torch.sqrt(dt))
    d = 1.0 / u
    # Risk-neutral up probability; clamped so a tiny sigma can't push it outside [0, 1]
    p = torch.clamp((torch.exp(r * dt) - d) / (u - d), 0.0, 1.0)
    disc = torch.exp(-r * dt)
    sign = torch.where(is_call, 1.0, -1.0)

    # Column vectors: each option's parameters broadcast across its tree nodes
    u, p, disc, m_, sign = (x.unsqueeze(-1) for x in (u, p, disc, m, sign))
    j = torch.arange(steps + 1, device=m.device, dtype=m.dtype)
    St = u ** (2 * j - steps)                         # stock at expiry: u^j d^(N-j), S = 1
    V = torch.clamp(sign * (St - m_), min=0.0)
    for _ in range(steps):
        V = disc * (p * V[..., 1:] + (1.0 - p) * V[..., :-1])
        if american:
            St = St[..., :-1] * u                     # node prices one step earlier
            V = torch.maximum(V, sign * (St - m_))
    return V[..., 0]


def price_over_S(pricer, sigma, method='bs', steps=100, american=True):
    """
    Price / S for a batch, from its `pricer` tensor (S, K, T, r, is_call[, base vol];
    see seq_data) and a volatility per row. method: 'bs' (Black-Scholes) or 'crr' (binomial tree).
    """
    S, K, T, r, is_call = pricer[..., :5].unbind(dim=-1)
    m, is_call = K / S, is_call > 0.5
    if method == 'bs':
        return black_scholes(m, T, r, sigma, is_call)
    if method == 'crr':
        return crr(m, T, r, sigma, is_call, steps=steps, american=american)
    raise ValueError(f'method must be one of {PRICERS}, not {method!r}')
