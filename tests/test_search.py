"""Run 13 harness checks: a planted 1-day lead-lag along a block graph is recovered by C3
(incremental beyond own returns) and vanishes on a rewired graph."""

import numpy as np
import pandas as pd

from marketgnn import graph as G
from marketgnn import search as S


def _planted(T=900, N=40, B=4, gamma=0.15, seed=0):
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(B), N // B)
    A = (blocks[:, None] == blocks[None, :]).astype(float)
    np.fill_diagonal(A, 0)
    An = A / A.sum(1, keepdims=True)
    m = rng.normal(3e-4, 0.008, T)
    eps = rng.normal(0, 0.012, (T, N))
    e = np.zeros((T, N))
    for t in range(T):
        e[t] = eps[t] + (gamma * An @ e[t - 1] if t else 0)
    dates = pd.bdate_range("2015-01-01", periods=T)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(m[:, None] + e, 0)), index=dates)
    src, dst = np.nonzero(A)
    g = G.Graph(np.vstack([src, dst]).astype(np.int64), np.ones(len(src), np.float32), np.arange(N))
    return prices, pd.Series(m, index=dates), g


class _Fixed:
    def __init__(self, g, n):
        self.g, self.n = g, n

    def dense_at(self, t, seed=None):
        g = self.g if seed is None else G.degree_preserving_rewire(self.g, seed=seed)
        return S._dense(g, self.n)


def test_c3_recovers_planted_daily_leadlag_and_rewire_kills_it():
    prices, market, g = _planted()
    panel = S.daily_panel(prices, market)
    dates = panel["r"].index[300:-1]
    sch = {"true": _Fixed(g, prices.shape[1])}
    real = S.zero_param_ics(panel, sch, dates)[("C3", "true")]
    rew = S.zero_param_ics(panel, sch, dates, seed=0)[("C3", "true")]
    assert real.mean() > 0.02 and S.hac_test(real.dropna().to_numpy())["p"] < 0.001
    assert abs(rew.mean()) < 0.01


def test_resid_on_own_removes_own_reversal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 2))
    y = -0.5 * x[:, 0] + rng.normal(size=200)
    res = S._resid_on_own(y, x)
    assert abs(np.corrcoef(res, x[:, 0])[0, 1]) < 1e-8
