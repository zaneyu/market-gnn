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


def test_published_statistic_scores_own_reversal_and_partial_rank_ic_does_not():
    """The flaw found in the December 2026 audit. Stocks here have unequal volatilities and an
    own reversal that saturates for large moves, and no peer effect at all, so a statistic for
    "beyond own reversal" must be 0."""
    rng = np.random.default_rng(0)
    T, N = 600, 60
    vol = np.exp(rng.normal(-4, 0.5, N))
    z = rng.normal(size=(T, N))
    r = pd.DataFrame(z * vol)
    y = pd.DataFrame((-0.15 * np.tanh(2 * z) + rng.normal(size=(T, N))) * vol)
    r5 = r.rolling(5, min_periods=1).sum()
    A = S._dense(G.undirected_rewire(_ring(N, 5), seed=0), N)
    d = S.audit_ics(r, r5, y, lambda t: A, lambda t: [A], r.index)
    assert abs(S.hac_test(d["own"].to_numpy())["t"]) > 2.5
    assert abs(S.hac_test(d["real_partial"].to_numpy())["t"]) < 1.5


def _ring(n, k):
    src = np.repeat(np.arange(n), k)
    dst = (src + np.tile(np.arange(1, k + 1), n)) % n
    return G.symmetrize(G.Graph(np.vstack([src, dst]).astype(np.int64), np.ones(n * k, np.float32), np.arange(n)))


def test_undirected_rewire_keeps_every_peer_count():
    g = _ring(50, 4)
    A, B = S._dense(g, 50), S._dense(G.undirected_rewire(g, seed=1), 50)
    assert (A.sum(1) == B.sum(1)).all() and (B == B.T).all()
    assert (A != B).mean() > 0.1
    # What the published control did: directed swaps, then symmetrized again.
    C = S._dense(G.degree_preserving_rewire(g, seed=1), 50)
    assert C.sum() > 1.3 * A.sum()
