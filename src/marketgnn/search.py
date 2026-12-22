"""Run 13: pre-registered daily graph-signal search with a true holdout.

Design, search space, statistic and selection rule are fixed in
docs/prereg-signal-search.md (committed before any number here was computed). In short:
11 candidates (3 zero-parameter graph signals x 3 graphs + GNN-vs-MLP on 2 graphs), each
scored on what it adds beyond the stock's own recent return, on 2014-2024; up to 3 finalists
go once to a 2025+ holdout fetched after they were frozen.

    python -m marketgnn.search --phase dev       # development table + finalists file
    python -m marketgnn.search --phase holdout   # needs configs/run13_finalists.json
    python -m marketgnn.search --phase audit     # post hoc check of the statistic, 2014-2024 only

The audit (December 2026) found that the pre-registered statistic does not remove a stock's own
reversal and that the rewired control has too many peers. The code behind the published runs is
kept as it ran; `run_audit` holds the corrected versions. See RESULTS.md, "Correction".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import graph as G
from .evaluate import benjamini_hochberg, hac_test
from .power import min_detectable_effect

ROOT = Path(__file__).resolve().parents[2]
FINALISTS = ROOT / "configs" / "run13_finalists.json"
DEV_START, DEV_END = "2014-01-01", "2024-12-31"
HOLDOUT_START = pd.Timestamp("2025-01-01")
GRAPHS = ("sector", "correlation", "coholding")
REWIRE_SEEDS = (0, 1, 2)


# --------------------------------------------------------------------------- panel
def daily_panel(prices: pd.DataFrame, market: pd.Series) -> dict[str, pd.DataFrame]:
    """Daily returns, horizons, trailing beta, idiosyncratic return today (e) and the
    target e_next[t] = r[t+1] - beta[t] * m[t+1] (beta known at t)."""
    r = prices.pct_change(fill_method=None)
    m = market.reindex(r.index)
    cov = r.rolling(252, min_periods=126).cov(m)
    var = m.rolling(252, min_periods=126).var()
    beta = cov.div(var, axis=0)
    e = r - beta.mul(m, axis=0)
    e_next = r.shift(-1) - beta.mul(m.shift(-1), axis=0)
    return {
        "r": r, "r5": prices.pct_change(5, fill_method=None), "r20": prices.pct_change(20, fill_method=None),
        "vol20": r.rolling(20, min_periods=15).std(), "e": e, "e_next": e_next,
    }


# --------------------------------------------------------------------------- graphs
def _dense(g: G.Graph, n: int) -> np.ndarray:
    """Binary symmetrized adjacency, row-normalized (neighbour mean operator)."""
    A = np.zeros((n, n))
    if g.num_edges:
        s, d = g.edge_index
        A[s, d] = 1.0
        A[d, s] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


class GraphSchedule:
    """PIT graph per date for one kind. correlation: rebuilt at each month end from data
    through that day; sector: static; coholding: latest public 13F snapshot."""

    def __init__(self, kind: str, nodes, r: pd.DataFrame, sectors: pd.Series):
        self.kind, self.nodes, self.n = kind, list(nodes), len(nodes)
        idx = r.index
        if kind == "sector":
            g = G.sector_graph(sectors, self.nodes)
            self._dates, self._graphs = [idx[0]], [g]
        elif kind == "correlation":
            month_ends = idx.to_series().groupby(idx.to_period("M")).max().tolist()
            self._dates = month_ends
            self._graphs = [G.correlation_knn(r, d, self.nodes, window=60, k=10) for d in month_ends]
        elif kind == "coholding":
            from .coholding import build_snapshot_graphs, cusip_map

            assert list(cusip_map()) == self.nodes or set(cusip_map()) == set(self.nodes)
            snaps = build_snapshot_graphs(self.nodes, k=10)
            self._dates = [p for p, _ in snaps]
            self._graphs = [g for _, g in snaps]
        else:
            raise ValueError(kind)
        self._cache: dict = {}

    def _idx(self, t) -> int:
        return int(np.searchsorted(np.asarray(self._dates, dtype="datetime64[ns]"),
                                   np.datetime64(pd.Timestamp(t)), side="right") - 1)

    def graph_at(self, t, seed: int | None = None) -> G.Graph | None:
        i = self._idx(t)
        if i < 0:
            return None
        if seed is None:
            return self._graphs[i]
        key = ("g", i, seed)
        if key not in self._cache:
            self._cache[key] = G.degree_preserving_rewire(G.symmetrize(self._graphs[i]), seed=seed)
        return self._cache[key]

    def dense_at(self, t, seed: int | None = None) -> np.ndarray | None:
        i = self._idx(t)
        if i < 0:
            return None
        key = ("d", i, seed)
        if key not in self._cache:
            self._cache[key] = _dense(self.graph_at(t, seed), self.n)
        return self._cache[key]


def _nbr_mean(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    num = A @ np.where(ok, x, 0.0)
    den = A @ ok.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


# --------------------------------------------------------------------------- statistic
def _resid_on_own(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Cross-sectional OLS residual of y on [1, X] over finite rows (NaN elsewhere)."""
    out = np.full_like(y, np.nan)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < X.shape[1] + 5:
        return out
    Z = np.column_stack([np.ones(ok.sum()), X[ok]])
    b, *_ = np.linalg.lstsq(Z, y[ok], rcond=None)
    out[ok] = y[ok] - Z @ b
    return out


def _ic(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(a[ok], b[ok])[0])


def _partial_rank_ic(s: np.ndarray, y: np.ndarray, X: np.ndarray) -> float:
    """Rank correlation of s and y with the ranks of X's columns partialled out of BOTH."""
    ok = np.isfinite(s) & np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < X.shape[1] + 10:
        return np.nan
    Z = np.column_stack([np.ones(ok.sum()), stats.rankdata(X[ok], axis=0)])
    V = np.column_stack([stats.rankdata(s[ok]), stats.rankdata(y[ok])])
    V = V - Z @ np.linalg.lstsq(Z, V, rcond=None)[0]
    sd = V.std(0)
    return float((V[:, 0] * V[:, 1]).mean() / (sd[0] * sd[1])) if (sd > 1e-9).all() else np.nan


def _row(cid: str, kind: str, ic: pd.Series, *, mde: bool = True) -> dict:
    ic = ic.dropna()
    h = hac_test(ic.to_numpy())
    from .leadlag import _estimate_phi

    return {
        "id": cid, "graph": kind, "mean_ic": float(ic.mean()) if len(ic) else np.nan,
        "hac_t": h["t"], "p": h["p"], "n_dates": len(ic),
        "mde_80": (min_detectable_effect(n_dates=len(ic), ic_sd=max(float(ic.std(ddof=1)), 1e-6),
                                         phi=_estimate_phi(ic), n_sims=300) if mde and len(ic) > 20 else np.nan),
    }


# --------------------------------------------------------------------------- zero-parameter
def zero_param_ics(panel, schedules: dict, dates, *, seed: int | None = None) -> dict[tuple, pd.Series]:
    """Per-date incremental IC for C1/C2/C3 on each graph (seed -> rewired graph)."""
    r, r5, e, y = (panel[k] for k in ("r", "r5", "e", "e_next"))
    out = {(c, k): {} for c in ("C1", "C2", "C3") for k in schedules}
    for t in dates:
        rt, r5t, et, yt = r.loc[t].to_numpy(), r5.loc[t].to_numpy(), e.loc[t].to_numpy(), y.loc[t].to_numpy()
        y_res = _resid_on_own(yt, np.column_stack([rt, r5t]))
        if not np.isfinite(y_res).any():
            continue
        for k, sch in schedules.items():
            A = sch.dense_at(t, seed)
            if A is None:
                continue
            sig = {"C1": -(rt - _nbr_mean(A, rt)), "C2": -(r5t - _nbr_mean(A, r5t)), "C3": _nbr_mean(A, et)}
            for c, s in sig.items():
                out[(c, k)][t] = _ic(s, y_res)
    return {key: pd.Series(v, dtype=float).sort_index() for key, v in out.items()}


def own_reversal_ic(panel, dates) -> pd.Series:
    r, y = panel["r"], panel["e_next"]
    return pd.Series({t: _ic(-r.loc[t].to_numpy(), y.loc[t].to_numpy()) for t in dates}).sort_index()


# --------------------------------------------------------------------------- learned
class _DS:
    """Minimal dataset adapter for models.gnn.NeuralModel."""

    def __init__(self, X: pd.DataFrame, y: pd.Series, graphs: dict):
        self.X, self.y_ret, self.y_vol, self.graphs = X, y, y, graphs


def _features(panel, dates, nodes) -> pd.DataFrame:
    parts = []
    for t in dates:
        F = pd.DataFrame({k: panel[k].loc[t].reindex(nodes) for k in ("r", "r5", "r20", "vol20", "e")})
        F = ((F - F.mean()) / (F.std(ddof=0) + 1e-9)).fillna(0.0)
        F.index = pd.MultiIndex.from_product([[t], nodes], names=["date", "asset"])
        parts.append(F)
    return pd.concat(parts)


def learned_paired_ic(panel, schedule: GraphSchedule, train_dates, test_dates, nodes, *,
                      seed: int = 0, epochs: int = 60, mlp_cache: dict | None = None) -> pd.Series:
    """Per-date IC(GNN) - IC(MLP) on test_dates, both trained on train_dates."""
    from .models.gnn import NeuralModel

    all_dates = list(train_dates) + list(test_dates)
    X = _features(panel, all_dates, nodes)
    y = panel["e_next"].loc[all_dates, nodes].stack(future_stack=True)
    y.index.names = ["date", "asset"]
    y = y.reindex(X.index)
    ds = _DS(X, y, {t: schedule.graph_at(t) for t in all_dates})
    fit_dates = list(train_dates)[::2]  # every 2nd day: tractable full-batch epochs

    def ic_series(model):
        pred = model.predict(ds, test_dates)
        return pd.Series({t: _ic(pred.loc[t].to_numpy(), y.loc[t].to_numpy()) for t in test_dates})

    gnn = NeuralModel(use_graph=True, epochs=epochs, patience=8, val_gap=6, seed=seed).fit(ds, fit_dates)
    key = (tuple(test_dates[:1]), len(test_dates))
    if mlp_cache is not None and key in mlp_cache:
        ic_mlp = mlp_cache[key]
    else:
        mlp = NeuralModel(use_graph=False, epochs=epochs, patience=8, val_gap=6, seed=seed).fit(ds, fit_dates)
        ic_mlp = ic_series(mlp)
        if mlp_cache is not None:
            mlp_cache[key] = ic_mlp
    return (ic_series(gnn) - ic_mlp).dropna()


def _walk_forward_years(dates: pd.DatetimeIndex, first_test_year: int, last_year: int, embargo: int = 6):
    for yr in range(first_test_year, last_year + 1):
        test = dates[(dates.year == yr)]
        if len(test) == 0:
            continue
        start = dates.get_loc(test[0])
        train = dates[:max(0, start - embargo)]
        yield train, test


# --------------------------------------------------------------------------- phases
def _load(end: str):
    from .data.download import load_market
    from .data.universe import default_universe

    prices, _vol, sectors, market = load_market(synthetic=False, tickers=default_universe(),
                                                start=DEV_START, end=end)
    return prices, sectors, market


def _eval_dates(panel, lo, hi) -> pd.DatetimeIndex:
    idx = panel["r"].index
    d = idx[(idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))]
    return d[260:] if pd.Timestamp(lo) <= idx[0] else d  # warmup only at the very start


def run_dev() -> pd.DataFrame:
    prices, sectors, market = _load(DEV_END)
    nodes = list(prices.columns)
    panel = daily_panel(prices, market)
    dates = _eval_dates(panel, DEV_START, DEV_END)[:-1]  # last date has no t+1
    schedules = {k: GraphSchedule(k, nodes, panel["r"], sectors) for k in GRAPHS}

    rows = []
    real = zero_param_ics(panel, schedules, dates)
    rew = [zero_param_ics(panel, schedules, dates, seed=s) for s in REWIRE_SEEDS]
    for (c, k), ic in real.items():
        row = _row(c, k, ic)
        rw = pd.concat([d[(c, k)] for d in rew], axis=1).mean(axis=1)
        row["rewire_mean_ic"] = float(rw.mean())
        row["rewire_p"] = hac_test(rw.dropna().to_numpy())["p"]
        rows.append(row)

    mlp_cache: dict = {}
    for k in ("correlation", "coholding"):
        parts = []
        for train, test in _walk_forward_years(panel["r"].index[260:-1], 2017, 2024):
            print(f"[learned] {k} test {test[0].year}: train {len(train)} days", flush=True)
            parts.append(learned_paired_ic(panel, schedules[k], train, test, nodes, mlp_cache=mlp_cache))
        rows.append({**_row("GNN-MLP", k, pd.concat(parts)), "rewire_mean_ic": np.nan, "rewire_p": np.nan})

    table = pd.DataFrame(rows)
    _, q = benjamini_hochberg(table["p"].fillna(1.0).to_numpy(), alpha=0.10)
    table["q"] = q
    rev = own_reversal_ic(panel, dates)
    print(f"own 1-day reversal IC (context, not in family): {rev.mean():+.4f}  "
          f"HAC t {hac_test(rev.dropna().to_numpy())['t']:+.2f}  n={rev.notna().sum()}")
    return table


def audit_ics(r, r5, y, real, control, dates, *, skip: int = 0) -> pd.DataFrame:
    """Per-date peer-relative 1-day reversal scored two ways, against own reversal and a control.

    ``real(t)`` is the peer matrix at t; ``control(t)`` a list of rewired ones. ``skip`` leaves
    that many days between the close the signal uses and the start of the target return.
    """
    idx = r.index
    rows = {}
    for t in dates:
        i = idx.get_loc(t)
        if i < skip:
            continue
        s = idx[i - skip]
        rt, X = r.loc[s].to_numpy(), np.column_stack([r.loc[s], r5.loc[s]])
        yt = y.loc[t].to_numpy()
        y_res = _resid_on_own(yt, X)
        sig = -(rt - _nbr_mean(real(s), rt))
        nulls = [-(rt - _nbr_mean(A, rt)) for A in control(s)]
        rows[t] = {
            "own": _ic(-rt, y_res), "real": _ic(sig, y_res),
            "random": np.mean([_ic(n, y_res) for n in nulls]),
            "real_partial": _partial_rank_ic(sig, yt, X),
            "random_partial": np.mean([_partial_rank_ic(n, yt, X) for n in nulls]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def run_audit() -> pd.DataFrame:
    """Post hoc, development window only: the holdout and the Run 14-15 samples stay untouched."""
    prices, sectors, market = _load(DEV_END)
    nodes = list(prices.columns)
    panel = daily_panel(prices, market)
    dates = _eval_dates(panel, DEV_START, DEV_END)[:-1]
    sch = GraphSchedule("correlation", nodes, panel["r"], sectors)
    cache: dict = {}

    def control(t):
        i = sch._idx(t)
        if i not in cache:
            cache[i] = [_dense(G.undirected_rewire(sch._graphs[i], seed=s), sch.n) for s in REWIRE_SEEDS]
        return cache[i]

    months = dates[::21]
    peers = {"real": np.mean([sch.dense_at(t).sum(1).mean() for t in months]),
             "control as run": np.mean([sch.dense_at(t, 0).sum(1).mean() for t in months]),
             "control corrected": np.mean([control(t)[0].sum(1).mean() for t in months])}
    print("mean peers per stock: " + ", ".join(f"{k} {v:.1f}" for k, v in peers.items()))
    rows = []
    for skip in (0, 1):
        d = audit_ics(panel["r"], panel["r5"], panel["e_next"], sch.dense_at, control, dates, skip=skip)
        series = {
            "published statistic: own reversal, no peers": d["own"],
            "published statistic: real peers": d["real"],
            "published statistic: random peers": d["random"],
            "published statistic: real - own": d["real"] - d["own"],
            "partial rank IC: real peers": d["real_partial"],
            "partial rank IC: random peers": d["random_partial"],
            "partial rank IC: real - random": d["real_partial"] - d["random_partial"],
        }
        for name, x in series.items():
            h = hac_test(x.dropna().to_numpy())
            rows.append({"skip_days": skip, "score": name, "mean": float(x.mean()), "hac_t": h["t"], "p": h["p"],
                         "n": int(x.notna().sum())})
    return pd.DataFrame(rows)


def select_finalists(table: pd.DataFrame) -> tuple[list[dict], bool]:
    """Pre-registered rule: q <= 0.10 and beats its rewire control; top 3 by t. Else the
    single top-t candidate as exploratory."""
    t = table.copy()
    beats = t["rewire_mean_ic"].isna() | (t["mean_ic"] > t["rewire_mean_ic"])
    ok = t[(t["q"] <= 0.10) & beats].sort_values("hac_t", key=np.abs, ascending=False).head(3)
    if len(ok):
        return ok[["id", "graph", "mean_ic", "hac_t", "q"]].to_dict("records"), True
    top = t.sort_values("hac_t", key=np.abs, ascending=False).head(1)
    return top[["id", "graph", "mean_ic", "hac_t", "q"]].to_dict("records"), False


def run_holdout() -> pd.DataFrame:
    spec = json.loads(FINALISTS.read_text())
    prices, sectors, market = _load(spec["holdout_end"])
    nodes = list(prices.columns)
    panel = daily_panel(prices, market)
    idx = panel["r"].index
    hold = idx[idx >= HOLDOUT_START][:-1]
    assert hold[0] > pd.Timestamp(DEV_END), "holdout must not overlap development"
    schedules = {k: GraphSchedule(k, nodes, panel["r"], sectors) for k in GRAPHS}
    rows = []
    for f in spec["finalists"]:
        c, k = f["id"], f["graph"]
        if c == "GNN-MLP":
            train = idx[260: idx.get_loc(hold[0]) - 6]
            ic = learned_paired_ic(panel, schedules[k], train, hold, nodes)
            rows.append({**_row(c, k, ic), "dev_mean_ic": f["mean_ic"]})
        else:
            sub = {k: schedules[k]}
            ic = zero_param_ics(panel, sub, hold)[(c, k)]
            rw = pd.concat([zero_param_ics(panel, sub, hold, seed=s)[(c, k)] for s in REWIRE_SEEDS], axis=1).mean(axis=1)
            diff = (ic - rw).dropna()
            hd = hac_test(diff.to_numpy())
            rows.append({**_row(c, k, ic), "dev_mean_ic": f["mean_ic"], "rewire_mean_ic": float(rw.mean()),
                         "graph_minus_rewire": float(diff.mean()), "gmr_t": hd["t"], "gmr_p": hd["p"]})
    table = pd.DataFrame(rows)
    rej, q = benjamini_hochberg(table["p"].fillna(1.0).to_numpy(), alpha=0.05)
    table["q"] = q
    table["found"] = rej & (np.sign(table["mean_ic"]) == np.sign(table["dev_mean_ic"]))
    # D1 (prereg deviation, declared before the holdout): graph-specific paired test
    if "gmr_p" in table:
        rej2, q2 = benjamini_hochberg(table["gmr_p"].fillna(1.0).to_numpy(), alpha=0.05)
        table["gmr_q"] = q2
        table["graph_found"] = table["found"] & rej2 & (table["graph_minus_rewire"] > 0)
    rev = own_reversal_ic(panel, hold)
    print(f"holdout {hold[0].date()}..{hold[-1].date()} ({len(hold)} dates); own 1-day reversal IC "
          f"{rev.mean():+.4f} (HAC t {hac_test(rev.dropna().to_numpy())['t']:+.2f})")
    return table


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Run 13: pre-registered daily graph-signal search")
    ap.add_argument("--phase", choices=["dev", "holdout", "audit"], required=True)
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    fmt = {"float_format": lambda v: f"{v:+.4f}"}
    if args.phase == "audit":
        table = run_audit()
        print("\n=== Audit of the Run 13 statistic, 2014-2024 (post hoc), peer-relative 1-day reversal ===")
        print(table.to_string(index=False, **fmt))
    elif args.phase == "dev":
        table = run_dev()
        print("\n=== Run 13 development (2014-2024), incremental IC beyond own [r1, r5] ===")
        print(table.to_string(index=False, **fmt))
        fin, confirmatory = select_finalists(table)
        print(f"\nfinalists ({'confirmatory' if confirmatory else 'EXPLORATORY: none met the rule'}):")
        for f in fin:
            print(f"  {f['id']} on {f['graph']}: dev IC {f['mean_ic']:+.4f}, t {f['hac_t']:+.2f}, q {f['q']:.3f}")
        FINALISTS.write_text(json.dumps({"confirmatory": confirmatory, "finalists": fin,
                                         "n_candidates": int(len(table)), "holdout_end": None}, indent=1) + "\n")
        print(f"wrote {FINALISTS.relative_to(ROOT)} — commit it BEFORE fetching holdout data")
    else:
        table = run_holdout()
        print("\n=== Run 13 HOLDOUT (evaluated once) ===")
        print(table.to_string(index=False, **fmt))


if __name__ == "__main__":
    from .runlog import run_logged

    run_logged("search", main)
