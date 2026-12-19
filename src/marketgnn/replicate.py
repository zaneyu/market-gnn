"""Run 14: cross-sectional replication of Run 13's graph-specific margin on unseen stocks.

Pre-registered in docs/prereg-replication.md. Run once:

    python -m marketgnn.replicate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import benjamini_hochberg, hac_test
from .search import GraphSchedule, REWIRE_SEEDS, _eval_dates, _row, daily_panel, zero_param_ics

START, END = "2014-01-01", "2026-12-18"
HOLDOUT_SPLIT = pd.Timestamp("2025-01-01")


def eligible(prices: pd.DataFrame) -> list[str]:
    keep = []
    for c in prices.columns:
        s = prices[c]
        fv, lv = s.first_valid_index(), s.last_valid_index()
        if fv is None or fv > pd.Timestamp("2014-01-10") or lv < pd.Timestamp("2026-12-10"):
            continue
        if s.loc[fv:lv].isna().mean() > 0.01:
            continue
        keep.append(c)
    return keep


def _margin(real: pd.Series, rews: list[pd.Series]) -> pd.Series:
    return (real - pd.concat(rews, axis=1).mean(axis=1)).dropna()


def fetch_batched(tickers, start, end, key, batch=100, retries=3):
    """yfinance in batches with retries of failed names; cached to parquet under `key`."""
    from .data.download import _paths

    px_p, _vol_p, mkt_p = _paths(key)
    if px_p.exists() and mkt_p.exists():
        return pd.read_parquet(px_p), pd.read_parquet(mkt_p)["market"]
    import yfinance as yf

    def pull(syms):
        raw = yf.download(syms, start=start, end=end, auto_adjust=True, progress=False, threads=True)
        return raw["Close"].reindex(columns=syms)

    frames, todo = [], list(tickers)
    for attempt in range(retries + 1):
        got = []
        for i in range(0, len(todo), batch):
            px = pull(todo[i:i + batch])
            px = px.loc[:, px.notna().any()]
            frames.append(px)
            got += list(px.columns)
        todo = [t for t in todo if t not in set(got)]
        print(f"[fetch] pass {attempt}: {len(got)} ok, {len(todo)} missing")
        if not todo:
            break
    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.loc[:, ~prices.columns.duplicated()].reindex(columns=[t for t in tickers if t in prices.columns])
    market = pull(["SPY"])["SPY"].pct_change().rename("market")
    prices.to_parquet(px_p)
    market.to_frame("market").to_parquet(mkt_p)
    return prices, market


def main():
    import sys

    from .data.download import download_prices
    from .data.universe import default_sectors, replication_universe

    run15 = "--run15" in sys.argv
    if run15:
        from pathlib import Path
        uni = pd.read_csv(Path(__file__).parent / "data" / "run15_universe.csv")
        tickers = list(uni["ticker"])
        prices, market = fetch_batched(tickers, START, END, key="run15")
    else:
        tickers = replication_universe()
        prices, _vol, market = download_prices(tickers, START, END)
    nodes = eligible(prices)
    dropped = sorted(set(tickers) - set(nodes))
    print(f"universe: {len(tickers)} listed, {len(nodes)} eligible; dropped {len(dropped)}"
          + ("" if run15 else f": {' '.join(dropped)}"))
    prices = prices[nodes]
    panel = daily_panel(prices, market)
    dates = _eval_dates(panel, START, END)[:-1]
    print(f"dates {dates[0].date()} .. {dates[-1].date()} ({len(dates)})")
    sch = {"correlation": GraphSchedule("correlation", nodes, panel["r"], default_sectors(nodes))}
    real = zero_param_ics(panel, sch, dates)
    rew = [zero_param_ics(panel, sch, dates, seed=s) for s in REWIRE_SEEDS]

    rows = []
    for c in ("C1", "C3", "C2"):
        key = (c, "correlation")
        m = _margin(real[key], [d[key] for d in rew])
        h = hac_test(m.to_numpy())
        inc = _row(c, "correlation", real[key], mde=False)
        pre, post = m[m.index < HOLDOUT_SPLIT], m[m.index >= HOLDOUT_SPLIT]
        rows.append({"id": c, "family": c in ("C1", "C3"), "margin": float(m.mean()), "t": h["t"], "p": h["p"],
                     "lag": h["lag"], "n": h["n"], "incr_ic": inc["mean_ic"], "incr_t": inc["hac_t"],
                     "margin_14_24": float(pre.mean()), "t_14_24": hac_test(pre.to_numpy())["t"],
                     "margin_25_26": float(post.mean()), "t_25_26": hac_test(post.to_numpy())["t"]})
    table = pd.DataFrame(rows)
    if run15:
        return _report15(table, real, rew, nodes, uni)
    fam = table["family"]
    _, q = benjamini_hochberg(table.loc[fam, "p"].to_numpy(), alpha=0.05)
    table["q"] = np.nan
    table.loc[fam, "q"] = q
    table["found"] = fam & (table["q"] < 0.05) & (table["margin"] > 0)
    with pd.option_context("display.width", 220, "display.float_format", "{:+.4f}".format):
        print("\n=== Run 14: graph-specific margin (real minus rewired correlation graph), unseen stocks ===")
        print(table.to_string(index=False))
    for _, r in table[fam].iterrows():
        print(f"{r['id']}: {'FOUND' if r['found'] else 'not found'} (margin {r['margin']:+.4f}, t {r['t']:+.2f}, q {r['q']:.4f})")
    return table


def _report15(table, real, rew, nodes, uni):
    c1 = table[table["id"] == "C1"].iloc[0]
    found = c1["p"] < 0.01 and c1["margin"] > 0
    with pd.option_context("display.width", 220, "display.float_format", "{:+.4f}".format):
        print("\n=== Run 15: graph-specific margin, S&P 400/600 unseen names ===")
        print(table.drop(columns=["family"]).to_string(index=False))
    print(f"\nH15 (C1 margin > 0 at alpha 0.01): {'FOUND' if found else 'not found'} "
          f"(margin {c1['margin']:+.4f}, t {c1['t']:+.2f}, p {c1['p']:.4f})")
    table["found_h15"] = (table["id"] == "C1") & found
    return table


if __name__ == "__main__":
    from .runlog import run_logged

    run_logged("replicate", main)
