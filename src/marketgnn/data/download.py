"""Data access: cached daily OHLCV + an exogenous SPY benchmark.

Real data comes from yfinance (parquet-cached so a reviewer pays the download
once). Everything degrades gracefully: with ``synthetic=True`` or when yfinance /
network is unavailable, it returns the synthetic factor market so the pipeline
still runs offline.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import pandas as pd

from ..dataset import make_synthetic

CACHE = Path(__file__).resolve().parent / "cache"


def _cache_path(name: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    return CACHE / f"{name}.parquet"


def price_cache_key(tickers, start: str, end: str, benchmark: str = "SPY") -> str:
    """Short, deterministic key over everything that changes the downloaded panel."""
    blob = json.dumps([sorted(set(tickers)), str(start), str(end), benchmark])
    return "prices_" + hashlib.sha256(blob.encode()).hexdigest()[:12]


# Pre-hash cache files committed to the repo (pinned by data_manifest.json).
_LEGACY_KEYS = ("prices", "extended")


def _paths(key: str):
    return _cache_path(f"{key}_px"), _cache_path(f"{key}_vol"), _cache_path(f"{key}_mkt")


def _legacy_match(key: str, tickers, start: str, end: str, tol_days: int = 7) -> bool:
    px_p = _paths(key)[0]
    if not all(p.exists() for p in _paths(key)):
        return False
    px = pd.read_parquet(px_p)
    if set(px.columns) != set(tickers) or len(px.index) == 0:
        return False
    slack = pd.Timedelta(days=tol_days)
    return (abs(px.index[0] - pd.Timestamp(start)) <= slack
            and abs(px.index[-1] - pd.Timestamp(end)) <= slack)


def _read(key: str):
    px_p, vol_p, mkt_p = _paths(key)
    return pd.read_parquet(px_p), pd.read_parquet(vol_p), pd.read_parquet(mkt_p).iloc[:, 0]


def download_prices(tickers, start: str, end: str, *, benchmark: str = "SPY", cache_key: str | None = None):
    """Return (prices, volume, market_return). Cached to parquet under a key hashed from
    (sorted tickers, start, end, benchmark) unless ``cache_key`` is given explicitly. On a
    miss, a committed legacy cache file is adopted iff its columns and date range match."""
    tickers = list(tickers)
    key = cache_key or price_cache_key(tickers, start, end, benchmark)
    px_p, vol_p, mkt_p = _paths(key)
    if px_p.exists() and vol_p.exists() and mkt_p.exists():
        return _read(key)
    if cache_key is None:
        for legacy in _LEGACY_KEYS:
            if _legacy_match(legacy, tickers, start, end):
                return _read(legacy)

    import yfinance as yf  # lazy: only needed for a real pull

    syms = list(dict.fromkeys(tickers + [benchmark]))
    raw = yf.download(syms, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].reindex(columns=syms).dropna(how="all")
    volume = raw["Volume"].reindex(columns=syms).reindex(prices.index)
    market = prices[benchmark].pct_change()

    prices = prices.drop(columns=[benchmark])
    volume = volume.drop(columns=[benchmark])
    prices.to_parquet(px_p)
    volume.to_parquet(vol_p)
    market.to_frame("market").to_parquet(mkt_p)
    return prices, volume, market


def _verify_against_manifest(prices: pd.DataFrame, start: str, end: str) -> None:
    """Warn (never raise) if the pinned universe/range loads but its hash drifted."""
    from . import snapshot

    if not snapshot.MANIFEST.exists():
        return
    m = json.loads(snapshot.MANIFEST.read_text())
    if set(prices.columns) != set(m.get("universe", [])) or (m.get("start"), m.get("end")) != (start, end):
        return  # a different universe/range than the one pinned: nothing to compare
    if not snapshot.verify(prices):
        warnings.warn("loaded price panel hash differs from data_manifest.json "
                      "(vendor re-adjustment drift is expected over time)", stacklevel=3)


def load_market(*, synthetic: bool, tickers=None, start="2014-01-01", end="2024-12-31",
                allow_synthetic_fallback: bool = False, **kw):
    """Single entry point used by the trainer.

    With ``synthetic=True`` returns the offline factor market. With ``synthetic=False``
    it returns REAL data and, by default, **raises** if that data is unavailable rather
    than silently substituting synthetic — so a results table headed "real prices" can
    never be quietly computed on a 60-name synthetic panel (which is a different
    universe entirely). Pass ``allow_synthetic_fallback=True`` to opt into the old
    degrade-gracefully behaviour for interactive/offline demos; it emits a LOUD banner
    and returns synthetic data for the *requested* tickers so at least the universe
    matches."""
    if synthetic:
        return make_synthetic(**kw)
    try:
        from .universe import default_sectors

        prices, volume, market = download_prices(tickers, start, end)
        _verify_against_manifest(prices, start, end)
        sectors = default_sectors(list(prices.columns))
        return prices, volume, sectors, market
    except Exception as exc:  # noqa: BLE001 -- offline / missing dep
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"real market data unavailable ({exc}); refusing to silently return "
                f"synthetic data for a synthetic=False call. Pre-populate the parquet "
                f"cache, install yfinance, or pass allow_synthetic_fallback=True."
            ) from exc
        n = len(list(tickers)) if tickers is not None else 60
        print("\n" + "!" * 72 + f"\n[download] REAL DATA UNAVAILABLE ({exc}).\n"
              f"[download] FALLING BACK TO SYNTHETIC ({n} names) — results are NOT real.\n"
              + "!" * 72 + "\n")
        return make_synthetic(n_assets=n, **kw)
