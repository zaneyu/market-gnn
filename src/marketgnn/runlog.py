"""Run provenance: every experiment entry point writes results/<module>.json with the
exact inputs and outputs of its last run, so a published number can be traced to the
code, data and environment that produced it.

Recorded: git SHA (and whether the tree was dirty), sha256 of every cached price/volume
parquet and every SEC 13F zip used, the CUSIP map hash, Python and package versions,
argv, wall time, and the full printed output (the result tables). The price files are
not redistributable (Yahoo ToS), so their hashes are the byte-level record: anyone with
the same cache reproduces the run exactly, and a different pull is detected rather
than silently compared.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
_PKG = Path(__file__).resolve().parent


def _sha256(path: Path, memo: dict) -> str:
    st = path.stat()
    key = f"{path.name}:{st.st_size}:{int(st.st_mtime)}"
    if key not in memo:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        memo[key] = h.hexdigest()
    return memo[key]


def _hashes(paths: list[Path]) -> dict[str, str]:
    """sha256 per file, memoised on (name, size, mtime) so 13F zips hash once."""
    memo_path = ROOT / ".cache" / "sha256_memo.json"
    memo = json.loads(memo_path.read_text()) if memo_path.exists() else {}
    out = {str(p.relative_to(ROOT)): _sha256(p, memo) for p in sorted(paths) if p.is_file()}
    memo_path.parent.mkdir(parents=True, exist_ok=True)
    memo_path.write_text(json.dumps(memo, indent=0))
    return out


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src"))}


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "torch-geometric", "lightgbm"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[pkg] = metadata.version(pkg)
    return out


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def run_logged(name: str, main) -> None:
    """Run ``main()`` with stdout tee'd, then write results/<name>[.<args>].json."""
    buf = io.StringIO()
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with contextlib.redirect_stdout(_Tee(sys.stdout, buf)):
        main()
    record = {
        "module": name,
        "argv": sys.argv[1:],
        "started_utc": started,
        "seconds": round(time.time() - t0, 1),
        "git": _git(),
        "versions": _versions(),
        "inputs": _hashes(
            list((_PKG / "data" / "cache").glob("*.parquet"))
            + list((ROOT / ".cache" / "13f").glob("*.zip"))
            + [_PKG / "data" / "cusip_map.csv", ROOT / "data_manifest.json"]
        ),
        "output": buf.getvalue().splitlines(),
    }
    tag = "_".join(a.lstrip("-").replace("/", "-") for a in sys.argv[1:])
    fname = f"{name}.{tag}.json" if tag else f"{name}.json"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / fname).write_text(json.dumps(record, indent=1) + "\n")
    print(f"[runlog] wrote results/{fname}", file=sys.stderr)
