# Adversarial review & corrections

This repo argues that most "graph alpha" is an artifact you can only catch by trying hard to
break your own result. So it gets held to the same standard: below are the rounds of
**adversarial review** it has survived (independent hostile passes over statistical rigor, 13F
data integrity, code correctness, and claims-vs-evidence) and every fix they produced. Findings
were verified against the code/data before acting; a few reviewer claims were **rejected on
verification** and are noted as such. The Run 10 round at the bottom is the cautionary tale: a
published-looking headline number turned out to be a linear-algebra artifact.

## Fixed — data & correctness

- **CUSIP map silently isolated 5 names.** `BAC`, `SCHW`, `DIS`, `AMT`, `SPG` carried
  bond / depositary-share / placeholder / lowercase-typo identifiers, so the exact `isin` match
  found **0–6 filing rows** for each and those names became **isolated nodes** in the co-holding
  graph. Corrected to the equity common-stock CUSIPs (now 1,455–4,731 holder rows each). Guarded
  by a new **CUSIP check-digit test** (CI) and a **data-gated full-coverage test** (all universe
  names must have ≥1 holder in the latest snapshot).
  *Reviewer also flagged `RTX` → `75513E101`; this round rejected it, claiming `75513E101` had
  **0** rows. That verification was wrong (2,000+ holders per snapshot from Dec-2020; see Round 4,
  which also found the pre-2020 RTX price history is United Technologies', not Raytheon Co's).*
- **Silent synthetic fallback under a "REAL prices" header.** `load_market(synthetic=False)` caught
  every exception and returned a 60-name synthetic panel with only a one-line notice. It now
  **raises** by default (opt-in `allow_synthetic_fallback` emits a loud banner and matches the
  requested universe).
- **Doubled mutual edges.** `edges_from_pairs(symmetric=True)` re-added a reverse for every row,
  so a mutual kNN pair got 4 edges (double weight, inflated `avg_degree`). Now de-duplicated
  (max weight per directed pair). New regression test.
- **Temporal graph node-ordering was assumed, not enforced.** The GConvGRU indexed provider-graph
  edges positionally against `prices.columns`; a divergent order would silently scramble every
  edge. Added `_align` to remap (or no-op fast-path) the graph onto the fixed universe.

## Fixed — PIT correctness

- **13F amendments and late filers leaked in.** The loader used `startswith("13F-HR")` (matched
  `/A` amendments) and never checked filing date. Now an **exact `13F-HR`** match plus a
  **`FILING_DATE <= public`** filter — only filings actually public at the as-of date.
- **`pick_asof` returned a not-yet-public graph** before the first snapshot's public date. Now
  returns an **empty graph** at that boundary.

## Fixed — statistics

- **The pre-registered primary endpoint (H1) was never computed.** The study claimed a
  GNN-vs-matched-MLP comparison and `power.py` was powered for the *IC-difference* series, but the
  code only tested each cell's IC-vs-zero. Added `train.primary_endpoint`: the **paired per-date
  IC-difference** (GNN − MLP) with a HAC t, block-bootstrap CI, and MDE, reported outside the FDR
  family. (Synthetic: ΔIC +0.005, t 0.33, p 0.75.) Honest framing (tightened by a later pass): H1
  isolates the incremental value of *message-passing* over an already-graph-informed MLP (both see
  the neighbour feature), and its MDE (~0.047) sits above a plausible message-passing edge
  (~0.005–0.02), so H1 is **underpowered for a small edge** — consistent with, but not ruling out,
  one. The load-bearing power comes from the planted-recovery runs, not H1.
- **BH-FDR pooled heterogeneous endpoints (ret + vol) and null controls into one family.** Now
  applied **within each target family** and over the **discovery family only** (excluding the
  rewire/none/own-mom controls, which are diagnostics). *Honest correction to the first draft of
  this note:* excluding the controls is the discovery-family argument, **not** a way to remove a
  "discovery bias" — pooling placebos would only enlarge `m` and make the real endpoints *harder*
  to call significant (more conservative). It flips no conclusion here (every real endpoint has
  p ≫ 0.05); a later adversarial pass caught the inverted reasoning and it is corrected here.
- **MDE was mis-scaled.** `power.py` fed the *marginal* IC sd as the AR(1) *innovation* sd
  (over-dispersing the series by up to 2.3×) and used a larger HAC lag than the real test. Now
  scales the innovation to `sd·√(1−φ²)`, starts from the stationary distribution, and uses the
  same Newey–West lag as evaluation. (MDEs shifted modestly, e.g. co-holding real 0.023 → 0.025.)
- **Purge could decouple from the label horizon.** Train now derives the minimum purge (in
  rebalance steps) from `label_horizon` and the actual rebalance spacing and never trusts a
  smaller knob; the temporal runner's train/test gap is likewise derived from real date spacing,
  not a hardcoded weekly cadence.

## Fixed — honesty / claims

- **"~4,370 institutions" was prose no code emitted.** The runner now prints the real per-snapshot
  range (**~2,500–5,800**, median ~3,600) and universe coverage; docs cite the range.
- **"byte-identical" reproducibility was unachievable** — Yahoo retroactively re-adjusts historical
  closes. Docs and `snapshot.py` now state real-data figures reproduce to **~2 sig figs**, and that
  the **seeded synthetic recoveries** carry the load-bearing power claims.
- **The reversal positive control is survivorship-exposed** (a positive return claim on current
  membership). Now labelled as a harness control, not a tradable finding.
- Corrected downstream numbers after the CUSIP/graph fixes: co-holding real IC +0.010 → **+0.012**
  (still a powered null), avg degree 18.6 → **16.9**, temporal real graph +0.013 → **+0.006** (≈
  its no-graph twin). The qualitative conclusion — **the graph adds no return signal that
  survives** — is unchanged and, if anything, slightly stronger.
- Synced the stale `paper/note.md` (was "45 tests", Runs 1–5 only) to the full nine-run state;
  test count **59 → 62**.

## Rejected on verification

- *"RTX CUSIP is wrong"* — kept `755111507`. **Overturned in Round 4:** the rejection was itself
  wrong.
- *"The temporal blindfold isn't blind (no-graph baseline is significant)"* — true only at the
  smaller **test** config (n=40, 60 epochs), where own-momentum proxies the block spillover; at the
  default run (n=60, 300 epochs) the blindfold is null (−0.012). The test's docstring/assertions
  were corrected to claim only what holds in both configs (the graph adds **incremental** IC).

## Round 3 — Run 10 pre-merge validation: the indefinite-target BLOCKER

Run 10 (graph-structured covariance → minimum-variance portfolio) went through a pre-merge
validation team (test suite vs main, per-file adversarial review, end-to-end integration).
It caught a bug the developer, the spec-review loop, AND a first integration pass had all
rationalized away:

- **The graph shrinkage target was indefinite.** Zeroing off-graph entries of the
  constant-correlation matrix breaks positive-semidefiniteness at realistic equity correlations
  (verified: min eigenvalue −3.8e-5; indefinite in 8/13 sampled real windows). A convex
  combination `δT + (1−δ)S` is only guaranteed PSD when both operands are, so the unconstrained
  GMVP was optimizing over a **non-covariance** — and the draft's dramatic headline ("naive
  covariance-space graph injection is 8–12× worse than Ledoit–Wolf; rewire 112×") was a
  **leverage artifact**, not a covariance-quality measurement. An earlier integration pass had
  explicitly blessed those numbers as "legitimate unconstrained-GMVP-on-a-bad-covariance
  behavior". Fixed by eigen-clip **PSD projection** of the target and a **Cholesky-guarded**
  GMVP (`solve` raises only on exact singularity, never on an indefinite matrix — it silently
  returns sign-flipped weights). Corrected result: the masked estimators moved from 8–12× LW to
  **~1.02× (n.s.)** — every graph estimator statistically indistinguishable from Ledoit–Wolf.
  The conclusion ("the null extends from alpha to risk") survived; the exciting sub-plot did not.
- **The regression guard was then mutation-tested and found vacuous.** The first PSD test used a
  block graph on a block market — where the zeroed entries are ~0 anyway, so the raw target is
  PSD and deleting the fix still passed all tests. Replaced with the hard case (dense one-factor
  market × sparse ring adjacency that contradicts it) plus a precondition assert that the raw
  target is indefinite; verified by mutation (removing the projection now fails the test).
- Smaller catches from the same round: a tautological PIT test (compared two identical arrays;
  rewritten against the actual rolling-window loop with an exact first-period check), a
  Ledoit–Wolf test that any wrong-but-in-[0,1] shrinkage would pass (now pins the intensity),
  a glasso "recovery" test that a one-shot soft-threshold could pass (now requires convergence
  and Θ≈Z), a fallback test that didn't verify the fallback fired (now exact-matches it), and a
  locale-dependent SEC date parse from the Run 8 loader that would silently empty the graph on
  non-English machines (fixed with an explicit month map + raise-on-empty guards).

Moral, twice over: the number that makes the best story is the one to distrust first — and a
regression test isn't a guard until you've watched it fail.

## Round 4 — full-repo audit (Dec 2026)

An independent audit of the statistics, the 13F pipeline and the docs, verified against the
cached SEC data and by simulation before anything was changed. The real-data runs with a
`results/<module>.json` record were then re-executed and RESULTS.md updated. Runs 3 and 4 have no such
record, so their numbers are not traceable in the same way.

**Fixed — data**
- **The CUSIP map was still wrong for nine names.** The Round-1 coverage guard only asked for
  ≥1 holder in the *latest* snapshot, so it missed: `TMUS` mapped to MetroPCS (**0 holders in
  every snapshot**); `RTX` mapped to legacy Raytheon Co, a different stock from the RTX price
  history (United Technologies until 2020; and Raytheon Co itself vanished from filings after the
  merger, 1,464 → 0 holders); `GE` and `LIN` lost ~98% of holders after their 2021 reverse split /
  2023 re-domiciliation changed the CUSIP; `AVGO`, `BKNG`, `SPGI`, `GOOGL`, `LIN` were absent from
  the early snapshots because their predecessor/renamed CUSIPs (Avago, Priceline, McGraw Hill,
  Google, Praxair) were not mapped. These names were isolated or near-isolated nodes in some or
  all snapshots. The map now allows several CUSIPs per ticker, each alias documented; matching is
  case-insensitive; the holder cache key hashes the map. The new guard requires ≥150 holders for
  every listed name in **every** snapshot (fewest now: 203).
- **The 13F public date was a fixed Feb 15.** When Feb 14 fell on a weekend/holiday the legal
  deadline rolled to Feb 16–17, so every filer who used the rolled deadline was dropped (the
  Dec-2014/2015/2020 snapshots had ~25–35% fewer filers than trend). The public date is now the
  rolled deadline + 1 business day. No look-ahead either way, but uneven coverage.

**Fixed — inference**
- **The HAC t-test over-rejected.** Rule-of-thumb lag + normal p-values rejected a true null
  9% (φ=0.4) to 17% (φ=0.7) of the time at n=125. Now: lag = max(rule of thumb, Andrews AR(1)
  plug-in) and p-values from the fixed-b reference distribution at (n, lag); simulated size is
  ~5% at φ=0 and ~9% at φ=0.7. `power()` uses the same test, so MDEs describe the reported test
  (they were understated). Guarded by a size test.
- **Rewire rows mixed seeds:** `mean_ic` averaged 3 seeds while t/p/MDE used seed 0. Now all
  come from the seed-averaged series.
- **Block bootstrap used block length 2.** Now ~n^(1/3).
- **The planted co-holding recovery planted on the Dec-2023 graph but served the synthetic
  dates the 2014–2020 snapshots**, so it measured recovery over the wrong graph. It now serves
  the planted graph on every date. (Recovery rose from +0.027 to +0.080 IC: the old figure
  understated power.)
- **The primary endpoint (H1) had only ever been run on synthetic data.** `configs/real.yaml`
  now runs it on the real panel; see RESULTS.

**Fixed — engineering**: the price cache key ignored tickers and dates (a different universe
silently got the old panel); `pandas>=2.2` (the code needs `include_groups`); CI on 3.10/3.12 with
ruff and a CPU-torch job (the 3 torch tests had never run in CI); `snapshot.verify` wired in.

**What changed in the results** — the headline survives; one sub-result flipped:
- 13F lead-lag (Run 8): +0.012, HAC t 1.40 → **1.34**, MDE 0.025 → **0.026**. Still a powered null.
- Vol spillover (Run 11): +0.038, t 2.65 → **3.05**, still FDR-significant and rewire-clean,
  with the same identification limit.
- Risk (Run 10): covariance-space masked co-holding moved from "indistinguishable from LW"
  (t +1.03) to **significantly worse** (t +2.48, p 0.015) and no better than its own rewire.
  Glasso is unchanged in substance (0.987×, n.s.).

Moral: a coverage test that asks for "≥1" proves only that something matched.

## Round 5 — the daily result was not what it said (Dec 2026)

Round 4 checked the daily runs' p-values and dates and passed them. It never asked whether the
statistic measured its own name. One control would have caught it: score the thing the statistic
claims to exclude. Own reversal scored +0.0089 (t 4.0) on "beyond own reversal".

- **Statistic:** a linear residual scored with a rank correlation. Now a partial rank correlation.
- **Control:** a rewiring that added edges, under a docstring that said it preserved degree. The
  function was right for directed graphs and the caller used it on a symmetric one. Now
  `undirected_rewire`, with a test on every peer count.
- **Gap:** signal and target shared a closing price and nobody reported what one day of separation does.
  It removes the effect.
- **Claims:** two withdrawn, listed under "Correction to Runs 13 to 15" in RESULTS.md. The original
  code path is kept so the published numbers can still be reproduced.
