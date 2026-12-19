# Pre-registration — Run 15: graph-specific peer-relative reversal on ~1,000 unseen mid/small caps

Committed before any price for this universe was fetched. Date: 2026-12-18.

## Why, and why a stricter bar

Run 13 (2025–26 holdout) and Run 14 (195 unseen large caps) estimated the C1 graph-specific margin
(real correlation-graph peers minus degree-preserving random peers) at +0.0079 (t 2.17) and
+0.0026 (t 1.67): positive, never decisive. Run 14's standard error (~0.0016) was too large for an
effect of ~0.003. This run buys power with ~3–5× more names. Because it is the **third**
confirmatory attempt at the same question, the bar is **α = 0.01** (not 0.05), and all three runs
are reported together whatever the outcome. If this is null, the graph-specific question is closed.

## Data

- Universe: `src/marketgnn/data/run15_universe.csv` — current S&P MidCap 400 and SmallCap 600
  constituents (Wikipedia, 2026-12-18), minus every name used in any earlier run (980 names).
- Prices: yfinance, 2014-01-01 … 2026-12-18, auto-adjusted, benchmark SPY; fetched in batches of
  100, failed tickers retried up to 3 times **before** any analysis.
- Eligibility (unchanged from Run 14): first valid price ≤ 2014-01-10, last ≥ 2026-12-10, ≤ 1%
  missing in between. Survivorship: current membership (survivors), same caveat as all runs.
- Graph, signals, statistic, rewire seeds {0,1,2}, warm-up: identical to Runs 13–14 (60-day
  correlation kNN, k = 10, month-end rebuild).

## The single confirmatory hypothesis

**H15**: the per-date C1 graph-specific margin has mean > 0. Two-sided fixed-b HAC p; **found iff
p < 0.01 and mean > 0.**

Reported, not decision-relevant: C3 and C2 margins; C1 incremental IC vs 0; the margin split by
period (2014–24 vs 2025–26).

## Power, stated in advance

Scaling Run 14's SE by √(195/N): with N ≈ 650 eligible names, SE ≈ 0.00085. At the pooled
estimate so far (~0.003) the expected t ≈ 3.5 (power ≈ 75% at α 0.01); at +0.0026, t ≈ 3.0
(≈ 60%). A null therefore bounds the margin at roughly ≤ 0.002.

## Run once

`python -m marketgnn.replicate --run15`. Deviations listed below.

## Deviations

None to the design. Fetch: 970 of 980 tickers returned data on the first pass; 10 still failed after
3 retries. 696 names passed eligibility (most of the 284 dropped listed after January 2014).

## Outcome

Run once (`results/replicate.run15.json`), 696 names × 2,999 days. **H15 not found**: C1 margin
−0.0008, t −0.73, p 0.47 (95% CI ≈ −0.003 … +0.0014). Not decision-relevant: C1 incremental IC
+0.0038 (t 2.45); C3 margin −0.0018; C2 −0.0017. The graph-specific question is closed.
