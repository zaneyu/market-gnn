# Pre-registration: daily graph-signal search with a true holdout (Run 13)

Committed **before** any Run 13 statistic was computed and before any post-2024 price was
fetched. The commit that adds this file is the timestamp. Changes after that commit are listed
at the bottom with reasons.

## Why this design

Runs 1–12 looked at 2014–2024 many times. Searching that window again for "a signal that
works" and reporting the winner would be specification search. So:

- **Development** = 2014-01-02 … 2024-12-30 (the pinned `data_manifest.json` panel). All
  candidates below are computed here, every one is reported, and the count is fixed in advance.
- **Holdout** = first trading day of 2025 … last available close at fetch time. Fetched only
  after the finalists are frozen in a commit. Evaluated once.

The weekly runs found nothing; lead-lag and reversal effects decay within days, so Run 13 works
at **daily** frequency (≈2,500 development dates, ≈490 holdout dates).

## Universe, target, graphs

- Universe: the 90-name default universe (chosen in 2024, so it is point-in-time for the holdout).
- Target: next-day **idiosyncratic** return `e_{t+1} = r_{t+1} − β_i r^m_{t+1}`, β from a
  trailing 252-day OLS on the market (SPY) ending at t.
- Graphs (row-normalized neighbour averaging, PIT):
  `sector` (static GICS-style sectors from `default_sectors`), `correlation` (60-day trailing
  |corr| kNN, k=10, rebuilt at each month end from data through that day), `coholding` (13F
  snapshots as in Run 8; the holdout uses the Dec-2023 snapshot, the latest built in the repo —
  conservative and PIT-valid).

## The search space (N = 11, fixed)

Zero-parameter graph signals, each on 3 graphs (9 candidates):

| id | signal at t | economic story |
|----|-------------|----------------|
| C1 | −(r_t − Ā r_t) | 1-day **peer-relative reversal**: a move not shared by graph peers reverts |
| C2 | −(R5_t − Ā R5_t) | 5-day peer-relative reversal (R5 = 5-day cumulative return) |
| C3 | Ā e_t | daily **lead-lag**: peers' idiosyncratic move today predicts own tomorrow |

Learned (2 candidates): GraphSAGE GNN vs the matched MLP (same network, self-loops only),
daily features [r_t, R5_t, R20_t, σ20_t, e_t], target e_{t+1}, ranking loss, expanding-window
walk-forward refit yearly (first test year 2017), 1-day purge + 5-day embargo, graphs
`correlation` and `coholding`.

## The statistic

The question is whether the **graph adds** signal, so every candidate is scored on what it adds
beyond the stock's own recent return:

- Zero-parameter: per-date rank-IC of the candidate against `e_{t+1}` **cross-sectionally
  residualized on own [r_t, R5_t]** (so plain own-reversal cannot score).
- Learned: per-date paired IC difference GNN − MLP on `e_{t+1}`.

Inference: HAC t with the repo's data-dependent lag and fixed-b p-value (`evaluate.hac_test`).
Controls reported alongside (not in the family): degree-preserving rewire of each graph
(3 seeds), own 1-day reversal IC.

## Selection rule (development → holdout)

1. Compute all 11 on development; BH-FDR across the 11.
2. Finalists = candidates with development BH q ≤ 0.10 **and** a mean exceeding their rewire
   control's, at most 3, ranked by development t.
3. If none qualify, the single highest-t candidate goes to the holdout as **exploratory** and is
   reported as such; no confirmatory claim is possible.

## Holdout test (confirmatory)

For each finalist, the same statistic on the holdout; two-sided fixed-b HAC p; BH at 0.05 across
the finalists. A signal is "found" only if holdout q < 0.05 **and** the sign matches
development. The holdout MDE is reported next to each estimate. No re-tuning, no second look.

## Deviations

**D1 (added after the development run, before any holdout data was fetched).** The development
table showed that the degree-preserving **rewire controls of C1/C2 are themselves strongly
significant** (≈ +0.009, p < 0.001): "peer-relative reversal" with *random* peers still beats
linear residualization on own returns, because the rank-IC picks up nonlinear own-reversal and
market adjustment. So the pre-registered statistic (incremental IC vs 0) cannot by itself show a
*graph* effect. Added, without changing the finalists or the primary test:

- **Graph-specific test**: per-date paired difference, real-graph IC minus the 3-seed rewire IC,
  HAC fixed-b p, BH at 0.05 across the finalists. A **graph** signal is claimed only if a finalist
  passes both the primary test and this one, with development signs.
- Development values of this paired test (all 9, for the record): C1 corr +0.0055 (t 2.99),
  C1 coh +0.0023 (1.92), C1 sector +0.0013 (0.62), C2 corr +0.0032 (1.87), C2 coh +0.0014 (1.22),
  C2 sector +0.0013 (0.63), C3 corr +0.0071 (2.02), C3 coh +0.0061 (1.87), C3 sector +0.0008 (0.21).
- **Power, stated in advance**: at ≈490 holdout days the expected t of the largest graph-specific
  effect (C1 corr) is ≈ 1.3, i.e. roughly 25% power. A holdout null on this test therefore does
  **not** refute the development estimate; only a positive is informative.

## Outcome

Evaluated once on 2025-01-02 … 2026-12-16 (491 days); see RESULTS.md Run 13 and
`results/search.phase_holdout.json`. Primary test: C1-correlation found (q 0.019); C1-co-holding
(q 0.056) and C2-correlation (q 0.32) not. Graph-specific test (D1): none passes at 0.05
(C1-correlation q 0.097).
