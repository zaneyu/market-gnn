# Pre-registration — Run 14: does the *graph* part of peer-relative reversal replicate on unseen stocks?

Committed before any price for the replication universe was fetched. Date: 2026-12-18.

## Why

Run 13 replicated reversal relative to correlation-graph peers in a 2025–26 holdout (incremental
IC +0.013, q 0.019), but the **graph-specific** margin (real peers minus degree-preserving random
peers) was +0.008, t 2.17, q 0.097 — positive in development and holdout, short of the bar, with
~25% power. The 2025–26 holdout is spent. The only unspent data that can test the same question is
**other stocks**: this is a cross-sectional replication.

## Data

- Universe: `REPLICATION_UNIVERSE` in `src/marketgnn/data/universe.py` (S&P 500 names disjoint from
  the 180 names used in any earlier run). Fetched once from yfinance, 2014-01-01 … 2026-12-18,
  benchmark SPY (same loader as every run).
- Eligibility, applied mechanically after the fetch: first valid price ≤ 2014-01-10, last valid
  price ≥ 2026-12-10, ≤ 1% missing daily prices in between. Failing names are dropped, not replaced.
  Survivorship: current membership, same caveat as earlier runs.
- Graph: the Run 13 correlation graph built *within this universe* (60-day window, kNN k = 10,
  rebuilt at each month end from data through that day). No parameter is changed.
- Evaluation dates: every trading day after the 260-day warm-up through the last day with a t+1.

## Hypotheses (the whole family)

The statistic is the Run 13 per-date paired difference: incremental rank-IC (beyond own [r1, r5])
of the signal on the real graph minus the mean over rewire seeds {0, 1, 2}.

- **H14a**: C1 = −(r_t − peer-mean r_t), the Run 13 finalist that replicated.
- **H14b**: C3 = peer-mean of idiosyncratic e_t (daily lead-lag), whose development graph margin
  was +0.0071 (t 2.02) and which never reached a holdout.

Two-sided fixed-b HAC p (data-dependent lag), BH at 0.05 across H14a/H14b. A **graph-specific
signal is found** for a hypothesis if q < 0.05 and the mean difference is > 0 (the Run 13 sign).

Reported but not part of the decision: each signal's incremental IC (vs 0), C2's graph margin,
and the 2014–2024 / 2025–26 split of each margin.

## Power, stated in advance

Run 13 dev C1 margin: t 2.99 on 90 names × 2,506 days. With ~170 names × ~3,000 days the expected
t is roughly 2.99 × √(3000/2506) × √(170/90) ≈ 4.5 if the effect transfers at its development
size; ≈ 2.3 if at half size. So a null here **would** be informative about an effect of
development size.

## Analysis is run once

`python -m marketgnn.replicate`. No change to the universe, graph, statistic or eligibility rule
after the fetch; any deviation is listed below with its reason.

## Deviations

**D1.** Seven listed names (AES, AVB, BK, EA, EQR, IPG, MMC) returned no data from yfinance on the
single fetch (transient "possibly delisted" errors, not real delistings). They failed the
eligibility rule and were dropped as the rule says; they were **not** re-fetched, because doing so
after seeing the result would be a post-hoc change. 195 of 202 names were evaluated.

## Outcome

Run once (`results/replicate.json`). Graph-specific margin, 195 names × 2,999 days:
H14a C1 +0.0026 (t 1.67, q 0.198), H14b C3 +0.0017 (t 0.59, q 0.555). **Neither found.**
Not in the family: C1's incremental IC (vs 0) +0.0052, t 3.15.
