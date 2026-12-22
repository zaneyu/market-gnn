# Results log

Honest running log of what the experiments actually show. Numbers are gross rank-IC,
out-of-sample under purged walk-forward, HAC t-stats, BH-FDR across the grid.

## Run 1 — ridge baseline, real data (2014–2024)

- **Universe:** 90 large-cap US names, *current* membership (survivorship-biased →
  **return claims restricted; volatility target is robust**). PIT membership is the fix (TODO).
- **Cadence:** weekly, 5-day-ahead labels, corr window 60d, k=10, 338 test weeks.
- **Model:** ridge (graph enters only via the neighbour-return feature — the full
  topology test needs the GNN).

| graph        | target | mean IC | HAC t | FDR sig |
|--------------|--------|---------|-------|---------|
| correlation  | ret    | +0.004  | 0.27  | no      |
| shrinkage    | ret    | +0.004  | 0.24  | no      |
| frozen       | ret    | +0.002  | 0.12  | no      |
| sector       | ret    | +0.003  | 0.21  | no      |
| none         | ret    | +0.004  | 0.25  | no      |
| correlation  | vol    | +0.470  | 49.4  | **yes** |
| shrinkage    | vol    | +0.470  | 49.4  | **yes** |
| frozen       | vol    | +0.471  | 49.5  | **yes** |
| sector       | vol    | +0.470  | 49.8  | **yes** |
| none         | vol    | +0.471  | 49.5  | **yes** |

**Read:**
1. **Returns are unpredictable** here — every graph kind ≈ 0, none significant. Expected.
2. **Volatility is highly predictable** (clustering: trailing vol → forward vol). Anchor OK.
3. **The graph adds nothing (this model).** Dynamic correlation ≈ frozen static ≈ *no graph*.
   The weekly correlation-graph churn does not earn its keep; a frozen graph does as well,
   and so does none. Shrinkage doesn't move it because there was no lift to recover.

**Caveats / next:**
- Ridge sees the graph only through one engineered feature. The topology test is the
  GNN≡MLP A/B — run next on this data (synthetic GNN already showed mild over-smoothing,
  i.e. graph *hurting*).
- vol IC ≈ 0.47 is large but consistent with volatility persistence; leak/PIT tests pass.
  A robustness check (longer horizon, QLIKE vs a naive trailing-vol forecast) is on the list.
- Survivorship: current-membership universe. Volatility conclusions are robust to it;
  return conclusions are held pending PIT membership.

*Interpretation stance:* "the graph doesn't help, and here's the frozen-graph control that
proves the churn isn't the point" is the finding — not a failure.

## Run 2 — GNN vs matched MLP, real data (the topology test)

Same universe/cadence. GNN ≡ MLP + graph-conv (shared head, ranking loss, purged-val early
stopping, equal budget). `none` is the integrity check; `correlation` is the real test.

| graph        | model | target | mean IC | HAC t | FDR sig |
|--------------|-------|--------|---------|-------|---------|
| none         | mlp   | vol    | +0.481  | 43.8  | yes     |
| none         | gnn   | vol    | +0.481  | 43.8  | yes     |
| correlation  | mlp   | vol    | +0.477  | 43.2  | yes     |
| correlation  | gnn   | vol    | +0.475  | 40.8  | yes     |
| correlation  | mlp   | ret    | +0.004  | 0.35  | no      |
| correlation  | gnn   | ret    | +0.014  | 1.10  | no      |

(Rerun in Round 4 with `python -m marketgnn.train --config configs/real.yaml`, 338 test dates;
the earlier figures were mlp/gnn ret +0.001/+0.009 and vol 0.489/0.486, the same picture. GNN
training is not bit-deterministic across torch versions, so expect the third decimal to move.)

**Primary endpoint (H1) on real data** — first run in Round 4; before that it existed only on
synthetic data. Paired per-date IC difference, GNN minus MLP, correlation graph, target = return:
**ΔIC +0.0105, HAC t 1.09, p 0.28, 95% block-bootstrap CI [−0.008, +0.029], MDE₈₀ 0.030, n = 338.**
No significant message-passing gain. The MDE is above the ~0.005–0.02 edge a plausible
message-passing gain would have, so H1 stays underpowered for a small edge: the estimate is
consistent with zero and with a small positive effect.

**Read:**
1. **Integrity check passes on real data:** `none` GNN == MLP to the digit (0.481/0.481) —
   zeroing the graph recovers the MLP exactly. The A/B is clean.
2. **Topology adds nothing detectable.** On volatility, message passing over the correlation graph
   makes it *slightly worse* (0.477 → 0.475) — over-smoothing, as predicted. On returns, both are
   indistinguishable from zero (GNN +0.014, HAC t 1.10, n.s.).

**Bottom line across both runs:** the graph does not earn its keep on this data — not as a
frozen or dynamic feature (Run 1), not as GNN topology (Run 2). That is the honest, controlled
answer. The lead-lag / temporal channel (v2) remains the one untested route by which a graph
could plausibly help returns.

## Run 3 — volatility robustness: model vs naive random-walk forecast

Is the ~0.48 vol IC real skill or just volatility persistence? Compared ridge against the
naive forecast "forward vol = trailing 20d vol" on the same OOS observations.

| metric              | model  | naive  | delta   |
|---------------------|--------|--------|---------|
| rank-IC             | +0.479 | +0.435 | +0.044  |
| QLIKE (lower=better)| 1.79   | 0.658  | +1.13   |

**Read:** the naive forecast alone gets **0.435 of the 0.479** — ~90% of the vol
"predictability" is just **volatility persistence**, not model skill. The model adds a small,
genuine ranking increment (**+0.044**) but is **worse on level accuracy (QLIKE)** — ridge on
cross-sectionally-normalized features ranks marginally better while producing a badly-scaled
level forecast. **Do not oversell the 0.48**: the honest statement is "cross-sectional vol is
highly persistent; the model adds a modest ranking edge over trailing vol and does not improve
the calibrated level forecast." (`python -m marketgnn.robustness`)

## Run 4 — point-in-time S&P 500 membership (inclusion-bias correction)

Reconstructed PIT membership from the public S&P 500 change log (Wikipedia) and re-ran with
each cross-section restricted to as-of members. 7 of the 90 names were added mid-window
(TSLA 2020-12, AMD 2017-03, PYPL 2015-07, NOW, TMUS, GOOGL, AVGO); universe grows 83 -> 90.

| graph        | target | IC (no membership) | IC (PIT membership) |
|--------------|--------|--------------------|---------------------|
| correlation  | ret    | +0.010 (t 0.65)    | +0.008 (t 0.49)     |
| none         | ret    | +0.010 (t 0.63)    | +0.004 (t 0.25)     |
| correlation  | vol    | +0.479             | +0.473              |
| none         | vol    | +0.480             | +0.474              |

**Read:** correcting inclusion timing **shrinks the (already-insignificant) return IC** — a
small survivorship inflation removed, in the expected direction. Volatility and the core
conclusion (graph doesn't help) are unchanged.

**LIMITATION (blunt):** this corrects inclusion *timing* for current members. It does NOT
restore delisted names — yfinance has no prices for them — so the run is inclusion-corrected
but **not fully survivorship-free**. That needs a vendor with delisted prices (e.g. CRSP).
The machinery (`apply_delistings`, membership mask) is built and tested; the binding
constraint is the data source, and it's stated rather than papered over.

## Run 5 — the lead-lag / spillover channel (the one that should carry return signal)

Runs 1-2 tested the *contemporaneous* graph — the configuration that structurally cannot
carry return signal. The channel that can is **lead-lag / momentum spillover**: neighbours'
*past* returns predicting a name's *future* return (Cohen-Frazzini economic links,
Menzly-Ozbas cross-industry lead-lag, Moskowitz-Grinblatt industry momentum). Signal at t =
edge-weighted mean of neighbours' return over (t-h, t]; target = own return over (t, t+h].
Zero parameters — nothing to overfit.

**First, prove the pipeline can detect it (planted-signal recovery, synthetic).** A synthetic
market with a *planted* block-lead-lag effect: `python -m marketgnn.leadlag --synthetic-planted`

| edges  | signal        | mean IC | HAC t | MDE₈₀ | FDR sig |
|--------|---------------|---------|-------|-------|---------|
| sector | leadlag       | +0.089  | 9.59  | 0.028 | **yes** |
| sector | leadlag_resid | +0.085  | 9.47  | 0.027 | **yes** |
| rewire | leadlag       | −0.001  | −0.49 | 0.021 | no      |

The pipeline **recovers** the planted effect over the true graph (well above MDE), it
**survives** the own-momentum control (`_resid`), and the degree-preserving **rewire null
finds nothing**. So a null on real data means *absent*, not *undetectable*.

**Then real data (90 large-caps, 2014-2024, weekly):**

| edges       | signal        | mean IC | HAC t | MDE₈₀ | FDR sig |
|-------------|---------------|---------|-------|-------|---------|
| sector      | leadlag       | +0.006  | 0.64  | 0.027 | no      |
| sector      | leadlag_resid | +0.008  | 1.17  | 0.022 | no      |
| correlation | leadlag       | −0.008  | −0.75 | 0.033 | no      |
| rewire      | leadlag       | +0.000  | +0.06 | 0.008 | no      |

**Read — a POWERED null, which is the actual result:** we had 80% power to detect an IC of
~0.03 (the lead-lag literature implies ~0.02-0.04) and found ~0.006. Industry/correlation
lead-lag is **not present in liquid large-caps at weekly frequency over 2014-2024** — fully
consistent with the literature, where the effect lives in **small, illiquid names** (which
this universe excludes by construction) and has decayed post-2000. The rewire null and the
planted-recovery bracket the claim: the harness would have seen it; it isn't there.

## Run 6 — real-data positive control: the harness DOES find a non-null

Are the graph nulls real absences, or can this pipeline just not find return signal?
Answer by pointing the same leak-free HAC harness at pre-specified, textbook cross-sectional
anomalies (not discovered or tuned here). `python -m marketgnn.signals`

| signal        | mean IC | HAC t | p      | turnover | FDR sig |
|---------------|---------|-------|--------|----------|---------|
| **reversal_1d** | **+0.0151** | **+3.39** | **0.0007** | 0.33 | **YES** |
| reversal_1w   | +0.0002 | +0.02 | 0.99   | 0.33     | no      |
| momentum_12_1 | +0.0089 | +0.42 | 0.67   | 0.10     | n.s.    |

**Read — a genuine non-null.** Short-term (1-day) reversal (Lehmann 1990 / Jegadeesh 1990) is
**strongly significant** on real data — IC +0.015, HAC t 3.4, p<0.001 over 2,506 non-overlapping
daily cross-sections, clearing FDR. So the pipeline finds real return signal *where it exists*;
the graph nulls are genuine absences, not a broken harness. Note it decays by the weekly horizon
(reversal_1w null) — which is exactly why the weekly graph runs saw nulls.

**Cost model makes the caveat a number (`python -m marketgnn.costs`).** The reversal_1d quintile (q=0.2)
long-short is +0.38 Sharpe **gross** but its **breakeven cost is 0.9 bps** — below the ~2–5 bp
large-cap round-trip — so net Sharpe is **−1.77 at 5 bps**, −3.9 at 10 bps. It is a genuine
statistical effect (real return signal exists) that is **arbitraged net of costs**: a positive
control, not a tradable strategy. Momentum_12-1 has lower turnover (breakeven ~12 bps) but isn't
statistically significant here. Reporting the effect *and* exactly where costs kill it is the point.

## Run 7 — extended universe (194 names) + liquidity-conditioned reversal

Widened to ~180 mid/large names (all public pre-2014, so no IPO gaps), giving a real
liquidity range and more power. Short-term reversal is documented to be an illiquidity /
arbitrage-cost effect, so it should concentrate in less-liquid names. Split each cross-section
into liquidity terciles (trailing dollar volume): `python -m marketgnn.conditioning`

| liquidity tercile | mean IC | HAC t | p       |
|-------------------|---------|-------|---------|
| least liquid      | +0.0193 | 4.18  | <0.001  |
| mid               | +0.0198 | 3.96  | <0.001  |
| most liquid       | +0.0132 | 2.83  | 0.005   |
| **low − high spread** | **+0.0061** | **1.45** | **0.15** |

**Read — honestly nuanced.** Reversal is **significant across all liquidity terciles** on 194
names (stronger t-stats than the 90-name run — power gained). It is directionally weaker in the
most-liquid names, but the **low-minus-high gradient is *not* statistically significant** (p 0.15).
So the illiquidity-concentration hypothesis is **not confirmed** here — expected, because even the
"least liquid" tercile of a mid/large-cap universe is still fairly liquid; the documented gradient
lives in genuinely small/illiquid names this set still excludes. Refusing to claim the gradient it
doesn't support is the point. Figures: `figures/reversal_by_liquidity.png`, `reversal_cost_decay.png`.

## Run 8 — a REAL economic-link graph: 13F institutional co-holding

Runs 1–5 tested the graph as a **correlation/industry proxy** for economic linkage. The
lead-lag literature (Anton–Polk, "Connected Stocks", JF 2014) points at a *genuine* link:
stocks held by the **same institutions** comove and lead-lag through correlated fund flows.
So build that graph from the actual filings and run the identical harness on it. Source:
the SEC's structured **13F** datasets — 11 year-end snapshots (Dec-2013 … Dec-2023), **~2,500–
5,800 filing institutions per snapshot** (median ~4,000, printed at runtime), with every listed
universe name held by ≥203 filers in every snapshot (PYPL is absent before its 2015 listing).
*Revised in Round 4 (REVIEW.md): an earlier CUSIP map left TMUS, RTX, GE, LIN and the early years
of AVGO/BKNG/SPGI/GOOGL isolated; the tables below are from the corrected map.* Two stocks are
linked by the cosine of their binary institutional-holder vectors (kNN, k=10; avg degree ~17.5). **Point-in-time by
construction:** the `{Y}q1` dataset holds Dec-(Y-1) positions filed within the 45-day deadline
and public the business day after the (holiday-rolled) Feb-14 deadline, and each snapshot graph is only applied to dates on/after its public
date. Two PIT guards in the loader make that exact: an **exact `13F-HR`** match (restated
amendments excluded) and a **`FILING_DATE <= public`** filter (tardy filers not yet public are
dropped). (`python -m marketgnn.coholding`; ticker→CUSIP in the committed, auditable,
check-digit-validated `data/cusip_map.csv`.)

**First, power — plant a lead-lag ALONG the real co-holding graph and recover it:**

| edges       | signal        | mean IC | HAC t | MDE₈₀ | FDR sig |
|-------------|---------------|---------|-------|-------|---------|
| coholding   | leadlag       | +0.080  | 12.02 | 0.018 | **yes** |
| coholding   | leadlag_resid | +0.080  | 12.02 | 0.018 | **yes** |
| rewire      | leadlag       | −0.006  | −1.59 | 0.010 | no      |

(The planted graph is now served on every synthetic date; before Round 4 the provider handed
those dates older snapshots than the one planted, which understated recovery at +0.027.)

The pipeline **recovers** a planted effect over *this* graph and the degree-preserving rewire
finds nothing — so, as everywhere in this repo, a null on the real data is *absent*, not
*undetectable*.

**Then real data (90 large-caps, 2014–2024, weekly):**

| edges       | signal        | mean IC | HAC t | p    | MDE₈₀ | FDR sig |
|-------------|---------------|---------|-------|------|-------|---------|
| coholding   | leadlag       | +0.012  | 1.34  | 0.18 | 0.026 | no      |
| coholding   | leadlag_resid | +0.011  | 1.52  | 0.13 | 0.021 | no      |
| rewire      | leadlag       | −0.000  | −0.17 | 0.87 | 0.008 | no      |

**Read — a *powered* null on the real economic link, which is the stronger result.** Even the
genuine co-holding graph the literature points to adds **no lead-lag return signal that
survives** on liquid large-caps: IC +0.012 with 80% power to detect ~0.026, not significant,
rewire-null clean, above the own-momentum control. It is directionally the *warmest* linkage
tested (+0.012 vs the sector/correlation proxies' +0.006 / −0.008 in Run 5) — consistent with a
real-but-tiny effect — but it does not clear the bar. This closes the "maybe the proxy graph
was hiding a real link" escape hatch: the real link is measured, powered, and still null here.
(On these mega/large-caps the co-holding graph is also very *central* — nearly every institution
holds AAPL/MSFT, so the biggest names neighbour everything; the Anton–Polk effect is documented
to be strongest in less-universally-held names, which this universe excludes by construction.)

## Run 9 — a LEARNED temporal graph model (GConvGRU)

The zero-parameter lead-lag signal (Runs 5, 8) is a *fixed* linear read of neighbours'
past returns. A fair objection: maybe the linkage signal is there but non-linear or
needs a longer memory, and only a *learned* temporal model would find it. So build one —
a **graph-conv spatial layer per date feeding a GRU over the date sequence** (GConvGRU,
Seo et al. 2018), the model whose absence the plan flagged. The A/B is the repo's usual
blindfold: `use_graph=False` swaps the real edges for self-loops, so architecture,
parameter count, GRU, head and loss are identical and only topology changes.
(`python -m marketgnn.models.temporal`.)

**First, power — recover the planted lead-lag (synthetic):**

| graph            | mean IC (OOS) | HAC t | p      |
|------------------|---------------|-------|--------|
| yes              | +0.067        | 3.91  | <0.001 |
| no (self-loops)  | −0.012        | −0.94 | 0.35   |

The learned model **recovers** the planted spillover *only when it can see the graph*;
blindfolded it finds nothing. So the model has the capacity and the graph is what
carries the signal — the A/B is doing real work.

**Then real data over the real 13F co-holding graph (90 large-caps, 2014–2024):**

| graph            | mean IC (OOS) | HAC t | p    |
|------------------|---------------|-------|------|
| yes (co-holding) | +0.005        | 0.36  | 0.72 |
| no (self-loops)  | +0.007        | 0.51  | 0.61 |

(Round 4 rerun on the corrected co-holding graph; was +0.006, t 0.44.)

**Read — the null survives a learned model that CAN see time.** Given the real economic
link *and* the capacity to exploit temporal structure, the GConvGRU's graph variant scores
+0.005 IC — if anything *below* its own graph-blindfolded twin (+0.007), and neither clears
significance (t < 1). So the earlier lead-lag nulls were **not a modelling limitation** — a
linear zero-parameter read and a learned spatiotemporal network reach the same answer on these
names. Same conclusion, one more escape hatch (\"you just needed a bigger model\") closed.

## Run 10 — graphs for RISK, not alpha: graph-structured covariance & the min-variance portfolio

Runs 1–9 asked whether the graph adds cross-sectional *return* signal (no). Covariance estimation
is a different problem where structural priors are *known* to help — that is why Ledoit–Wolf
shrinkage exists. So the honest question: does the graph help **risk** even though it doesn't help
**alpha**? Build a graph-structured covariance, form the **global minimum-variance portfolio**
(GMVP), and measure out-of-sample realized volatility. The 13F co-holding graph is the headline
structure (built from *holdings, not returns*, so regularizing a *return* covariance with it is a
genuine external prior). Two ways the graph enters: **A** a graph-informed shrinkage target
(off-graph pairs shrink toward zero), **B** a per-edge **graphical lasso** on the precision matrix.
Every graph estimator must beat a degree-preserving **rewire** of the same graph. Metrics: QLIKE
(the standard proper variance-forecast loss) and annualized GMVP realized vol, with a paired
HAC/block-bootstrap test vs Ledoit–Wolf. (`python -m marketgnn.risk`; 90 large-caps, 101 monthly
rebalances 2016–2024, 252-day window.)

| estimator | realized vol | QLIKE | vol vs LW | paired t vs LW | p |
|-----------|-------------|-------|-----------|----------------|---|
| sample | 16.5% | 2.81 | 1.11 | +6.06 | <0.001 |
| diagonal | 16.2% | 38.3 | 1.09 | +3.09 | 0.002 |
| **ledoit_wolf** | **14.9%** | **1.55** | 1.00 | — | — |
| masked (co-holding, cov-space) | 15.4% | 1.95 | 1.035 | **+2.48** | **0.015** |
| masked (correlation, cov-space) | 15.1% | 2.03 | 1.015 | +0.86 | 0.40 |
| glasso (co-holding, precision) | **14.7%** | 1.81 | **0.987** | −1.33 | 0.18 |
| rewire null (co-holding) | 15.4% | — | 1.035 | — | — |

**Read — no graph structure beats Ledoit–Wolf, and the covariance-space co-holding mask is
significantly worse.** Shrinkage genuinely helps — plain **sample** (16.5%, t +6.06) and **diagonal**
(16.2%, t +3.09) are significantly *worse* than LW. The precision-space **graphical lasso** (14.7%,
ratio 0.987, t −1.33, p 0.18) sits marginally under LW, not significantly. The covariance-space
**masked** estimators sit over it: the correlation mask insignificantly (t +0.86), the co-holding
mask **significantly** (15.4%, t +2.48, p 0.015) — and that mask is no better than its own
degree-preserving rewire (1.035 vs 1.035), so its topology carries nothing a random graph of the
same degrees doesn't. Glasso does beat the rewire (14.7% vs 15.4%), the one hint that topology
carries a little information, but its edge over LW is inside noise. Regime-conditioned, the edge
is ~uniform across high- and low-correlation periods (spread +0.001) — no crisis concentration.
*(Revised in Round 4: with the corrected CUSIP map and size-correct HAC p-values the co-holding
mask moved from "indistinguishable" (t +1.03) to significantly worse.)*

So the null extends from alpha to **risk**: on liquid large-caps a graph-structured covariance adds
no *significant* out-of-sample improvement over standard constant-correlation shrinkage (and the
naive covariance-space mask is a significant *deterioration*), whether the
graph enters as a shrinkage target or as precision-matrix sparsity. Bracketed as always by a
**positive control** (on a synthetic block market where the graph genuinely *is* the covariance
structure, the same masked estimator beats sample and the mean rewire — the harness has power) and
the **rewire null** (the real graph edges random topology), so the wash is a real absence, not a
broken test. *(Methodological note: the masked estimator's graph target is PSD-projected before
shrinking — a naive off-graph-zeroing target is indefinite at realistic correlations, which an
earlier draft's unconstrained GMVP turned into 8–12× leverage artifacts; the pre-merge review team
caught it. Glasso penalties are fixed a-priori, so "indistinguishable" doesn't lean on tuning.)*

## Run 11 — volatility spillover over the co-holding graph (DY-inspired)

The last untested channel: does a neighbour's volatility shock carry information about a
stock's *future* volatility beyond the stock's own vol history? Run 3's lesson makes the
control load-bearing (~90% of vol "predictability" is own persistence), and the design review
added two more layers: the signal is the neighbour **vol innovation** (σ20 − σ250 — a naive
neighbour-vol-*level* signal is structurally confounded by graph-clustered vol levels, spurious
IC +0.36 in simulation, and the rewire null is blind to it), residualized on **both** own σ20
and σ250. **Pre-registered identification limit:** heterogeneous dynamic factor-vol *exposure*
(sector/block vol regimes among co-held names) is observationally equivalent to transmission in
this design — simulation shows it alone can produce resid IC +0.10–0.22 at zero transmission —
so a positive is read as "incremental predictive information along the topology," never causal
spillover. (`python -m marketgnn.volspill`; h=20d, non-overlapping, n=125 dates pre-registered.)

**First, power (planted spatial-ARCH, γ=0.35, stationary):**

| edges | signal | mean IC | HAC t | MDE₈₀ | FDR sig |
|-------|--------|---------|-------|-------|---------|
| coholding | spill_resid | +0.126 | 5.67 | 0.066 | **yes** |
| rewire | spill_resid | +0.007 | 0.51 | 0.045 | no |
| (none) | own_vol | +0.203 | 6.87 | 0.085 | no |

The pipeline recovers the planted spillover in the residualized reading, the own-vol control
does not absorb it, and the rewire finds nothing. (The control-validation test separately
proves the two-regressor design kills the pure level confound: naive +0.36 → innovation −0.003.)

**Then real data (90 large-caps, 2014–2024, 125 non-overlapping dates):**

| edges | signal | mean IC | HAC t | p | MDE₈₀ | FDR sig |
|-------|--------|---------|-------|------|-------|---------|
| coholding | spill_raw | −0.038 | −1.12 | 0.29 | 0.100 | no |
| **coholding** | **spill_resid** | **+0.038** | **+3.05** | **0.005** | 0.036 | **yes** |
| rewire | spill_resid | +0.009 | +1.73 | 0.097 | 0.016 | no |
| (none) | own_vol | +0.510 | +25.2 | <0.001 | 0.054 | no |

(Round 4: corrected CUSIP map, size-correct HAC, rewire stats on the 3-seed average. The rewire
row is closer to the line than before — p 0.097 — which is worth watching: part of the
"topology" signal may be degree structure.)

**Read — the repo's first real-data positive graph row, reported with its pre-registered
epistemic ceiling.** After controlling own vol (short and long), neighbours' vol innovations
carry **FDR-significant incremental information** about a stock's forward volatility along the
real co-holding topology (+0.038, t 3.05, at the design's MDE of 0.036), and the
degree-preserving rewire is clean — so the information travels through *this* topology, not any
random graph of the same degree. What it does NOT establish: directed transmission. The
pre-registered confound simulation shows shared factor-vol exposure alone can generate resid IC
+0.10–0.22 — larger than the +0.038 observed — so the honest statement is: **co-holding topology
carries volatility-relevant information beyond own history (significant, rewire-clean); whether
that is transmission or shared factor-vol exposure is unidentifiable in this design** (as it is
in standard Diebold–Yilmaz connectedness without identification assumptions). Own persistence
remains overwhelmingly dominant (+0.510 vs +0.038) — the graph adds a sliver, not a regime
change. Return channels: still all null.

## Run 12 — backtest-overfitting hardening: PBO (CSCV) + deflated Sharpe

The repo's surviving positives had faced HAC t-stats and FDR but not the standard López-de-Prado
battery: does the reversal control survive **CSCV/PBO** over its natural configuration grid, and
a **deflated Sharpe** that accounts for search? Pre-registered: grid `lookback ∈ {1,3,5} ×
horizon ∈ {1,3,5}` (9 configs), each converted to a DAILY series via Jegadeesh–Titman
overlapping tranches (mixed-horizon step-sampling would put configs on incompatible axes);
quintile (q=0.2) long-short, gross; S=16 contiguous blocks with a 4-day boundary embargo, all
12,870 splits enumerated; PBO convention = strictly-below-median (noise ⇒ 4/9 ≈ 0.444; under the inclusive convention, which counts the median rank as overfit, noise ⇒ 5/9 ≈ 0.556 and this grid's PBO is 0.639 — same verdict);
DSR at N ∈ {9, 25, 100} with iid-T and HAC-T_eff variants. (`python -m marketgnn.overfit`.)

| item | value |
|------|-------|
| grid gross ann. Sharpe range | +0.16 … +0.52 (headline (1,1): +0.37) |
| **PBO** | **0.437** — indistinguishable from the noise value 0.444 |
| OOS-rank histogram | near-flat (0.07–0.20) |
| **PSR(0), headline config** | 0.88 iid / 0.91 HAC-T_eff |
| **DSR, N=9 (honest grid count)** | **0.74** iid / 0.77 T_eff |
| DSR, N=25 / N=100 (search bound; iid variants) | 0.69 / 0.62 |

**Read — the honest branch of the pre-registration fires: the reversal control does NOT
survive strategy-level hardening.** PBO = 0.437 is the noise value — selecting the best
in-sample configuration buys **nothing** out-of-sample. The headline config's gross annualized
Sharpe (+0.37) has PSR(0) = 0.88–0.91, short of 0.95 even before deflation, and DSR = 0.74 at
the honest N=9 (0.62 at N=100, bounding the repo's realized wider search). Two nuances reported
rather than hidden: (a) every config has a *positive* gross Sharpe — the PBO verdict is "no
config is reliably better than another," not "no effect anywhere"; (b) T_eff (3130) exceeds
T (2506) because daily reversal-book returns are *negatively* autocorrelated, so here the iid
variant is the conservative one — stated, since the spec assumed the opposite direction.

**Consequence for Run 6's framing (applied throughout):** the reversal result stands as a
**cross-sectional association** (per-date rank-IC +0.015, HAC t 3.4 — a valid harness positive
control) but is **demoted as a strategy**: even gross, its portfolio-level Sharpe does not
clear a deflated bar, and its configuration grid shows no selection robustness. "The one real
return signal" language is retired; the honest statement is "the one real cross-sectional
association — which does not validate as a tradable strategy even before costs." Run 6's
cost-fragility caveat (~0.9 bp breakeven) pointed this way; Run 12 makes it quantitative at
the strategy level. (Also corrected here: `costs.py` and Run 6 said "decile" while computing
q=0.2 **quintiles** — label fixed at the source.)

**Run 11's IC gets the same treatment and survives it:** `ic_psr` (PSR with the HAC-aware
effective sample size; N=1 — the config was pre-registered, nothing was searched) on the
co-holding spill_resid IC series = **0.9978** with T_eff = 100 of 125 (0.9946 / 85 before Round 4) (positive autocorrelation
properly shrinks the effective sample). Above 0.95; conclusion and identification-limit framing
unchanged. Reproduce with `python -m marketgnn.overfit --run11-ic`.

## Correction to Runs 13 to 15

**Found in December 2026, after all three runs were published.** `python -m marketgnn.search --phase
audit` reproduces every number here (`results/search.phase_audit.json`). It is post hoc and uses the
2014–2024 development window only. The 2025–26 holdout and the Run 14 and 15 samples were not scored
again, because they are spent.

**1. The statistic does not exclude own reversal.** The pre-registration said that plain own reversal
"cannot score", because next-day returns were first regressed on the stock's own past returns. But the
score is a *rank* correlation, and a linear regression of the target leaves rank dependence behind when
volatilities differ and reversal is not linear. With no peers at all, minus the stock's own return
scores +0.0089. `test_published_statistic_scores_own_reversal_and_partial_rank_ic_does_not` shows the
same on synthetic data with no peer effect. The corrected statistic removes the ranks of own returns
from both sides (a partial rank correlation).

**2. The "degree-preserving" control did not preserve degree.** It rewired an already symmetric graph as
if it were directed and then symmetrised it again, which adds edges: 26.2 random peers per stock against
14.7 real ones. The corrected control swaps undirected edges and keeps every stock's peer count exactly.

**3. No run left a gap between signal and return.** Both use the close of day t, so an error in that
close moves them in opposite directions.

| peer-relative 1-day reversal, correlation graph, 2,506 days | next day | after a one-day gap |
|---|---|---|
| published statistic: own reversal, **no peers** | +0.0089 (t 3.96) | +0.0022 (1.09) |
| published statistic: real peers | +0.0142 (5.85) | +0.0023 (1.02) |
| partial rank IC: real peers | **+0.0118 (3.52)** | **+0.0001 (0.02)** |
| partial rank IC: random peers, degree kept | +0.0002 (0.18) | −0.0013 (−0.95) |
| partial rank IC: real − random | +0.0116 (3.17) | +0.0013 (0.37) |

**Withdrawn**

- "Peer-relative reversal beyond own reversal, confirmed in a holdout and two replications." The three
  results are what the code printed, but the statistic does not measure that.
- "It is not a graph effect" and "the graph-specific question is closed". With the corrected statistic,
  random peers score nothing on the development data and real peers do. Runs 14 and 15 cannot settle
  this, because they used the flawed statistic and control.

**What can be said.** On development data there is a next-day association specific to real peers. It is
gone after one day. Bid-ask bounce and stale closes both predict that pattern, and so does a genuine
reversal that finishes within a day; these data cannot separate them. It is not evidence of a usable
signal. Settling it needs new dates, the corrected statistic and a gap, fixed in advance.

## Run 13 — pre-registered daily search with a true holdout (2025–2026)

> **Read with the [correction](#correction-to-runs-13-to-15).** The statistic and the control used here are flawed. The text below is kept as published, except where marked.

Every earlier run used 2014–2024 and found no return signal from the graph at weekly frequency.
Run 13 asks whether one exists at **daily** frequency, where lead-lag and reversal live, without
turning the search into a specification hunt. The design, search space (N = 11), statistic and
selection rule were committed in `docs/prereg-signal-search.md` **before** any number was computed;
the finalists were committed before any post-2024 price was fetched; the holdout was evaluated
once. (`python -m marketgnn.search --phase dev|holdout`; target = next-day beta-residual return;
statistic = rank-IC **beyond the stock's own [r1, r5]**; fixed-b HAC p; BH-FDR.)

**Development, 2014–2024 (2,506 days), all 11 candidates:**

| candidate | graph | incr. IC | HAC t | q | rewire IC | real − rewire (t) |
|-----------|-------|---------|-------|---|-----------|-------------------|
| C1 peer-relative 1d reversal | correlation | +0.0142 | 5.85 | <0.001 | +0.0087 | +0.0055 (2.99) |
| C1 | co-holding | +0.0109 | 5.01 | <0.001 | +0.0086 | +0.0023 (1.92) |
| C1 | sector | +0.0108 | 4.15 | <0.001 | +0.0094 | +0.0013 (0.62) |
| C2 peer-relative 5d reversal | correlation | +0.0115 | 4.98 | <0.001 | +0.0083 | +0.0032 (1.87) |
| C2 | co-holding | +0.0099 | 4.47 | <0.001 | +0.0084 | +0.0014 (1.22) |
| C2 | sector | +0.0100 | 4.20 | <0.001 | +0.0086 | +0.0013 (0.63) |
| C3 daily lead-lag | correlation | +0.0077 | 2.37 | 0.03 | +0.0006 | +0.0071 (2.02) |
| C3 | co-holding | +0.0055 | 1.86 | 0.09 | −0.0006 | +0.0061 (1.87) |
| C3 | sector | +0.0022 | 0.65 | 0.52 | +0.0014 | +0.0008 (0.21) |
| GNN − MLP (paired) | correlation | −0.0033 | −0.99 | 0.37 | — | — |
| GNN − MLP (paired) | co-holding | −0.0038 | −1.58 | 0.14 | — | — |

**Read (development).** The learned GNN again adds nothing over its matched MLP — now at daily
frequency too, and slightly *negative*. The peer-relative reversals look strong, but their
**rewire controls are strong as well**: subtracting the mean of *random* peers already beats a
linear correction for own reversal, because the rank-IC rewards nonlinear own-reversal and
market adjustment. The graph-specific part is the real-minus-rewire column, largest on the
correlation graph. This was recorded as deviation D1 (a graph-specific paired test, added before
the holdout was fetched), with the warning that holdout power for it was only ~25%.

**Holdout, 2025-01-02 … 2026-12-16 (491 days), the three frozen finalists, evaluated once:**

| finalist | incr. IC (dev) | HAC t | q | real − rewire | t | q | verdict |
|----------|---------------|-------|---|---------------|---|---|---------|
| **C1 correlation** | **+0.0132** (+0.0142) | **2.78** | **0.019** | +0.0079 | 2.17 | 0.097 | **replicates**; graph-specific part not significant after BH |
| C1 co-holding | +0.0086 (+0.0109) | 2.12 | 0.056 | +0.0028 | 1.11 | 0.40 | no |
| C2 correlation | +0.0050 (+0.0115) | 0.99 | 0.32 | −0.0011 | −0.33 | 0.74 | no |

**Read (holdout).** The pre-registered primary test **replicates for one finalist**: reversal of a
stock's move *relative to its correlation-graph peers* adds +0.013 rank-IC beyond the stock's own
returns, in two years the study had never seen, at almost exactly its development size. That is
the repo's first out-of-sample-confirmed return signal that involves a graph. Two qualifications
keep it small:

1. **How much of it is the graph is not established.** The graph-specific part (real minus random
   peers) is positive in both periods and *larger* in the holdout (+0.0079, t 2.17, p 0.03), but
   it misses the pre-declared BH bar (q 0.097). Much of the effect is "reversal relative to *some*
   peer average", which random peers also deliver.
2. **It is not a trading result.** Plain own reversal, which the raw signal still contains, *lost*
   money in 2025–26 (IC −0.006). (Turnover, breakeven and Sharpe figures that stood here came from a
   script that was never committed. They have been removed because nobody can reproduce them.)

Search accounting: 11 candidates, all reported; 3 finalists; 1 holdout look. The holdout used
the Dec-2023 co-holding snapshot (conservative; newer 13F data was not fetched).

## Run 14 — pre-registered cross-sectional replication on 195 unseen stocks (null)

> **Read with the [correction](#correction-to-runs-13-to-15).** The statistic and the control used here are flawed. The text below is kept as published, except where marked.

Run 13 left one open question: is the replicated peer-relative reversal a *graph* effect, or
just "reversal relative to any peer average"? Its graph-specific margin (real minus degree-
preserving random peers) was positive in development (+0.0055, t 2.99) and holdout (+0.0079,
t 2.17) but missed the corrected bar. With the 2025–26 holdout spent, the only unspent data is
**other stocks**. `docs/prereg-replication.md` fixed a disjoint 202-name S&P 500 universe,
the eligibility rule, the graph (unchanged), the statistic and a two-hypothesis family before
any of their prices were fetched; `python -m marketgnn.replicate` ran once (195 names eligible,
2015-01 … 2026-12, 2,999 days).

| signal | graph-specific margin | HAC t | q | 2014–24 | 2025–26 | incremental IC vs 0 (t) |
|--------|----------------------|-------|---|---------|---------|-------------------------|
| **C1** peer-relative 1d reversal | **+0.0026** | 1.67 | 0.198 | +0.0022 | +0.0051 | +0.0052 (3.15) |
| **C3** daily lead-lag | +0.0017 | 0.59 | 0.555 | −0.0004 | +0.0121 | +0.0007 (0.27) |
| C2 (not in family) | −0.0009 | −0.54 | — | +0.0005 | −0.0076 | +0.0007 (0.44) |

**Read.** The pre-registered graph-specific test is **null for both hypotheses**. Expected t at
development effect size was ≈4.5, so this is informative: the graph margin on unseen stocks is
about half its development size at most. What does transfer is the non-graph part:
peer-relative reversal again adds to own reversal (+0.0052, t 3.15, not in the decision family),
and about half of that is delivered by randomly rewired peers too.

**Where the graph question now stands.** Across three samples (Run 14 has different stocks but shares its dates with Run 13) the C1 graph margin is
+0.0055, +0.0079, +0.0026 — always positive, never decisively. The defensible statement is: a
correlation graph may add a sliver (≲ 0.003 IC) over random peers to daily peer-relative
reversal, below this design's resolution; it does not add anything a learned GNN could exploit
(GNN − MLP ≤ 0 in every run). I wrote here
that I was stopping the search on purpose, to avoid optional stopping. Run 15 was then pre-registered
minutes later, with a stricter bar (α = 0.01) for that reason.

## Run 15 — pre-registered, high-power replication on 696 mid/small caps (null)

> **Read with the [correction](#correction-to-runs-13-to-15).** The statistic and the control used here are flawed. The text below is kept as published, except where marked.

Run 14's standard error (~0.0016) could not resolve a ~0.003 graph margin, so with extra data
allowed, `docs/prereg-run15.md` fixed (before any price was fetched) the current S&P 400 + 600
minus every earlier name (980 listed, 696 eligible), the identical graph/statistic, a single
hypothesis and a **stricter α = 0.01** because this was the third attempt at the same question.

| signal | graph-specific margin | HAC t | p | 2014–24 | 2025–26 | incremental IC vs 0 (t) |
|--------|----------------------|-------|---|---------|---------|-------------------------|
| **C1** peer-relative 1d reversal | **−0.0008** | −0.73 | 0.47 | −0.0009 | −0.0002 | **+0.0038 (2.45)** |
| C3 daily lead-lag | −0.0018 | −0.83 | 0.41 | −0.0025 | +0.0014 | −0.0010 (−0.45) |
| C2 peer-relative 5d reversal | −0.0017 | −1.72 | 0.09 | −0.0008 | −0.0063 | +0.0018 (1.26) |

**Read.** Decisive null: the 95% interval for the C1 graph margin is ≈ [−0.003, +0.0014], excluding
the development (+0.0055) and holdout (+0.0079) estimates. (Earlier versions of this file
called the Run 13 margin "in-sample optimism". One of its two estimates was the holdout, on a different
universe, so that was not a fair description.)

## Summary of Runs 1 to 12 (weekly)

The contemporaneous graph is a **red herring** (Runs 1-2: frozen ≈ dynamic ≈ none; GNN ≈ MLP).
The lead-lag channel — the only one that *should* carry return signal — is a **powered null on
liquid large-caps**, whether the edges are the correlation/industry proxy (Run 5) or a **real
economic link (13F institutional co-holding, Run 8)** — both validated by a planted-signal
recovery over that exact graph, so the null is absence, not blindness. The vol "predictability"
is ~90% persistence (Run 3), and inclusion-timing correction shrinks the already-null return IC
(Run 4).

A **learned spatiotemporal model** (GConvGRU, Run 9) — given the real link *and* the
capacity to use time — reaches the same null (graph +0.005 vs no-graph +0.007, both n.s.),
after recovering a planted effect (+0.067, t 3.9); so the null is not a modelling limitation.

The null even extends to **risk** (Run 10): a graph-structured covariance feeding a minimum-variance
portfolio adds no *significant* out-of-sample vol reduction over Ledoit–Wolf — no graph estimator beats Ledoit–Wolf: the precision-space **graphical lasso** (0.987× LW's vol, t −1.33) is indistinguishable from it, and the covariance-space co-holding mask is significantly *worse* (1.035×, t +2.48, p 0.015) and no better than its own rewire; plain
sample/diagonal are significantly worse. Glasso edges the rewire but not LW — bracketed by a block-structure positive
control that proves the harness has power.

The one channel that *does* light up is **volatility information** (Run 11): neighbours' vol
innovations carry FDR-significant incremental information about own forward vol along the real
co-holding topology (+0.038, t 3.05, rewire-clean) — but the pre-registered identification limit
applies: shared factor-vol exposure alone can generate more than that in simulation, so it is
"information along the topology," not demonstrated transmission. Own persistence still dominates
(+0.510). Return channels: all null.

The **pre-registered primary endpoint (H1)** is tested directly, not eyeballed: the *paired*
per-date IC-difference series (GNN minus MLP on the same dates/universe) with a HAC t and
block-bootstrap CI (`train.primary_endpoint`). It isolates the incremental value of *message-
passing* over an already-graph-informed MLP (both consume the neighbour-return feature).
Synthetic: ΔIC +0.005, t 0.33, p 0.75. **Real data (Round 4): ΔIC +0.0105, t 1.09, p 0.28, CI
[−0.008, +0.029], MDE 0.030** — no GNN-over-MLP gap. Honest power note: the MDE sits *above* a
plausible message-passing edge (~0.005–0.02), so H1 is **underpowered for a small edge** — it is
consistent with, but does not rule out, one. The broader "graph adds return
signal" question is carried by the zero-parameter lead-lag test (Runs 5/8) and its planted-signal
power, not by H1.

**The real-data positive control (Run 6), post-hardening (Run 12):** the same harness finds
**short-term (1-day) reversal significant as a cross-sectional association** (IC +0.015, HAC
t 3.4, p<0.001, FDR-sig) — a genuine non-null and a valid harness-can-find-things control. But
Run 12's López-de-Prado battery **demotes it as a strategy**: its config grid's PBO (0.437) is
indistinguishable from noise, and the gross portfolio Sharpe fails a deflated bar (DSR 0.74 at
N=9). It is also *survivorship-exposed* (a positive claim on current membership). So the nulls
above are **real absences bracketed by positive controls** on real data (an IC-level
association) and synthetic data (planted recoveries) — not a pipeline that can't find anything —
while the repo claims **no validated tradable return strategy anywhere, even gross**.

Net: **the graph adds no cross-sectional return signal that survives leak-free, powered,
control-checked evaluation; the return signal that IS present (short-horizon reversal) is
non-graph and cost-fragile — and here is the harness that tells real effects apart from the
survivorship / overlap / over-smoothing artifacts that make graph "alpha" look real.**
