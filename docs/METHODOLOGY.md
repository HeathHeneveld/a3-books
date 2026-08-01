# Fragility-state estimator — methodology and status

## What this is

A runnable, tested implementation of the estimator: PIT data contract, 25 signals
across 5 layers with falsifiers and lead times, sleeve construction, the beta
cascade, the two novel indices, the costed action ladder, and the backtest
harness (purged k-fold with embargo, walk-forward, deflated Sharpe, White's
Reality Check, dollar-cost operating-point frontier).

## What this is not

**It does not contain a fragility number, and it will not produce one until real
point-in-time data is wired.**

No market data was reachable from the environment this was built in: Yahoo
returned 429, Stooq served a JavaScript proof-of-work wall, FRED required a key.
The author's training data ends May 2026 and this was built on 2026-08-01, so
recalled figures are both stale by a quarter and — more disqualifying — **not
point-in-time**, which the specification forbids outright.

A 0–1 state decomposed by layer, computed from recalled inputs, would be
indistinguishable in presentation from the real thing and untradeable in
substance. For a concentrated book with a levered option leg, that is the worst
available failure mode: worse than no answer, because it invites action. So the
coverage gate in `fragility/aggregate.py` suppresses the point estimate and emits
only the interval `[0, 1]` — which is the honest statement of what is currently
known.

Run `python -m fragility status` to see it refuse.

## The three tracked objects

| Object | Role | Where |
|---|---|---|
| NDX | Hedging instrument. Index-structural regime only. | `signals/ndx.py` |
| AI-infra sleeve | The actual exposure. What the signal must predict. | `sleeve.py` |
| The book | The loss function. MRVL, COHR, MU Dec-27 $45/$60 calls. | `book.py` |

They are never conflated. Thresholds are priced in **book dollars** via
`ladder.py` and `backtest/stats.cost_frontier`, never in index percent.

### Sleeve construction — two decisions that carry the result

**Buyers are excluded.** MSFT/GOOGL/AMZN/META/ORCL are the demand side and are
also roughly a third of NDX. Including them drags the sleeve toward NDX and
mechanically pushes sleeve/NDX beta toward 1 — destroying the divergence the
model exists to detect. They are tracked separately as an explanatory variable.

**Cap weights are haircut by AI revenue share.** AVGO, TSM and CSCO are AI-infra
suppliers, but AI is a fraction of each. Full-cap weighting would produce a
mega-cap index with an AI label. The haircut is itself a PIT estimate, tagged
`INFERRED`, and must be re-estimated quarterly rather than set once.

### The beta cascade

`book.estimate_beta_cascade` estimates sleeve/NDX and book/sleeve **per episode**,
not pooled — correlations rise and dispersion collapses in exactly the episodes
the book cares about, so a full-sample beta is the wrong number for sizing a
hedge. `BetaCascade.exceeds_prior(1.5)` tests the brief's >1.5x priors at two
standard errors rather than assuming them.

The mechanism behind book beta > sleeve beta is the option leg's **elasticity**,
not its delta. A Dec-2027 $45 call on a stock well above $45 has delta near 1.0,
which reads as stock-equivalent; its elasticity `delta × S / V` is materially
above 1 because the option costs less than the stock. Two consequences, both
tested in `test_core.py`:

- Elasticity **rises as spot falls** toward the strike. Leverage increases exactly
  when it hurts, so a beta estimated in calm conditions understates the drawdown
  beta.
- Therefore `stress()` does a **full revaluation**, not a `beta × move`
  approximation. A linear approximation of a convex position is wrong in the tail,
  which is the only region that matters here.

## Aggregation

Layer scores combine in logit space with a **concordance** term:

```
F = σ( Σ wᵢ·logit(sᵢ) / Σwᵢ  +  λ·(2·frac_elevated − 1)·mean|logit(sᵢ)| )
```

The concordance term encodes the same insight as the bottleneck-relief diffusion
index, one level up: five layers each mildly elevated is a worse state than one
layer extreme and the rest calm, because the layers are near-independent by
construction and simultaneous elevation has no common cause but the cycle. A
weighted mean cannot express that. When all layers sit at 0.5 the term vanishes
and `F = 0.5` for any λ.

**λ is currently 0** — unfitted. It must be fitted on the analog set, and the
model says so in its own output rather than letting an unfitted parameter pass
silently.

Layer priors: financing 0.30, novel 0.25, physical 0.20, memory 0.15, NDX regime
0.10. Financing is highest because capex cycles die at the funding layer — in
telecom 1999–2001, shale 2014–16 and China solar 2011/2018, end demand was still
growing when the equity broke.

**Missing data is never neutral.** A signal with no observations is excluded and
attributed to a named feed. Below the coverage gate no point estimate is emitted
at all. A model reporting 0.5 because it knows nothing is indistinguishable from
one reporting 0.5 because it looked and found balance — and those two states
justify opposite actions.

## Backtest protocol

- **No episode dates are hard-coded.** `backtest/episodes.derive_episodes`
  computes peak, trough and drawdown from a price series. Recalled dates are
  routinely off by weeks, and a two-week error in a peak date silently destroys
  any claim about what a signal printed "30/60/90 days prior". Every entry in
  `NDX_EPISODES` is flagged `verified=False`, and a test enforces it.
- **Train on analogs, test on NDX.** `assert_no_ndx_in_training` enforces this
  mechanically. n on NDX alone is ~5; fitting there yields a model that scores
  beautifully in sample and carries no information out of it.
- **Embargo is sized to the claimed lead time**, not a convenient constant —
  `Registry.max_lead_time()`, currently **270 days**. A signal claiming a 270-day
  lead is tested against a 270-day embargo, which is expensive in usable sample.
  That expense is the honest price of the claim.
- **Deflated Sharpe and White's Reality Check** on any performance claim, with
  `n_trials` counted as every variant examined during development. Under-reporting
  `n_trials` is the easiest way to make a dead strategy look alive.
- **Operating points are costed in dollars**, because a false positive pays ladder
  drag while a false negative eats a drawdown amplified through two beta stages
  and the option leg. That asymmetry selects the threshold — not an F-score.

## Ladder economics — one finding that does not need data

Rung 1 (MU calls → call spreads) is costed by
`ladder.cost_call_spread_conversion` as expected forgone upside net of premium
received, under a **real-world drift**. This matters more than it looks:

> Under the risk-neutral measure a call spread is self-financing **by
> construction** and every rung prices at exactly zero. That is the error that
> makes option overlays look free. The rung's cost *is* the holder's upside view.

With placeholder inputs (spot 100, vol 45%, Dec-27, short strike 140) the
selftest shows:

| Assumed drift | Rung 1 cost |
|---|---|
| 0% | 0.0 bps/yr |
| 8% | 33.4 bps/yr |
| 15% | 72.1 bps/yr |

**The 40bps budget for rung 1 is therefore not a property of the structure — it is
a constraint on the drift assumption.** It holds if you expect MU to compound
below roughly 9–10%/yr, and breaks above that. If the thesis for holding
near-1x-delta Dec-27 calls is a view materially above that drift, rung 1 is
already mis-specified at the stated budget, and the fix is a higher short strike
or a wider band — not a different cost estimate. Re-run with verified spot, the
real skew at the short strike, and your own drift:

```
python -m fragility ladder --spot <S> --vol <v> --short-vol <v2> \
  --short-strike <K> --asof <date> --contracts-45 <n> --contracts-60 <n> \
  --nav <usd> --drift <d>
```

The command has no defaults for prices or vols. A default spot is a fabricated
spot.

## NOT DELIVERED — and why

Stated plainly, because these are the sections the brief said would be read most
closely.

1. **Current fragility state.** No PIT data. Gate suppresses it.
2. **Backtest across 2005–present episodes**, with peak/trough dates, NDX and
   sleeve drawdowns, and what the signal printed 30/60/90 days prior. Requires
   PIT prices for ~40 sleeve constituents plus the full signal set. The harness is
   built and tested; it has nothing to run on.
3. **Trailing-12-month threshold crossings, individually adjudicated.** This
   needs a PIT history of the state itself, which requires (2). It is also the
   period most affected by the knowledge cutoff.
4. **Verified NDX methodology thresholds.** The 4.5%/48% construction is recalled,
   not verified. `signals/ndx.py` carries `VERIFIED = False`, and the
   distance-to-trigger signal is registered at **weight 0.0** — it contributes
   nothing until someone checks the current methodology document and flips it.
   This is the one place where a plausible-looking number would have been easiest
   to slip in.
5. **Fitted mechanism weights and λ.** Requires the analog training set. Priors
   are stated as priors and labelled unfitted in the output.
6. **MU hazard model estimates.** Specification and honest-confidence statement
   are in `signals/memory.py`; the fit needs data. Note the effective sample is
   **5 regime transitions**, not thousands of daily rows — daily observations
   inside one episode are nearly perfectly autocorrelated. Any reported in-sample
   discrimination from such a fit is meaningless, so the specification caps the
   final model at two covariates and requires leave-one-episode-out CV with a
   bootstrap interval that will very likely include 0.5.
7. **Total ladder drag vs the 150bps rule.** Needs the backtested distribution of
   the state across rungs. A ladder that looks cheap because the modeller assumed
   the top rung is rare has assumed away the only thing determining its cost.

## Suggested wire-up order

Ordered by information per unit of effort, not by layer.

1. **Prices** for sleeve constituents + NDX. Unlocks sleeve construction, episode
   derivation, and the beta cascade — i.e. items (2) and (3) above.
2. **Financing layer.** Highest prior weight, and mostly `low`/`medium` PIT risk:
   ORCL OAS/CDS, neocloud HY, DC ABS spreads and issuance velocity are all
   obtainable and unrevised.
3. **ERCOT and PJM queues.** Genuinely point-in-time, publicly dated, free — the
   cleanest series in the model.
4. **Memory physical market.** DRAM/NAND contract vs spot weekly; archive each
   print on receipt.
5. **The hand-assembled high-risk series** (CFI arcs, relief tells). Build these
   **forward from today**, archiving vintages, rather than reconstructing them
   backwards. Reconstruction from current sources is precisely how a backtest on
   `high` PIT-risk data ends up overstating performance.

66 series, 25 signals: **11 low, 35 medium, 20 high** PIT risk. That distribution
is the honest headline — most of the variant perception lives in the high-risk
series, which is where it is easiest to fool yourself.

## Falsifiers and kill criteria

Per-signal falsifiers and the seven model-level kill criteria are in
[`FALSIFIERS.md`](FALSIFIERS.md), generated from the registry so they cannot drift
from the code. A signal cannot be registered without a falsifier — `Registry.register`
raises. A signal whose falsifier fires is retired, not re-tuned; re-tuning after a
falsifier fires is how a model becomes unfalsifiable.
