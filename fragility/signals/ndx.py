"""Layer 1 -- NDX index-structural regime mechanics.

Not generic equity risk. Each signal below is something that exists *because of
how the index is built and traded*, and would not appear in a broad-market risk
model: concentration against a published rebalance trigger, mechanical flow from
levered ETF hedging, and the divergence between the AI cohort and the rest of the
index that cap-weighting hides.
"""

from __future__ import annotations

from ..normalize import band, level_and_roc, pct_rank, roc, zscore_logistic
from ..registry import Layer, Registry, Signal

# --------------------------------------------------------------------------
# Nasdaq-100 methodology parameters.
#
# UNVERIFIED IN THIS BUILD. The special-rebalance construction commonly cited is
# a 4.5% individual cap and a 48% aggregate cap on the combined weight of members
# individually above 4.5%. Precedent special rebalances: 1998, 2011, July 2023.
# These figures are recalled, not verified against a current methodology
# document, and Nasdaq has revised the rules more than once. Any distance-to-
# trigger computed from them is therefore INFERRED at best.
#
# Resolve before use: Nasdaq-100 Index Methodology, current version, section on
# special rebalance / weight distribution. Wire the verified numbers here and
# flip ``VERIFIED`` to True; ``distance_to_special_rebalance`` refuses to
# contribute while it is False.
# --------------------------------------------------------------------------
INDIVIDUAL_CAP = 4.5      # percent -- UNVERIFIED
AGGREGATE_CAP = 48.0      # percent -- UNVERIFIED
VERIFIED = False


def register(reg: Registry) -> Registry:
    reg.register(Signal(
        signal_id="ndx.concentration_aggregate_weight",
        layer=Layer.NDX_REGIME,
        description=(
            "Aggregate index weight of the AI-linked cohort. Level and trend both "
            "matter: a high plateau is a different state from a still-climbing share, "
            "because the climb is itself the passive bid that reverses on outflow."
        ),
        series_ids=("ndx.ai_cohort_weight_pct",),
        normalizer=level_and_roc(level_weight=0.6, horizon_days=90),
        lead_time_days=90,
        falsifier=(
            "Cohort weight rises through prior highs while sleeve drawdown risk does "
            "NOT rise -- i.e. a concentration episode resolves upward with no "
            "elevated realised sleeve volatility. Two such resolutions kill the signal."
        ),
        prior_weight=1.0,
    ))

    reg.register(Signal(
        signal_id="ndx.distance_to_special_rebalance",
        layer=Layer.NDX_REGIME,
        description=(
            "Distance from the special-rebalance trigger under current Nasdaq "
            "methodology. A forced rebalance is a mechanical supply event concentrated "
            "in exactly the book's names -- the sleeve is sold by construction, not by "
            "sentiment. Maps 0 (far) to 1 (at the trigger)."
        ),
        # Series must be supplied pre-computed as 'percentage points of aggregate
        # weight remaining before the trigger binds', so the methodology version
        # lives with the data vendor, not in this file.
        series_ids=("ndx.pp_to_rebalance_trigger",),
        normalizer=band(lo=8.0, hi=0.0),   # 8pp away -> 0.0, at trigger -> 1.0
        lead_time_days=60,
        falsifier=(
            "A special rebalance occurs and sleeve drawdown over the following 20 "
            "sessions is within one standard deviation of an ordinary week. That "
            "would show the mechanical supply is pre-arbitraged and the signal is dead."
        ),
        prior_weight=1.2 if VERIFIED else 0.0,   # contributes nothing until verified
    ))

    reg.register(Signal(
        signal_id="ndx.levered_etf_rebalance_notional",
        layer=Layer.NDX_REGIME,
        description=(
            "End-of-day rebalance notional of levered and single-stock levered ETFs as "
            "a percent of ADV in NVDA/AVGO/MU/MRVL. Levered funds must trade in the "
            "direction of the move to maintain constant exposure, so this is a gap-risk "
            "amplifier that scales with the square of the move -- it converts a normal "
            "down day into a disorderly one."
        ),
        series_ids=(
            "etf.levered_rebal_notional_pct_adv.nvda",
            "etf.levered_rebal_notional_pct_adv.avgo",
            "etf.levered_rebal_notional_pct_adv.mu",
            "etf.levered_rebal_notional_pct_adv.mrvl",
        ),
        normalizer=pct_rank(lookback=500),
        lead_time_days=30,
        falsifier=(
            "A day in the top decile of rebalance notional / ADV that shows *below* "
            "median close-to-close range in the underlying. Repeated, that falsifies "
            "the amplification mechanism."
        ),
        # Max rather than mean: amplification is a bottleneck property. One name
        # with extreme levered overhang dominates the sleeve's gap risk; averaging
        # across four names would wash it out.
        combine=max,
        prior_weight=1.1,
    ))

    reg.register(Signal(
        signal_id="ndx.breadth_divergence",
        layer=Layer.NDX_REGIME,
        description=(
            "Equal-weight vs cap-weight NDX ratio, percent of members above 200dma, and "
            "advance-decline of the non-AI half. The highest-information index signal: "
            "cap-weighting lets the AI cohort mask deterioration in the other half, so "
            "the divergence leads the index-level break."
        ),
        series_ids=(
            "ndx.ew_cw_ratio",
            "ndx.pct_above_200dma",
            "ndx.ad_line_non_ai",
        ),
        normalizer=level_and_roc(level_weight=0.35, horizon_days=60),
        lead_time_days=120,
        falsifier=(
            "Breadth divergence in the top quintile persists 180+ days with no sleeve "
            "drawdown exceeding 10%. Divergence that never resolves is a regime feature, "
            "not a warning, and the signal should be retired."
        ),
        prior_weight=1.3,
    ))

    reg.register(Signal(
        signal_id="ndx.implied_correlation_dispersion",
        layer=Layer.NDX_REGIME,
        description=(
            "Implied correlation (COR3M/COR1M or reconstructed from index vs constituent "
            "vols) against realised dispersion. Low implied correlation with high "
            "dispersion is the pre-break configuration: the index looks calm because "
            "single-name moves are offsetting, and that offsetting is exactly what stops "
            "working when the shock is common to the cohort."
        ),
        series_ids=("cboe.cor3m", "cboe.cor1m", "ndx.realised_dispersion"),
        normalizer=zscore_logistic(lookback=750),
        lead_time_days=45,
        falsifier=(
            "Implied correlation in its bottom decile with dispersion in its top decile, "
            "sustained 90 days, followed by no sleeve drawdown >8%. Three occurrences "
            "kill it."
        ),
        prior_weight=1.2,
    ))

    reg.register(Signal(
        signal_id="ndx.dealer_gamma_skew",
        layer=Layer.NDX_REGIME,
        description=(
            "NDX/QQQ dealer gamma profile and skew term structure. Short-gamma dealer "
            "positioning removes the mechanical dip-buying that suppresses realised vol; "
            "an inverting skew term structure prices the near-dated tail above the "
            "long-dated one, which is the market paying up for immediacy."
        ),
        series_ids=("ndx.dealer_gamma_notional", "ndx.skew_term_slope"),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=30),
        lead_time_days=21,
        falsifier=(
            "Skew term structure inverts with dealers short gamma and realised vol over "
            "the next 21 sessions comes in below its trailing median. Repeated twice, "
            "the positioning read carries no information."
        ),
        prior_weight=0.9,
    ))

    return reg
