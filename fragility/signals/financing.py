"""Financing layer -- highest prior weight.

The encoded prior: **capex cycles die at the funding layer.** Telecom/fiber
1999-2001, shale 2014-16, China solar 2011 and 2018, dry bulk 2008 -- in each,
end demand was still growing when the equity broke, and what turned first was the
cost and availability of external capital to the builders.

Second encoded prior: **when credit and equity disagree about AI-infra, credit is
right.** :func:`credit_equity_divergence_score` implements this asymmetrically --
credit stress with equity strength scores as fragile; equity weakness with calm
credit is discounted, not treated as symmetric information.

The measure that matters is not the level of capex. It is the *externally-funded
gap*: capex minus operating cash flow. A hyperscaler funding a build from
operating cash can continue through a risk-off episode; one funding it from the
bond market, ABS, SPVs and vendor paper cannot.
"""

from __future__ import annotations

from ..normalize import level_and_roc, pct_rank, zscore_logistic
from ..registry import Layer, Registry, Signal

HYPERSCALERS = ("MSFT", "GOOGL", "AMZN", "META", "ORCL")
NEOCLOUDS = ("CRWV", "NBIS", "IREN")


def credit_equity_divergence_score(credit_stress: float, equity_strength: float) -> float:
    """Asymmetric combination of a credit-stress and an equity-strength reading.

    Both inputs are [0,1]. The asymmetry is the point: credit widening while
    equity holds up is the informative configuration and is scored near the
    credit reading; equity selling off while credit is calm is scored well below
    the equity reading, because equity routinely produces false positives that
    credit does not confirm.
    """
    credit_stress = min(1.0, max(0.0, credit_stress))
    equity_strength = min(1.0, max(0.0, equity_strength))
    # Divergence in the informative direction: credit stressed, equity complacent.
    informative = credit_stress * equity_strength
    # Divergence in the uninformative direction gets a heavy haircut.
    uninformative = (1.0 - credit_stress) * (1.0 - equity_strength) * 0.25
    return min(1.0, credit_stress * 0.6 + informative * 0.4 + uninformative)


def register(reg: Registry) -> Registry:
    reg.register(Signal(
        signal_id="fin.external_funding_gap",
        layer=Layer.FINANCING,
        description=(
            "Hyperscaler capex minus operating cash flow, per name and aggregate. The "
            "externally-funded gap is the fragility measure; the capex level is not. A "
            "build funded from operating cash survives a funding-market close, a build "
            "funded from the capital markets does not."
        ),
        series_ids=tuple(f"fin.capex_minus_ocf.{t.lower()}" for t in HYPERSCALERS)
        + ("fin.capex_minus_ocf.aggregate",),
        normalizer=level_and_roc(level_weight=0.45, horizon_days=180),
        lead_time_days=180,
        falsifier=(
            "Aggregate external funding gap exceeds its prior peak for four consecutive "
            "quarters with AI-linked credit spreads at or below their trailing median. "
            "The gap would be being absorbed without stress and is not a constraint."
        ),
        prior_weight=1.6,
    ))

    reg.register(Signal(
        signal_id="fin.ai_issuer_credit_spreads",
        layer=Layer.FINANCING,
        description=(
            "ORCL bond spreads and CDS, plus new-issue concession on AI-linked issuers. "
            "New-issue concession is the cleaner read: it is the price of *incremental* "
            "capital, whereas secondary spreads can be pinned by index buying."
        ),
        series_ids=(
            "fin.orcl_cds_5y",
            "fin.orcl_oas",
            "fin.ai_issuer_new_issue_concession_bp",
        ),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=90),
        lead_time_days=90,
        falsifier=(
            "AI-issuer new-issue concession widens beyond its 90th percentile and "
            "AI-infra equities outperform the index over the following 60 sessions. Twice "
            "over, the credit-leads-equity prior is falsified for this cycle."
        ),
        prior_weight=1.5,
    ))

    reg.register(Signal(
        signal_id="fin.neocloud_funding_stress",
        layer=Layer.FINANCING,
        description=(
            "CoreWeave and neocloud HY bonds, converts, and GPU-backed loan advance "
            "rates. Advance rates are the sharpest input: the lender's haircut on GPU "
            "collateral is a direct, continuously-updated mark on expected residual value "
            "of the hardware, which is the load-bearing assumption of the entire build."
        ),
        series_ids=(
            "fin.neocloud_hy_oas",
            "fin.gpu_backed_loan_advance_rate",
            "fin.neocloud_convert_implied_credit",
        ),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=60),
        lead_time_days=60,
        falsifier=(
            "GPU-backed advance rates fall more than 10pp with neocloud capex guidance "
            "maintained and funded for two consecutive quarters. Collateral repricing "
            "would not be transmitting to the build."
        ),
        prior_weight=1.4,
    ))

    reg.register(Signal(
        signal_id="fin.datacenter_abs_cmbs",
        layer=Layer.FINANCING,
        description=(
            "Datacenter ABS/CMBS spreads and issuance velocity (Vantage, Switch, Aligned, "
            "CyrusOne shelf activity). Issuance velocity collapsing while spreads are "
            "still tight is the leading configuration -- deals get pulled before they get "
            "repriced, so volume breaks before price does."
        ),
        series_ids=(
            "fin.dc_abs_spread",
            "fin.dc_abs_issuance_velocity",
            "fin.dc_cmbs_spread",
        ),
        normalizer=level_and_roc(level_weight=0.4, horizon_days=90),
        lead_time_days=120,
        falsifier=(
            "DC ABS issuance velocity falls to its bottom decile with spreads unchanged, "
            "and resumes at prior volume within two quarters at unchanged spreads. That "
            "is a calendar effect, not a funding constraint."
        ),
        prior_weight=1.3,
    ))

    reg.register(Signal(
        signal_id="fin.private_credit_marks",
        layer=Layer.FINANCING,
        description=(
            "Private-credit marks on datacenter and GPU lending, and any divergence "
            "between marked and modelled values. Mark-to-model divergence is the "
            "canonical late-cycle concealment mechanism: the exposure has repriced but "
            "the reported mark has not, so the observable series understates stress and "
            "the divergence itself is the signal."
        ),
        series_ids=(
            "fin.private_credit_dc_mark",
            "fin.private_credit_mark_to_model_gap",
        ),
        normalizer=zscore_logistic(lookback=500),
        lead_time_days=150,
        falsifier=(
            "Mark-to-model gap exceeds two standard deviations and subsequently closes "
            "via model revision upward rather than mark revision downward. The direction "
            "of resolution would falsify the concealment reading."
        ),
        prior_weight=1.1,
    ))

    return reg
