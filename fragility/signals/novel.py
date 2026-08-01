"""The two novel constructs. No published precedent for either, so both are
specified here as computations rather than as references.

**Circular Funding Index (CFI).** The share of named AI-infra revenue and backlog
whose ultimate counterparty is funded by the vendor itself, by the vendor's
equity stake, or by the vendor's ecosystem. A dollar of revenue that the seller
financed is not the same asset as a dollar from an external buyer, but both are
reported identically. The reflexive configuration Soros described -- where the
financing and the perception of value sustain each other -- appears here as
rising circularity against falling external cash funding.

**Bottleneck-Relief Diffusion (BRD).** The count of Layer-2 physical constraints
easing simultaneously, as a diffusion index. The variant perception is that
*breadth* of relief matters more than depth: one constraint easing is
idiosyncratic -- a single fab, a single qualification. Five easing at once cannot
be idiosyncratic, because they have no common cause other than the cycle turning.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

from ..contracts import DataStore, Epistemic
from ..normalize import level_and_roc, pct_rank
from ..registry import Layer, Registry, Signal, SignalReading
from .physical import RELIEF_TELLS

__all__ = [
    "FundingLink",
    "RevenueArc",
    "CircularFundingIndex",
    "BottleneckReliefDiffusion",
    "register",
]


class FundingLink(str, Enum):
    """How a buyer's purchasing power connects back to the seller.

    Ordered by directness. The weights are the fraction of the arc counted as
    circular; they are priors, and the analog training stage may revise them.
    """

    NONE = "none"                       # arm's-length, externally funded
    VENDOR_EQUITY_STAKE = "vendor_equity_stake"      # seller owns equity in buyer
    VENDOR_FINANCING = "vendor_financing"            # seller lends/defers payment
    VENDOR_WARRANT = "vendor_warrant"                # seller holds warrants
    ECOSYSTEM_SPV = "ecosystem_spv"     # JV/SPV part-funded by seller or affiliates
    ECOSYSTEM_INVESTOR = "ecosystem_investor"        # common controlling investor
    COLLATERALISED_BY_VENDOR_PRODUCT = "gpu_backed"  # loan secured on seller's product

    @property
    def circularity_weight(self) -> float:
        return {
            "none": 0.0,
            "vendor_equity_stake": 1.0,
            "vendor_financing": 1.0,
            "vendor_warrant": 0.6,
            "ecosystem_spv": 0.8,
            "ecosystem_investor": 0.5,
            # A GPU-backed loan is circular in a subtler way: the collateral value
            # is set by the vendor's own pricing, so a price cut impairs the loan
            # that funded the purchase.
            "gpu_backed": 0.7,
        }[self.value]


@dataclass(frozen=True, slots=True)
class RevenueArc:
    """One vendor->customer revenue or backlog relationship at a point in time."""

    vendor: str
    customer: str
    amount_usd: float
    is_backlog: bool
    links: tuple[FundingLink, ...]
    ref_date: _dt.date
    pub_ts: _dt.datetime
    source: str
    epistemic: Epistemic = Epistemic.OBSERVED
    confidence: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("RevenueArc requires a source")
        if self.amount_usd < 0:
            raise ValueError("amount_usd must be non-negative")

    @property
    def circular_fraction(self) -> float:
        """Circularity of this arc.

        Multiple links are combined as a noisy-OR rather than a sum: a customer
        that is both an equity investee and a vendor-financing recipient is not
        200% circular. The complement-product keeps it in [0,1] while letting
        independent channels compound.
        """
        acc = 1.0
        for link in self.links:
            acc *= (1.0 - link.circularity_weight)
        return 1.0 - acc

    @property
    def circular_amount(self) -> float:
        return self.amount_usd * self.circular_fraction


@dataclass
class CircularFundingIndex:
    """Accumulates arcs and computes the PIT circularity share.

    Backlog is weighted more heavily than booked revenue by default: backlog is
    a claim on future funding that has not yet been tested, and circular backlog
    is the part most likely never to convert.
    """

    arcs: list[RevenueArc] = field(default_factory=list)
    backlog_weight: float = 1.25

    def add(self, arc: RevenueArc) -> "CircularFundingIndex":
        self.arcs.append(arc)
        return self

    def visible(self, when: _dt.datetime, window_days: int = 365) -> list[RevenueArc]:
        lo = when.date() - _dt.timedelta(days=window_days)
        return [a for a in self.arcs if a.pub_ts <= when and lo <= a.ref_date <= when.date()]

    def share(self, when: _dt.datetime, window_days: int = 365) -> Optional[float]:
        """Circular share of total tracked revenue+backlog. ``None`` if no arcs."""
        arcs = self.visible(when, window_days)
        if not arcs:
            return None
        num = den = 0.0
        for a in arcs:
            w = self.backlog_weight if a.is_backlog else 1.0
            conf = a.confidence if a.confidence is not None else a.epistemic.default_confidence
            num += a.circular_amount * w * conf
            den += a.amount_usd * w * conf
        return (num / den) if den > 0 else None

    def counterparty_concentration(self, when: _dt.datetime, window_days: int = 365) -> Optional[float]:
        """Herfindahl of backlog by customer -- the Oracle-RPO shape.

        Concentrated backlog and circular backlog are separate risks that compound:
        a single counterparty that is also ecosystem-funded is a single point of
        failure for both the revenue and its financing.
        """
        arcs = [a for a in self.visible(when, window_days) if a.is_backlog]
        if not arcs:
            return None
        by_cust: dict[str, float] = {}
        for a in arcs:
            by_cust[a.customer] = by_cust.get(a.customer, 0.0) + a.amount_usd
        total = sum(by_cust.values())
        if total <= 0:
            return None
        return sum((v / total) ** 2 for v in by_cust.values())

    def reflexivity_score(
        self, when: _dt.datetime, external_cash_funding_trend: Optional[float]
    ) -> Optional[float]:
        """The configuration that matters: circularity RISING while external cash FALLS.

        ``external_cash_funding_trend`` is a [0,1] reading where 1.0 means external
        cash funding is deteriorating fastest. Scored multiplicatively, so a high
        circular share with healthy external funding does not by itself score as
        fragile -- it is the divergence that is reflexive.
        """
        s = self.share(when)
        if s is None:
            return None
        if external_cash_funding_trend is None:
            return s * 0.5   # cannot see the divergence; discount the level read
        prior = self.share(when - _dt.timedelta(days=180))
        rising = 0.5 if prior is None else (1.0 if s > prior else 0.0)
        return min(1.0, 0.4 * s + 0.6 * (s * external_cash_funding_trend * (0.5 + 0.5 * rising)))


@dataclass
class BottleneckReliefDiffusion:
    """Diffusion index over the named Layer-2 relief tells.

    Deliberately *not* a magnitude average. Each constraint votes once, on whether
    it is easing at all. That is what isolates breadth from depth, which is the
    whole claim: five constraints easing 10% each is a stronger signal than one
    easing 50%, and a magnitude-weighted index would rank those the other way.
    """

    tells: dict[str, tuple[str, str]] = field(default_factory=lambda: dict(RELIEF_TELLS))
    easing_threshold: float = 0.6   # per-constraint normalised reading counted as 'easing'

    def votes(self, store: DataStore, when: _dt.datetime) -> dict[str, Optional[bool]]:
        norm = level_and_roc(level_weight=0.35, horizon_days=90)
        out: dict[str, Optional[bool]] = {}
        for name, (series_id, _desc) in self.tells.items():
            s = store.get(series_id)
            if s is None:
                out[name] = None
                continue
            try:
                v = norm(s, when)
            except Exception:
                out[name] = None
                continue
            out[name] = None if v is None else (v >= self.easing_threshold)
        return out

    def value(self, store: DataStore, when: _dt.datetime, min_coverage: float = 0.5) -> Optional[float]:
        v = self.votes(store, when)
        seen = [x for x in v.values() if x is not None]
        if not seen or len(seen) / len(v) < min_coverage:
            return None
        frac = sum(1 for x in seen if x) / len(seen)
        # Convexity in breadth: simultaneity is superadditive. Two of seven easing
        # is close to noise; five of seven is a different regime. The square-root
        # complement lifts the top of the range without making the bottom jumpy.
        return frac ** 0.65

    def contributing(self, store: DataStore, when: _dt.datetime) -> list[str]:
        return [k for k, x in self.votes(store, when).items() if x]


def register(reg: Registry) -> Registry:
    """Register the novel signals' *series-backed* forms.

    The CFI and BRD objects above are computed from structured inputs rather than
    a single series, so the pipeline writes their outputs back into the store as
    ``novel.cfi_reflexivity`` and ``novel.brd_index`` before evaluation. That
    keeps them inside the same PIT discipline and the same missing-coverage
    accounting as every other signal.
    """
    reg.register(Signal(
        signal_id="novel.circular_funding",
        layer=Layer.NOVEL,
        description=(
            "Circular Funding Index reflexivity score: share of AI-infra revenue and "
            "backlog funded by the vendor or its ecosystem, scored against the direction "
            "of external cash funding. Rising circularity with falling external cash is "
            "the reflexive top configuration."
        ),
        series_ids=("novel.cfi_reflexivity", "novel.cfi_backlog_hhi"),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=180),
        lead_time_days=180,
        falsifier=(
            "Circular share rises above 30% of tracked revenue and external cash funding "
            "of the same buyers *also* rises for four consecutive quarters. Circularity "
            "would be additive capacity to pay rather than substitute for it, and the "
            "reflexivity reading is wrong. Second falsifier: a circular-funded cohort "
            "sustains a full drawdown episode with lower default-adjusted losses than the "
            "externally-funded cohort."
        ),
        epistemic=Epistemic.INFERRED,   # assembled from disclosures, not a printed series
        prior_weight=1.8,               # weighted heavily per the brief
    ))

    reg.register(Signal(
        signal_id="novel.bottleneck_relief_diffusion",
        layer=Layer.NOVEL,
        description=(
            "Breadth of simultaneous constraint relief across the Layer-2 physical stack. "
            "One constraint easing is idiosyncratic; five easing at once is the cycle."
        ),
        series_ids=("novel.brd_index",),
        normalizer=level_and_roc(level_weight=0.55, horizon_days=120),
        lead_time_days=150,
        falsifier=(
            "Five or more of the seven tracked constraints ease simultaneously and sleeve "
            "revenue growth does not decelerate over the following three quarters. Relief "
            "would be capacity catching up with durable demand rather than demand rolling, "
            "which is the benign interpretation this index is built to distinguish -- and "
            "failing to distinguish it kills the index."
        ),
        epistemic=Epistemic.INFERRED,
        prior_weight=1.6,
    ))

    return reg
