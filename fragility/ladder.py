"""The action ladder.

Not a sell signal. A monotone schedule of position adjustments indexed by the
fragility state, where **every rung is priced before it is recommended**. The
governing constraint from the brief: total expected drag must stay under 150bps
per year, and the first rung must cost under 40bps. A ladder that exceeds those
is mis-specified -- it is buying more insurance than the signal's discrimination
justifies, and the honest response is to redesign it rather than to run it.

Costing convention: **assume no correction happens.** Every rung is priced as
pure drag against the scenario where the book would have been better off doing
nothing. This is the conservative direction -- it never credits a hedge with the
losses it avoids -- and it is the only way to make rungs comparable, since the
protection value depends on a correction distribution the model does not claim to
know.

The expected-forgone-upside calculation uses a **real-world drift**, not the
risk-free rate. Under the risk-neutral measure a call spread is by construction
self-financing and every rung would price at zero, which is exactly the error
that makes option overlays look free. If the holder's view is that the sleeve
compounds above the risk-free rate, then capping upside costs real money, and
that difference is the drag.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

from .book import BookPosition, OptionLeg
from .bs import black_scholes, norm_cdf

__all__ = [
    "Rung",
    "RungCost",
    "LadderSpec",
    "DEFAULT_LADDER",
    "expected_call_payoff",
    "cost_call_spread_conversion",
    "cost_collar",
    "cost_notional_cut",
    "basis_risk",
    "LadderReport",
]

BPS = 10_000.0


def expected_call_payoff(spot: float, strike: float, tenor: float, vol: float, drift: float) -> float:
    """E[max(S_T - K, 0)] under lognormal dynamics with *real-world* drift.

    Undiscounted, because it is compared against a premium received today and the
    discounting cancels to first order over the horizons in question. Setting
    ``drift = rate`` recovers the (undiscounted) risk-neutral value.
    """
    if tenor <= 0 or vol <= 0 or spot <= 0:
        return max(0.0, spot - strike)
    fwd = spot * math.exp(drift * tenor)
    sd = vol * math.sqrt(tenor)
    d1 = (math.log(fwd / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return fwd * norm_cdf(d1) - strike * norm_cdf(d2)


@dataclass(frozen=True, slots=True)
class RungCost:
    name: str
    cash_today: float          # positive = premium received
    expected_forgone: float    # positive = upside given up, expected
    net_cost_usd: float        # expected_forgone - cash_today, floored at 0 for drag
    horizon_years: float
    nav: float

    @property
    def bps_per_year(self) -> float:
        if self.nav <= 0 or self.horizon_years <= 0:
            return float("nan")
        return (self.net_cost_usd / self.nav) / self.horizon_years * BPS

    def describe(self) -> str:
        return (
            f"{self.name:<38} premium ${self.cash_today:>12,.0f}  "
            f"forgone ${self.expected_forgone:>12,.0f}  "
            f"net ${self.net_cost_usd:>12,.0f}  = {self.bps_per_year:6.1f} bps/yr"
        )


def cost_call_spread_conversion(
    leg: OptionLeg,
    short_strike: float,
    asof: _dt.date,
    nav: float,
    drift: float,
    short_vol: Optional[float] = None,
) -> RungCost:
    """Rung 1: convert a long call to a call spread by selling ``short_strike``.

    Cuts vega and brings in premium; the cost is the expected value of the upside
    surrendered above the short strike, net of that premium. Because the short
    strike is further out of the money than the long strike, its implied vol
    generally differs -- pass ``short_vol`` when the skew is known rather than
    assuming a flat surface, which would understate the premium received and
    therefore overstate the cost.
    """
    tenor = leg.tenor_years(asof)
    vol = short_vol if short_vol is not None else leg.vol
    qty = leg.contracts * leg.multiplier

    premium = black_scholes(
        leg.spot, short_strike, tenor, vol, leg.rate, leg.div_yield, True
    ).price * qty
    forgone = expected_call_payoff(leg.spot, short_strike, tenor, vol, drift) * qty
    net = max(0.0, forgone - premium)
    return RungCost(
        name=f"{leg.ticker} {int(leg.strike)}c -> {int(leg.strike)}/{int(short_strike)} spread",
        cash_today=premium,
        expected_forgone=forgone,
        net_cost_usd=net,
        horizon_years=tenor,
        nav=nav,
    )


def cost_collar(
    ticker: str,
    shares: float,
    spot: float,
    put_strike: float,
    call_strike: float,
    tenor: float,
    put_vol: float,
    call_vol: float,
    nav: float,
    drift: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
) -> RungCost:
    """Rung 2: collar an equity leg -- long put, short call.

    Skew means ``put_vol > call_vol`` in practice, which is why a 'zero-cost'
    collar has to sell a nearer call than symmetry suggests. Passing a single vol
    for both legs is the standard way collars get mis-costed.
    """
    notional_units = shares
    put_px = black_scholes(spot, put_strike, tenor, put_vol, rate, div_yield, False).price
    call_px = black_scholes(spot, call_strike, tenor, call_vol, rate, div_yield, True).price
    cash = (call_px - put_px) * notional_units
    forgone = expected_call_payoff(spot, call_strike, tenor, call_vol, drift) * notional_units
    # Protection value is deliberately NOT credited: the rung is priced against
    # the no-correction scenario.
    net = max(0.0, forgone - cash)
    return RungCost(
        name=f"{ticker} collar {int(put_strike)}p/{int(call_strike)}c",
        cash_today=cash,
        expected_forgone=forgone,
        net_cost_usd=net,
        horizon_years=tenor,
        nav=nav,
    )


def cost_notional_cut(
    cut_fraction: float, nav: float, expected_annual_return: float, horizon_years: float = 1.0
) -> RungCost:
    """Rung 3: cut notional. The cost is simply the expected return forgone."""
    forgone = nav * cut_fraction * expected_annual_return * horizon_years
    return RungCost(
        name=f"cut {cut_fraction:.0%} of notional",
        cash_today=0.0,
        expected_forgone=forgone,
        net_cost_usd=max(0.0, forgone),
        horizon_years=horizon_years,
        nav=nav,
    )


def basis_risk(
    book_returns: Sequence[float], hedge_returns: Sequence[float]
) -> dict[str, float]:
    """Hedge effectiveness of a proxy instrument against the book.

    Returns the minimum-variance hedge ratio, the R-squared, and the *residual*
    volatility that survives the hedge. The residual is the number that matters:
    an SMH put spread against a book that is a third COHR leaves optical-specific
    risk entirely unhedged, because SMH is a semiconductor basket and optical
    module makers are not semiconductor manufacturers. A high R-squared in calm
    markets routinely collapses in the episodes the hedge exists for, so this
    should be estimated on drawdown windows, not full samples.
    """
    n = len(book_returns)
    if n < 3 or n != len(hedge_returns):
        raise ValueError("need at least 3 aligned observations")
    mb = sum(book_returns) / n
    mh = sum(hedge_returns) / n
    cov = sum((b - mb) * (h - mh) for b, h in zip(book_returns, hedge_returns)) / (n - 1)
    var_h = sum((h - mh) ** 2 for h in hedge_returns) / (n - 1)
    var_b = sum((b - mb) ** 2 for b in book_returns) / (n - 1)
    if var_h <= 0 or var_b <= 0:
        raise ValueError("zero variance in one series")
    beta = cov / var_h
    r2 = (cov * cov) / (var_b * var_h)
    resid_var = var_b * (1.0 - r2)
    return {
        "hedge_ratio": beta,
        "r_squared": r2,
        "residual_vol_annualised": math.sqrt(max(0.0, resid_var)) * math.sqrt(252.0),
        "unhedged_variance_share": 1.0 - r2,
    }


@dataclass(frozen=True, slots=True)
class Rung:
    lo: float
    hi: float
    label: str
    action: str
    max_bps: Optional[float] = None    # per-rung budget; None = no explicit cap

    def contains(self, x: float) -> bool:
        return self.lo <= x < self.hi


DEFAULT_LADDER: tuple[Rung, ...] = (
    Rung(0.00, 0.40, "full exposure", "no action; carry the book as constructed", 0.0),
    Rung(
        0.40, 0.60, "convert MU calls to spreads",
        "MU Dec-27 calls -> call spreads: self-financing, cuts vega, retains upside "
        "to the short strike",
        40.0,
    ),
    Rung(
        0.60, 0.75, "collar and roll delta down",
        "collar MRVL/COHR; roll option delta down; NDX or SMH put spreads with basis "
        "risk quantified explicitly (COHR is optical and poorly covered by SMH)",
        None,
    ),
    Rung(0.75, 1.01, "cut notional", "reduce gross exposure", None),
)


@dataclass
class LadderReport:
    rung_costs: dict[str, RungCost]
    state_distribution: Mapping[str, float]
    total_bps: float
    breaches: tuple[str, ...]

    @property
    def mis_specified(self) -> bool:
        return self.total_bps > 150.0 or bool(self.breaches)

    def describe(self) -> str:
        lines = ["Ladder cost (assuming no correction):"]
        for name, rc in self.rung_costs.items():
            p = self.state_distribution.get(name, 0.0)
            lines.append(f"  P(rung)={p:5.1%}  {rc.describe()}")
        lines.append(f"  {'expected total drag':<38} {self.total_bps:6.1f} bps/yr")
        for b in self.breaches:
            lines.append(f"  ! BREACH: {b}")
        if self.mis_specified:
            lines.append(
                "  ! Ladder is MIS-SPECIFIED per the >150bps rule. Redesign: widen the "
                "bands, move to cheaper rungs, or accept that the signal's "
                "discrimination does not justify this much insurance."
            )
        return "\n".join(lines)


@dataclass
class LadderSpec:
    rungs: tuple[Rung, ...] = DEFAULT_LADDER

    def rung_for(self, state: float) -> Rung:
        for r in self.rungs:
            if r.contains(state):
                return r
        return self.rungs[-1]

    def evaluate(
        self,
        rung_costs: Mapping[str, RungCost],
        state_distribution: Mapping[str, float],
    ) -> LadderReport:
        """Expected annual drag = sum over rungs of P(in rung) * that rung's bps.

        ``state_distribution`` must come from the *backtested* distribution of the
        fragility state, not from a guess about how often the model will fire.
        A ladder that looks cheap because the modeller assumed the top rung is
        rare has assumed away the only thing that determines its cost.
        """
        total = 0.0
        breaches: list[str] = []
        for name, rc in rung_costs.items():
            p = state_distribution.get(name, 0.0)
            total += p * rc.bps_per_year
        for r in self.rungs:
            rc = rung_costs.get(r.label)
            if rc is None or r.max_bps is None:
                continue
            if rc.bps_per_year > r.max_bps:
                breaches.append(
                    f"rung '{r.label}' costs {rc.bps_per_year:.1f} bps/yr, budget {r.max_bps:.0f}"
                )
        return LadderReport(dict(rung_costs), dict(state_distribution), total, tuple(breaches))
