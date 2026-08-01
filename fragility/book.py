"""The book -- i.e. the loss function.

Every threshold in this model has to be priced in book dollars, not index
percent, because the book is not the index and is not even the sleeve. Two
amplification stages sit between an NDX move and a P&L:

    NDX  --(sleeve beta)-->  AI-infra sleeve  --(book beta)-->  the book

The brief's prior is that both stages exceed 1.5x, with the second running mostly
through the MU option leg's elasticity. That is a hypothesis to measure, not an
assumption to hard-code: :func:`estimate_beta_cascade` estimates both from PIT
returns, and :func:`BookPosition.instantaneous_book_beta` computes the option
contribution analytically so the two can be cross-checked against each other.

The analytic route matters because the empirical beta is backward-looking and
elasticity is state-dependent: as MU falls toward the strikes, the option leg's
elasticity *rises*, so a beta estimated in calm conditions understates the
drawdown beta precisely when it matters.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .bs import black_scholes

__all__ = ["EquityLeg", "OptionLeg", "BookPosition", "BetaCascade", "estimate_beta_cascade"]


@dataclass(frozen=True, slots=True)
class EquityLeg:
    ticker: str
    shares: float
    spot: float

    @property
    def market_value(self) -> float:
        return self.shares * self.spot

    def exposure(self) -> float:
        """Delta-equivalent notional. For common stock, the market value."""
        return self.market_value


@dataclass(frozen=True, slots=True)
class OptionLeg:
    ticker: str
    strike: float
    expiry: _dt.date
    contracts: float          # 1 contract = 100 shares
    spot: float
    vol: float
    rate: float = 0.0
    div_yield: float = 0.0
    is_call: bool = True
    multiplier: float = 100.0

    def tenor_years(self, asof: _dt.date) -> float:
        return max(0.0, (self.expiry - asof).days / 365.25)

    def greeks(self, asof: _dt.date):
        return black_scholes(
            self.spot, self.strike, self.tenor_years(asof), self.vol,
            self.rate, self.div_yield, self.is_call,
        )

    def market_value(self, asof: _dt.date) -> float:
        return self.greeks(asof).price * self.contracts * self.multiplier

    def exposure(self, asof: _dt.date) -> float:
        """Delta-equivalent notional -- what the position behaves like, not what it cost."""
        return self.greeks(asof).delta * self.spot * self.contracts * self.multiplier

    def elasticity(self, asof: _dt.date) -> float:
        return self.greeks(asof).elasticity(self.spot)


@dataclass
class BookPosition:
    """The concentrated long book this estimator is calibrated to."""

    equities: list[EquityLeg] = field(default_factory=list)
    options: list[OptionLeg] = field(default_factory=list)
    cash: float = 0.0

    def nav(self, asof: _dt.date) -> float:
        return (
            sum(e.market_value for e in self.equities)
            + sum(o.market_value(asof) for o in self.options)
            + self.cash
        )

    def gross_exposure(self, asof: _dt.date) -> float:
        return sum(e.exposure() for e in self.equities) + sum(abs(o.exposure(asof)) for o in self.options)

    def instantaneous_book_beta(self, asof: _dt.date, name_betas: dict[str, float]) -> float:
        """Analytic book beta to the sleeve, weighted by NAV.

        ``name_betas`` maps ticker -> that name's beta to the sleeve index. Each
        equity leg contributes ``weight * beta``; each option leg contributes
        ``weight * beta * elasticity``, and it is that elasticity factor that
        produces book beta > sleeve beta.
        """
        nav = self.nav(asof)
        if nav <= 0:
            raise ValueError("NAV must be positive to compute beta")
        acc = 0.0
        for e in self.equities:
            acc += (e.market_value / nav) * name_betas.get(e.ticker, 1.0)
        for o in self.options:
            mv = o.market_value(asof)
            acc += (mv / nav) * name_betas.get(o.ticker, 1.0) * o.elasticity(asof)
        return acc

    def stress(
        self,
        asof: _dt.date,
        sleeve_move: float,
        name_betas: dict[str, float],
        vol_shock: float = 0.0,
    ) -> dict[str, float]:
        """Full revaluation under a sleeve move. Not a delta approximation.

        Revaluation rather than ``beta * move`` because the option leg is convex
        and, in a drawdown, convex against the holder in two ways at once: spot
        falls toward the strike (elasticity rises) and vol rises (which helps the
        long call, partially offsetting). ``vol_shock`` is additive in vol points,
        e.g. 0.10 for +10 vol.
        """
        base_nav = self.nav(asof)
        new_nav = self.cash
        detail: dict[str, float] = {}

        for e in self.equities:
            beta = name_betas.get(e.ticker, 1.0)
            new_spot = e.spot * (1.0 + beta * sleeve_move)
            new_mv = e.shares * new_spot
            detail[f"{e.ticker}.equity"] = new_mv - e.market_value
            new_nav += new_mv

        for o in self.options:
            beta = name_betas.get(o.ticker, 1.0)
            new_spot = o.spot * (1.0 + beta * sleeve_move)
            shocked = OptionLeg(
                o.ticker, o.strike, o.expiry, o.contracts, new_spot,
                max(1e-4, o.vol + vol_shock), o.rate, o.div_yield, o.is_call, o.multiplier,
            )
            old_mv = o.market_value(asof)
            new_mv = shocked.market_value(asof)
            detail[f"{o.ticker}.{int(o.strike)}c{o.expiry:%y%m}"] = new_mv - old_mv
            new_nav += new_mv

        pnl = new_nav - base_nav
        return {
            "base_nav": base_nav,
            "new_nav": new_nav,
            "pnl": pnl,
            "pnl_pct": pnl / base_nav if base_nav else 0.0,
            "realised_book_beta": (pnl / base_nav) / sleeve_move if sleeve_move else float("nan"),
            **detail,
        }


@dataclass(frozen=True, slots=True)
class BetaCascade:
    sleeve_to_ndx: float
    book_to_sleeve: float
    sleeve_to_ndx_se: float
    book_to_sleeve_se: float
    n_obs: int
    window_start: _dt.date
    window_end: _dt.date

    @property
    def book_to_ndx(self) -> float:
        return self.sleeve_to_ndx * self.book_to_sleeve

    def exceeds_prior(self, threshold: float = 1.5) -> dict[str, bool]:
        """Test the brief's >1.5x priors at roughly two standard errors."""
        return {
            "sleeve_to_ndx": self.sleeve_to_ndx - 2 * self.sleeve_to_ndx_se > threshold,
            "book_to_sleeve": self.book_to_sleeve - 2 * self.book_to_sleeve_se > threshold,
        }


def _ols_beta(y: Sequence[float], x: Sequence[float]) -> tuple[float, float]:
    """Slope through the origin with a heteroskedasticity-consistent standard error.

    Through the origin because these are short-window return regressions where an
    estimated intercept absorbs drift that belongs in the slope. HC because
    drawdown windows are the opposite of homoskedastic.
    """
    n = len(y)
    if n < 3 or n != len(x):
        raise ValueError("need at least 3 paired observations")
    sxx = sum(xi * xi for xi in x)
    if sxx <= 0:
        raise ValueError("zero variance in explanatory returns")
    beta = sum(xi * yi for xi, yi in zip(x, y)) / sxx
    resid = [yi - beta * xi for xi, yi in zip(x, y)]
    meat = sum((xi ** 2) * (r ** 2) for xi, r in zip(x, resid))
    se = math.sqrt(meat) / sxx
    return beta, se


def estimate_beta_cascade(
    ndx_returns: Sequence[float],
    sleeve_returns: Sequence[float],
    book_returns: Sequence[float],
    window_start: _dt.date,
    window_end: _dt.date,
) -> BetaCascade:
    """Estimate both cascade stages over one episode window.

    Deliberately estimated *per episode* rather than pooled. Betas in a drawdown
    are not the betas of the full sample -- correlation rises and dispersion
    collapses in exactly the episodes the book cares about, so a full-sample beta
    is the wrong number for sizing a hedge.
    """
    if not (len(ndx_returns) == len(sleeve_returns) == len(book_returns)):
        raise ValueError("return series must be aligned and equal length")
    b1, se1 = _ols_beta(sleeve_returns, ndx_returns)
    b2, se2 = _ols_beta(book_returns, sleeve_returns)
    return BetaCascade(b1, b2, se1, se2, len(ndx_returns), window_start, window_end)
