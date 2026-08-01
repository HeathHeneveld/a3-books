"""Black-Scholes with the greeks the ladder needs.

Used for two purposes only: costing the ladder rungs (what does converting the MU
calls to a spread actually give up?) and computing the option leg's *elasticity*,
which is the mechanism that makes the book's beta to the sleeve exceed 1.

Elasticity, not delta, is the leverage measure. A Dec-2027 $45 call on a stock
well above $45 has delta near 1.0, which reads as "equivalent to stock" -- but its
elasticity, ``delta * S / V``, is materially above 1 because the option costs less
than the stock. That ratio is the amplifier between sleeve drawdown and book
drawdown, and it *rises* as the stock falls toward the strike.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["norm_cdf", "norm_pdf", "BSResult", "black_scholes", "implied_vol"]


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class BSResult:
    price: float
    delta: float
    gamma: float
    vega: float          # per 1.00 of vol (divide by 100 for per-vol-point)
    theta: float         # per year
    rho: float

    def elasticity(self, spot: float) -> float:
        """Omega / lambda: percent change in option value per percent change in spot.

        This is the number that matters for the book's loss function. It is
        unbounded as the option approaches worthlessness and rises as spot falls,
        which is why an option leg's contribution to drawdown is convex against
        the holder even when delta is pinned near 1.
        """
        if self.price <= 0:
            return float("inf")
        return self.delta * spot / self.price


def black_scholes(
    spot: float,
    strike: float,
    tenor_years: float,
    vol: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
    is_call: bool = True,
) -> BSResult:
    """European option value and greeks.

    American early exercise is ignored. For a long-dated call on a non-dividend
    payer that is the correct value anyway; for a dividend payer it understates
    slightly, which is conservative for a ladder-cost estimate (it makes the
    cost of giving up upside look no smaller than it is).
    """
    if tenor_years <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        intrinsic = max(0.0, (spot - strike) if is_call else (strike - spot))
        return BSResult(intrinsic, 1.0 if intrinsic > 0 else 0.0, 0.0, 0.0, 0.0, 0.0)

    sqrt_t = math.sqrt(tenor_years)
    d1 = (math.log(spot / strike) + (rate - div_yield + 0.5 * vol * vol) * tenor_years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_r = math.exp(-rate * tenor_years)
    disc_q = math.exp(-div_yield * tenor_years)

    if is_call:
        price = spot * disc_q * norm_cdf(d1) - strike * disc_r * norm_cdf(d2)
        delta = disc_q * norm_cdf(d1)
        rho = strike * tenor_years * disc_r * norm_cdf(d2)
    else:
        price = strike * disc_r * norm_cdf(-d2) - spot * disc_q * norm_cdf(-d1)
        delta = -disc_q * norm_cdf(-d1)
        rho = -strike * tenor_years * disc_r * norm_cdf(-d2)

    gamma = disc_q * norm_pdf(d1) / (spot * vol * sqrt_t)
    vega = spot * disc_q * norm_pdf(d1) * sqrt_t
    theta = (
        -(spot * disc_q * norm_pdf(d1) * vol) / (2 * sqrt_t)
        - (rate * strike * disc_r * norm_cdf(d2 if is_call else -d2)) * (1 if is_call else -1)
        + (div_yield * spot * disc_q * norm_cdf(d1 if is_call else -d1)) * (1 if is_call else -1)
    )
    return BSResult(price, delta, gamma, vega, theta, rho)


def implied_vol(
    target_price: float,
    spot: float,
    strike: float,
    tenor_years: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
    is_call: bool = True,
    lo: float = 1e-4,
    hi: float = 5.0,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """Bisection on vol. Robust rather than fast; called a handful of times."""
    def f(v: float) -> float:
        return black_scholes(spot, strike, tenor_years, v, rate, div_yield, is_call).price - target_price

    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0 or f_hi < 0:
        raise ValueError(
            f"target price {target_price} not attainable in vol range [{lo}, {hi}]"
        )
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < tol:
            return mid
        if fm < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
