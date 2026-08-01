"""Multiple-testing-aware performance statistics.

Any signal built by trying variants is subject to selection bias: the best of N
tried configurations has an expected maximum Sharpe well above zero even when
every configuration is worthless. Both statistics here correct for that, and both
require an honest ``n_trials`` -- which means every variant examined during
development, not the number finally reported. Under-reporting ``n_trials`` is the
single easiest way to make a dead strategy look alive.

The operating-point frontier is expressed in **book dollars**, not in precision
and recall, because a false positive and a false negative cost different amounts:
a false positive pays ladder drag; a false negative eats a drawdown amplified
through the option leg. The optimal threshold follows from that asymmetry, not
from an F-score.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

__all__ = [
    "sharpe",
    "skew_kurt",
    "deflated_sharpe",
    "expected_max_sharpe",
    "stationary_bootstrap",
    "whites_reality_check",
    "OperatingPoint",
    "cost_frontier",
]

_EULER = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation; accurate to ~1e-9 across the usable range."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def sharpe(returns: Sequence[float], periods_per_year: int = 252) -> float:
    n = len(returns)
    if n < 2:
        raise ValueError("need at least 2 returns")
    mu = sum(returns) / n
    var = sum((r - mu) ** 2 for r in returns) / (n - 1)
    if var <= 0:
        return 0.0
    return (mu / math.sqrt(var)) * math.sqrt(periods_per_year)


def skew_kurt(returns: Sequence[float]) -> tuple[float, float]:
    """Sample skewness and *non-excess* kurtosis (normal == 3)."""
    n = len(returns)
    mu = sum(returns) / n
    m2 = sum((r - mu) ** 2 for r in returns) / n
    if m2 <= 0:
        return 0.0, 3.0
    m3 = sum((r - mu) ** 3 for r in returns) / n
    m4 = sum((r - mu) ** 4 for r in returns) / n
    return m3 / m2 ** 1.5, m4 / m2 ** 2


def expected_max_sharpe(n_trials: int, trial_sharpe_std: float) -> float:
    """E[max Sharpe] over ``n_trials`` independent worthless strategies.

    Bailey & Lopez de Prado's expression. This is the benchmark a candidate must
    clear -- not zero. With 50 trials and cross-trial Sharpe dispersion of 0.5,
    the expected best-of-50 Sharpe is already well above 1.0 with no skill present.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    a = _norm_ppf(1.0 - 1.0 / n_trials)
    b = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return trial_sharpe_std * ((1.0 - _EULER) * a + _EULER * b)


def deflated_sharpe(
    returns: Sequence[float],
    n_trials: int,
    trial_sharpe_std: float,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Probability the true Sharpe exceeds zero, after multiple-testing deflation.

    Corrects for three things at once: the number of trials, the non-normality of
    the return distribution (negative skew and fat tails inflate a naive Sharpe),
    and the sample length. A DSR below ~0.95 should be read as "no evidence of
    skill", regardless of how good the raw Sharpe looks.
    """
    n = len(returns)
    if n < 3:
        raise ValueError("need at least 3 returns")
    sr = sharpe(returns, periods_per_year)
    sr_per_period = sr / math.sqrt(periods_per_year)
    sk, ku = skew_kurt(returns)
    sr0 = expected_max_sharpe(n_trials, trial_sharpe_std)
    sr0_per_period = sr0 / math.sqrt(periods_per_year)

    denom = 1.0 - sk * sr_per_period + ((ku - 1.0) / 4.0) * sr_per_period ** 2
    if denom <= 0:
        return {"sharpe": sr, "sr0": sr0, "dsr": float("nan"),
                "note": float("nan")}
    stat = ((sr_per_period - sr0_per_period) * math.sqrt(n - 1)) / math.sqrt(denom)
    return {
        "sharpe": sr,
        "expected_max_sharpe_under_null": sr0,
        "dsr": _norm_cdf(stat),
        "skew": sk,
        "kurtosis": ku,
        "n_obs": float(n),
    }


def stationary_bootstrap(
    data: Sequence[float], mean_block: float, rng: random.Random
) -> list[float]:
    """Politis-Romano stationary bootstrap resample.

    Blocks of geometric length preserve serial dependence, which an iid bootstrap
    destroys -- and serial dependence is the dominant feature of these series.
    """
    n = len(data)
    if n == 0:
        return []
    p = 1.0 / max(1.0, mean_block)
    out: list[float] = []
    i = rng.randrange(n)
    while len(out) < n:
        out.append(data[i])
        if rng.random() < p:
            i = rng.randrange(n)
        else:
            i = (i + 1) % n
    return out


def whites_reality_check(
    performance: Sequence[Sequence[float]],
    n_boot: int = 2000,
    mean_block: float = 20.0,
    seed: int = 0,
) -> dict[str, float]:
    """White's Reality Check p-value for the best of a family of strategies.

    ``performance`` is one series of per-period outperformance (versus the
    benchmark of doing nothing) per candidate. The null is that the *best*
    candidate has no expected outperformance; the bootstrap distribution of the
    recentred maximum is what makes it a joint test rather than k separate ones.

    A p-value above 0.10 means the best variant found is indistinguishable from
    the best of an equal number of coin flips.
    """
    k = len(performance)
    if k == 0:
        raise ValueError("no candidates")
    n = len(performance[0])
    if any(len(p) != n for p in performance):
        raise ValueError("all candidates must have the same number of observations")
    if n < 3:
        raise ValueError("need at least 3 observations")

    means = [sum(p) / n for p in performance]
    v_obs = math.sqrt(n) * max(means)

    rng = random.Random(seed)
    count = 0
    for _ in range(n_boot):
        idx = _bootstrap_indices(n, mean_block, rng)
        v_star = -float("inf")
        for j in range(k):
            m = sum(performance[j][i] for i in idx) / n
            v_star = max(v_star, math.sqrt(n) * (m - means[j]))
        if v_star >= v_obs:
            count += 1
    return {
        "v_observed": v_obs,
        "p_value": count / n_boot,
        "n_candidates": float(k),
        "n_obs": float(n),
    }


def _bootstrap_indices(n: int, mean_block: float, rng: random.Random) -> list[int]:
    p = 1.0 / max(1.0, mean_block)
    out: list[int] = []
    i = rng.randrange(n)
    while len(out) < n:
        out.append(i)
        i = rng.randrange(n) if rng.random() < p else (i + 1) % n
    return out


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    threshold: float
    true_pos: int
    false_pos: int
    true_neg: int
    false_neg: int
    dollar_cost: float

    @property
    def precision(self) -> float:
        d = self.true_pos + self.false_pos
        return self.true_pos / d if d else float("nan")

    @property
    def recall(self) -> float:
        d = self.true_pos + self.false_neg
        return self.true_pos / d if d else float("nan")

    def describe(self) -> str:
        return (
            f"thr={self.threshold:.2f}  P={self.precision:5.2f}  R={self.recall:5.2f}  "
            f"TP={self.true_pos:3d} FP={self.false_pos:3d} FN={self.false_neg:3d}  "
            f"cost=${self.dollar_cost:>14,.0f}"
        )


def cost_frontier(
    scores: Sequence[float],
    labels: Sequence[bool],
    cost_false_positive: float,
    cost_false_negative: float,
    thresholds: Optional[Sequence[float]] = None,
) -> list[OperatingPoint]:
    """Full precision/recall frontier with a dollar cost at every operating point.

    ``cost_false_positive`` is the ladder drag paid when the signal fires and no
    correction follows. ``cost_false_negative`` is the book drawdown suffered when
    it fails to fire -- which for this book is the sleeve move amplified through
    both beta stages and the option leg's elasticity, and is therefore typically
    an order of magnitude larger. That asymmetry, not the shape of the ROC curve,
    is what selects the threshold.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must align")
    ths = list(thresholds) if thresholds is not None else [i / 100.0 for i in range(101)]
    out: list[OperatingPoint] = []
    for t in ths:
        tp = fp = tn = fn = 0
        for s, y in zip(scores, labels):
            fired = s >= t
            if fired and y:
                tp += 1
            elif fired and not y:
                fp += 1
            elif not fired and y:
                fn += 1
            else:
                tn += 1
        out.append(OperatingPoint(
            threshold=t, true_pos=tp, false_pos=fp, true_neg=tn, false_neg=fn,
            dollar_cost=fp * cost_false_positive + fn * cost_false_negative,
        ))
    return out
