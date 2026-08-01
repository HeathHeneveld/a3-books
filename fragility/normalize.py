"""Normalisers mapping raw series to a [0,1] fragility contribution.

Two rules shape every normaliser here.

**Expanding windows only.** A percentile or z-score computed against the full
sample leaks the future into the past. Every statistic below is computed from
``Series.history(when, lookback)``, which by construction contains only vintages
published on or before ``when``.

**Direction of change is a first-class input, not a derived nicety.** The
central claim of the physical-stack layer is that the tell is constraint
*relief*, not weakness: lead times shortening while utilisation is still high is
information, and a level-only normaliser cannot see it. :func:`roc` and
:func:`level_and_roc` exist for that case.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Callable, Optional, Sequence

from .contracts import Observation, Series

__all__ = ["pct_rank", "zscore_logistic", "roc", "level_and_roc", "band", "Normalizer"]

Normalizer = Callable[[Series, _dt.datetime], Optional[float]]


def _values(obs: Sequence[Observation]) -> list[float]:
    return [o.value for o in obs]


def _orient(x: float, series: Series) -> float:
    """Flip so that 1.0 always means 'more fragile'."""
    return x if series.higher_is_more_fragile else 1.0 - x


def pct_rank(lookback: int = 750, min_obs: int = 60) -> Normalizer:
    """Percentile of the current level within its own trailing distribution.

    The default lookback is ~3y of daily prints. ``min_obs`` guards against a
    percentile computed off a handful of points, which is noise dressed as a
    quantile; below it the signal reports missing rather than confident.
    """

    def _f(series: Series, when: _dt.datetime) -> Optional[float]:
        hist = series.history(when, lookback)
        if len(hist) < min_obs:
            return None
        vals = _values(hist)
        cur = vals[-1]
        below = sum(1 for v in vals[:-1] if v < cur)
        ties = sum(1 for v in vals[:-1] if v == cur)
        n = len(vals) - 1
        if n <= 0:
            return None
        raw = (below + 0.5 * ties) / n
        return _orient(raw, series)

    return _f


def zscore_logistic(lookback: int = 750, min_obs: int = 60, scale: float = 1.5) -> Normalizer:
    """Trailing z-score squashed to [0,1].

    Retains magnitude information that :func:`pct_rank` discards -- a reading
    three sigma out and one at the same percentile but one sigma out are
    different states of the world. ``scale`` sets how many sigma map to the
    logistic's shoulder.
    """

    def _f(series: Series, when: _dt.datetime) -> Optional[float]:
        hist = series.history(when, lookback)
        if len(hist) < min_obs:
            return None
        vals = _values(hist)
        cur = vals[-1]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)
        sd = math.sqrt(var)
        if sd <= 0:
            return None
        z = (cur - mu) / sd
        raw = 1.0 / (1.0 + math.exp(-z / scale))
        return _orient(raw, series)

    return _f


def roc(
    horizon_days: int = 90,
    lookback: int = 750,
    min_obs: int = 60,
    scale: float = 1.5,
) -> Normalizer:
    """Rate of change over ``horizon_days``, ranked against its own history.

    This is the relief detector. For a series where *falling* means the
    constraint is easing (lead times, utilisation, spot-vs-contract spread), set
    ``higher_is_more_fragile=False`` on the series and a large negative change
    maps toward 1.0.
    """

    def _f(series: Series, when: _dt.datetime) -> Optional[float]:
        hist = series.history(when, lookback)
        if len(hist) < min_obs:
            return None
        by_date = {o.ref_date: o.value for o in hist}
        dates = sorted(by_date)
        cur_date = dates[-1]
        target = cur_date - _dt.timedelta(days=horizon_days)
        prior = [d for d in dates if d <= target]
        if not prior:
            return None
        base = by_date[prior[-1]]
        if base == 0:
            return None
        cur_chg = (by_date[cur_date] - base) / abs(base)

        # Rank this change against the same-horizon changes seen historically.
        changes: list[float] = []
        for i, d in enumerate(dates):
            t = d - _dt.timedelta(days=horizon_days)
            earlier = [x for x in dates[:i] if x <= t]
            if not earlier:
                continue
            b = by_date[earlier[-1]]
            if b != 0:
                changes.append((by_date[d] - b) / abs(b))
        if len(changes) < min_obs // 2:
            return None
        mu = sum(changes) / len(changes)
        var = sum((c - mu) ** 2 for c in changes) / max(1, len(changes) - 1)
        sd = math.sqrt(var)
        if sd <= 0:
            return None
        z = (cur_chg - mu) / sd
        raw = 1.0 / (1.0 + math.exp(-z / scale))
        return _orient(raw, series)

    return _f


def level_and_roc(
    level_weight: float = 0.5,
    horizon_days: int = 90,
    lookback: int = 750,
    min_obs: int = 60,
) -> Normalizer:
    """Blend of level percentile and change percentile.

    The default even split encodes no prior about which dominates; the analog
    training stage is what sets ``level_weight`` per signal.
    """
    lvl = pct_rank(lookback, min_obs)
    chg = roc(horizon_days, lookback, min_obs)

    def _f(series: Series, when: _dt.datetime) -> Optional[float]:
        a = lvl(series, when)
        b = chg(series, when)
        if a is None and b is None:
            return None
        if a is None:
            return b
        if b is None:
            return a
        return level_weight * a + (1.0 - level_weight) * b

    return _f


def band(lo: float, hi: float) -> Normalizer:
    """Linear map of an absolute level onto [0,1], clipped at the edges.

    For series with an externally meaningful scale where a trailing percentile
    would be misleading -- distance to a published rebalance trigger, an advance
    rate, a coverage ratio. ``lo`` maps to 0.0 and ``hi`` to 1.0; pass ``lo > hi``
    to invert.
    """

    def _f(series: Series, when: _dt.datetime) -> Optional[float]:
        obs = series.asof(when)
        if obs is None:
            return None
        if hi == lo:
            return None
        x = (obs.value - lo) / (hi - lo)
        return max(0.0, min(1.0, x))

    return _f
