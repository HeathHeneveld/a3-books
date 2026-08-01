"""Point-in-time data contract.

The single invariant this module enforces: a value may only be used to compute a
fragility state for date ``T`` if it was *publicly observable* at ``T``. That
means every observation carries two timestamps, not one:

``ref_date``
    The date the value describes (the "as of" of the economic fact).
``pub_ts``
    The instant the value became observable to the market.

Restated financials, revised macro series, and back-filled index weights all
share the same failure signature: ``ref_date`` in the past, ``pub_ts`` in the
future relative to the decision date. :meth:`Series.asof` filters on ``pub_ts``,
never on ``ref_date``, which is what makes the backtest honest.

There is no code path in this package that manufactures an observation. Data
enters through :meth:`Series.add` or a loader, and each entry must name a
``source``. A signal with no data evaluates to ``None`` and is accounted for as
missing coverage -- it is never silently imputed to a neutral value, because a
neutral imputation is indistinguishable from a real neutral reading.
"""

from __future__ import annotations

import bisect
import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator, Optional, Sequence

__all__ = [
    "Epistemic",
    "Observation",
    "Series",
    "StaleDataError",
    "LookaheadError",
    "FabricationError",
]


class Epistemic(str, Enum):
    """Provenance tag required on every observation.

    The tag travels with the number all the way into the score decomposition, so
    a state driven mostly by ``SPECULATIVE`` inputs is visibly so at the output
    rather than only in a footnote.
    """

    OBSERVED = "observed"      # printed by a primary source; verifiable
    INFERRED = "inferred"      # derived from observed inputs by a stated rule
    SPECULATIVE = "speculative"  # judgemental; must carry a probability weight

    @property
    def default_confidence(self) -> float:
        return {"observed": 1.0, "inferred": 0.7, "speculative": 0.35}[self.value]


class StaleDataError(RuntimeError):
    """Raised when the freshest observation is older than a signal's tolerance."""


class LookaheadError(RuntimeError):
    """Raised when an observation would be used before it was observable."""


class FabricationError(RuntimeError):
    """Raised when a value is offered without a source attribution."""


@dataclass(frozen=True, slots=True)
class Observation:
    """One point-in-time reading of one series."""

    ref_date: _dt.date
    pub_ts: _dt.datetime
    value: float
    source: str
    epistemic: Epistemic = Epistemic.OBSERVED
    confidence: Optional[float] = None
    note: str = ""

    def __post_init__(self) -> None:
        if not self.source or not self.source.strip():
            raise FabricationError(
                "every observation must name a source; an unsourced number is a "
                "fabrication regardless of how plausible it looks"
            )
        if self.pub_ts.date() < self.ref_date:
            # Publication before the fact it describes is a data-plumbing bug and
            # is exactly the shape that leaks lookahead into a backtest.
            raise LookaheadError(
                f"{self.source}: pub_ts {self.pub_ts} precedes ref_date {self.ref_date}"
            )
        if self.epistemic is Epistemic.SPECULATIVE and self.confidence is None:
            raise FabricationError(
                "speculative observations require an explicit probability weight"
            )

    @property
    def weight(self) -> float:
        return self.confidence if self.confidence is not None else self.epistemic.default_confidence


@dataclass
class Series:
    """An append-only, vintage-aware time series.

    Observations may arrive out of order and the same ``ref_date`` may be revised
    many times; each revision is retained as its own entry. ``asof`` reconstructs
    what a reader knew at an instant by taking, among entries already published,
    the one with the latest ``ref_date`` (ties broken by latest ``pub_ts``).
    """

    series_id: str
    unit: str = ""
    # Higher raw value means more fragile? Set False for series where relief /
    # deterioration runs the other way (e.g. lead times falling = relief = fragile).
    higher_is_more_fragile: bool = True
    max_staleness_days: Optional[int] = None
    observations: list[Observation] = field(default_factory=list)
    _sorted: bool = field(default=True, repr=False)

    def add(
        self,
        ref_date: _dt.date,
        pub_ts: _dt.datetime,
        value: float,
        source: str,
        epistemic: Epistemic = Epistemic.OBSERVED,
        confidence: Optional[float] = None,
        note: str = "",
    ) -> "Series":
        self.observations.append(
            Observation(ref_date, pub_ts, value, source, epistemic, confidence, note)
        )
        self._sorted = False
        return self

    def extend(self, obs: Iterable[Observation]) -> "Series":
        self.observations.extend(obs)
        self._sorted = False
        return self

    def _ensure_sorted(self) -> None:
        if not self._sorted:
            self.observations.sort(key=lambda o: (o.pub_ts, o.ref_date))
            self._sorted = True

    def asof(self, when: _dt.datetime, *, strict_staleness: bool = True) -> Optional[Observation]:
        """Latest observation knowable at ``when``.

        Returns ``None`` when nothing had been published yet -- callers must treat
        that as missing coverage, not as a neutral reading.
        """
        self._ensure_sorted()
        pub_keys = [o.pub_ts for o in self.observations]
        cut = bisect.bisect_right(pub_keys, when)
        if cut == 0:
            return None
        visible = self.observations[:cut]
        best = max(visible, key=lambda o: (o.ref_date, o.pub_ts))
        if strict_staleness and self.max_staleness_days is not None:
            age = (when.date() - best.ref_date).days
            if age > self.max_staleness_days:
                raise StaleDataError(
                    f"{self.series_id}: freshest reading is {age}d old at {when.date()} "
                    f"(tolerance {self.max_staleness_days}d)"
                )
        return best

    def history(self, when: _dt.datetime, lookback: int) -> list[Observation]:
        """The ``lookback`` most recent distinct-``ref_date`` values knowable at ``when``.

        Used by normalisers that need a distribution (percentile ranks, z-scores)
        rather than a level. Deduplicates revisions by keeping, for each
        ``ref_date``, the latest vintage published on or before ``when``.
        """
        self._ensure_sorted()
        pub_keys = [o.pub_ts for o in self.observations]
        cut = bisect.bisect_right(pub_keys, when)
        latest_by_ref: dict[_dt.date, Observation] = {}
        for o in self.observations[:cut]:
            prior = latest_by_ref.get(o.ref_date)
            if prior is None or o.pub_ts >= prior.pub_ts:
                latest_by_ref[o.ref_date] = o
        ordered = [latest_by_ref[k] for k in sorted(latest_by_ref)]
        return ordered[-lookback:] if lookback > 0 else ordered

    def __len__(self) -> int:
        return len(self.observations)

    def __iter__(self) -> Iterator[Observation]:
        self._ensure_sorted()
        return iter(self.observations)


@dataclass
class DataStore:
    """Named collection of series; the only thing signal code is handed."""

    series: dict[str, Series] = field(default_factory=dict)

    def register(self, s: Series) -> Series:
        if s.series_id in self.series:
            raise KeyError(f"duplicate series_id {s.series_id!r}")
        self.series[s.series_id] = s
        return s

    def get(self, series_id: str) -> Optional[Series]:
        return self.series.get(series_id)

    def require(self, series_id: str) -> Series:
        s = self.series.get(series_id)
        if s is None:
            raise KeyError(
                f"series {series_id!r} is not wired; see docs/DATA_REQUIREMENTS.md "
                f"for its source and PIT availability"
            )
        return s

    def coverage(self, series_ids: Sequence[str], when: _dt.datetime) -> float:
        """Fraction of the requested series that have any knowable value at ``when``."""
        if not series_ids:
            return 0.0
        have = 0
        for sid in series_ids:
            s = self.series.get(sid)
            if s is None:
                continue
            try:
                if s.asof(when, strict_staleness=False) is not None:
                    have += 1
            except StaleDataError:  # pragma: no cover - defensive
                continue
        return have / len(series_ids)
