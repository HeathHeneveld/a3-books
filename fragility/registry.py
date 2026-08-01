"""Signal registry.

Every signal is declared with four things that are usually left implicit:

``lead_time_days``
    The horizon over which the signal claims to carry information. This is not
    documentation -- it sizes the embargo in the purged cross-validation, so a
    signal that claims a 120-day lead is *tested* against a 120-day embargo and
    cannot borrow information from adjacent folds.

``falsifier``
    The observation that would make the signal wrong. A signal that cannot state
    one is not a signal, it is a narrative, and :func:`Registry.register` rejects
    it.

``series_ids``
    Exact data dependencies, so missing coverage is attributable to a named feed
    rather than showing up as a vague shrug in the output.

``prior_weight``
    Starting weight *before* analog training. Weights are fit on the analog set
    only (see :mod:`fragility.backtest.episodes`); NDX episodes are held out.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Sequence

from .contracts import DataStore, Epistemic, StaleDataError
from .normalize import Normalizer

__all__ = ["Layer", "Signal", "Registry", "SignalReading"]


class Layer(str, Enum):
    NDX_REGIME = "ndx_regime"          # Layer 1: index-structural mechanics
    PHYSICAL = "physical"              # Layer 2: AI-infra physical stack
    MEMORY = "memory"                  # Layer 3: memory cycle (MU-dominant)
    FINANCING = "financing"            # funding layer -- highest prior
    NOVEL = "novel"                    # CFI + bottleneck-relief diffusion


# Layer priors. The financing layer carries the highest weight because capex
# cycles terminate at the funding layer, not the demand layer: the 1999-2001
# telecom build, the 2014-16 shale build and the 2011/2018 China solar builds all
# broke when external financing repriced, in each case while reported demand was
# still growing. This is a prior, not a fitted value -- the analog training stage
# is allowed to move it, and :func:`fragility.aggregate.layer_weights` records
# both the prior and the fitted weight so the shift is inspectable.
LAYER_PRIOR: dict[Layer, float] = {
    Layer.FINANCING: 0.30,
    Layer.NOVEL: 0.25,
    Layer.PHYSICAL: 0.20,
    Layer.MEMORY: 0.15,
    Layer.NDX_REGIME: 0.10,
}


@dataclass(frozen=True, slots=True)
class SignalReading:
    """One signal's evaluation at one instant."""

    signal_id: str
    layer: Layer
    value: Optional[float]           # [0,1], None when uncomputable
    epistemic: Epistemic
    confidence: float
    reason: str = ""                 # why missing, when value is None

    @property
    def observed(self) -> bool:
        return self.value is not None


@dataclass(frozen=True)
class Signal:
    signal_id: str
    layer: Layer
    description: str
    series_ids: tuple[str, ...]
    normalizer: Normalizer
    lead_time_days: int
    falsifier: str
    prior_weight: float = 1.0
    epistemic: Epistemic = Epistemic.OBSERVED
    # Combine multiple series into one reading; default takes the mean of the
    # per-series normalised values that are computable.
    combine: Optional[Callable[[Sequence[float]], float]] = None

    def evaluate(self, store: DataStore, when: _dt.datetime) -> SignalReading:
        parts: list[float] = []
        missing: list[str] = []
        for sid in self.series_ids:
            s = store.get(sid)
            if s is None:
                missing.append(f"{sid}: not wired")
                continue
            try:
                v = self.normalizer(s, when)
            except StaleDataError as exc:
                missing.append(f"{sid}: stale ({exc})")
                continue
            if v is None:
                missing.append(f"{sid}: insufficient history at {when.date()}")
            else:
                parts.append(v)

        if not parts:
            return SignalReading(
                self.signal_id, self.layer, None, self.epistemic,
                0.0, reason="; ".join(missing) or "no series",
            )

        combiner = self.combine or (lambda xs: sum(xs) / len(xs))
        value = float(min(1.0, max(0.0, combiner(parts))))
        # Confidence degrades with partial coverage: a signal built from one of
        # four inputs is not the same claim as one built from four of four.
        coverage = len(parts) / len(self.series_ids)
        confidence = self.epistemic.default_confidence * coverage
        reason = "" if not missing else "partial: " + "; ".join(missing)
        return SignalReading(
            self.signal_id, self.layer, value, self.epistemic, confidence, reason
        )


@dataclass
class Registry:
    signals: dict[str, Signal] = field(default_factory=dict)

    def register(self, sig: Signal) -> Signal:
        if not sig.falsifier or not sig.falsifier.strip():
            raise ValueError(
                f"{sig.signal_id}: a signal without a falsifier is a narrative; "
                f"state what observation would make it wrong"
            )
        if sig.lead_time_days <= 0:
            raise ValueError(
                f"{sig.signal_id}: lead_time_days must be positive -- it sizes the "
                f"CV embargo, and a zero embargo invalidates the backtest"
            )
        if sig.signal_id in self.signals:
            raise KeyError(f"duplicate signal_id {sig.signal_id!r}")
        self.signals[sig.signal_id] = sig
        return sig

    def by_layer(self, layer: Layer) -> list[Signal]:
        return [s for s in self.signals.values() if s.layer is layer]

    def max_lead_time(self) -> int:
        """Embargo length for purged CV: the longest claimed lead in the model."""
        return max((s.lead_time_days for s in self.signals.values()), default=0)

    def all_series_ids(self) -> list[str]:
        out: set[str] = set()
        for s in self.signals.values():
            out.update(s.series_ids)
        return sorted(out)

    def evaluate_all(self, store: DataStore, when: _dt.datetime) -> list[SignalReading]:
        return [s.evaluate(store, when) for s in self.signals.values()]
