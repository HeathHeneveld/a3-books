"""Assembly: build the full registry and run an evaluation.

The gate lives here. :func:`FragilityModel.evaluate` will produce an interval on
any amount of data, but it will not produce a point estimate until enough of the
model is actually wired -- and :func:`FragilityModel.readiness` reports exactly
what is missing, by feed, so the gap is a work list rather than a shrug.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Optional

from .aggregate import Aggregator, FragilityState
from .contracts import DataStore
from .registry import LAYER_PRIOR, Layer, Registry
from .signals import financing, memory, ndx, novel, physical

__all__ = ["build_registry", "FragilityModel", "Readiness"]


def build_registry() -> Registry:
    reg = Registry()
    ndx.register(reg)
    physical.register(reg)
    memory.register(reg)
    financing.register(reg)
    novel.register(reg)
    return reg


@dataclass(frozen=True, slots=True)
class Readiness:
    total_signals: int
    wired_signals: int
    total_series: int
    wired_series: int
    missing_series: tuple[str, ...]
    by_layer: dict[str, tuple[int, int]]     # layer -> (wired, total)

    @property
    def series_coverage(self) -> float:
        return self.wired_series / self.total_series if self.total_series else 0.0

    def describe(self) -> str:
        lines = [
            f"Signals wired: {self.wired_signals}/{self.total_signals}",
            f"Series wired:  {self.wired_series}/{self.total_series} "
            f"({self.series_coverage:.0%})",
        ]
        for layer, (w, t) in sorted(self.by_layer.items()):
            lines.append(f"  {layer:<12} {w}/{t}")
        if self.missing_series:
            lines.append(f"Unwired series ({len(self.missing_series)}):")
            for sid in self.missing_series:
                lines.append(f"  - {sid}")
        return "\n".join(lines)


@dataclass
class FragilityModel:
    registry: Registry = field(default_factory=build_registry)
    store: DataStore = field(default_factory=DataStore)
    aggregator: Optional[Aggregator] = None
    min_coverage: float = 0.60

    def __post_init__(self) -> None:
        if self.aggregator is None:
            self.aggregator = Aggregator(
                registry=self.registry,
                layer_weights=dict(LAYER_PRIOR),
                concordance_lambda=0.0,     # unfitted until analog training is run
                min_coverage=self.min_coverage,
            )

    def readiness(self) -> Readiness:
        needed = self.registry.all_series_ids()
        missing = [sid for sid in needed if self.store.get(sid) is None]
        wired_sigs = 0
        by_layer: dict[str, list[int]] = {}
        for sig in self.registry.signals.values():
            slot = by_layer.setdefault(sig.layer.value, [0, 0])
            slot[1] += 1
            if all(self.store.get(s) is not None for s in sig.series_ids):
                wired_sigs += 1
                slot[0] += 1
        return Readiness(
            total_signals=len(self.registry.signals),
            wired_signals=wired_sigs,
            total_series=len(needed),
            wired_series=len(needed) - len(missing),
            missing_series=tuple(missing),
            by_layer={k: (v[0], v[1]) for k, v in by_layer.items()},
        )

    def embargo_days(self) -> int:
        """Embargo for purged CV: the longest lead time any signal claims."""
        return self.registry.max_lead_time()

    def evaluate(self, when: _dt.datetime) -> FragilityState:
        assert self.aggregator is not None
        return self.aggregator.evaluate(self.store, when)
