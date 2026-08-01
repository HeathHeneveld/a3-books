"""Aggregation of signal readings into the fragility state.

Design commitments, in order of how much they change the output:

**Continuous state, never a binary.** The output is a number in [0,1] plus an
uncertainty interval. Nothing in this module thresholds. Thresholding happens in
:mod:`fragility.ladder`, where each crossing is priced, and even there the result
is a position adjustment rather than a call.

**Concordance amplification.** Layers are combined in logit space with an extra
term for *breadth of agreement*. Five layers each mildly elevated is a materially
worse state than one layer extremely elevated with the rest calm, because layers
are near-independent by construction -- their simultaneous elevation has no
common cause other than the cycle. A weighted mean cannot express that; this is
the same insight as the bottleneck-relief diffusion index, applied one level up.

**Missing data is never neutral.** A signal with no observations is excluded and
tracked. If observed weight falls below ``min_coverage``, no point estimate is
emitted at all -- only the interval spanning every value the missing signals
could take. A model that reports 0.5 when it knows nothing is indistinguishable
from one that reports 0.5 because it has looked and found balance, and those two
states justify opposite actions.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from .contracts import DataStore
from .registry import LAYER_PRIOR, Layer, Registry, SignalReading

__all__ = ["LayerScore", "FragilityState", "Aggregator"]

_EPS = 1e-6


def _logit(p: float) -> float:
    p = min(1.0 - _EPS, max(_EPS, p))
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True, slots=True)
class LayerScore:
    layer: Layer
    value: Optional[float]
    coverage: float                # observed weight / total weight in this layer
    contributors: tuple[tuple[str, float], ...]   # (signal_id, weighted contribution)


@dataclass(frozen=True, slots=True)
class FragilityState:
    asof: _dt.datetime
    value: Optional[float]         # None when coverage is below the gate
    lower: float
    upper: float
    coverage: float
    layers: tuple[LayerScore, ...]
    top_contributors: tuple[tuple[str, float], ...]
    missing: tuple[tuple[str, str], ...]   # (signal_id, reason)
    notes: tuple[str, ...] = ()

    @property
    def emitted(self) -> bool:
        return self.value is not None

    def describe(self) -> str:
        head = (
            f"fragility {self.value:.3f}  [{self.lower:.3f}, {self.upper:.3f}]"
            if self.emitted
            else f"fragility NOT EMITTED  interval [{self.lower:.3f}, {self.upper:.3f}]"
        )
        lines = [f"{self.asof:%Y-%m-%d}  {head}  coverage={self.coverage:.0%}"]
        for ls in self.layers:
            v = "  n/a" if ls.value is None else f"{ls.value:.3f}"
            lines.append(f"  {ls.layer.value:<12} {v}   coverage={ls.coverage:.0%}")
        if self.top_contributors:
            lines.append("  top contributors:")
            for sid, c in self.top_contributors:
                lines.append(f"    {sid:<44} {c:+.4f}")
        if self.missing:
            lines.append(f"  missing ({len(self.missing)}):")
            for sid, why in self.missing[:8]:
                lines.append(f"    {sid:<44} {why}")
            if len(self.missing) > 8:
                lines.append(f"    ... and {len(self.missing) - 8} more")
        for n in self.notes:
            lines.append(f"  ! {n}")
        return "\n".join(lines)


@dataclass
class Aggregator:
    registry: Registry
    layer_weights: Mapping[Layer, float] = field(default_factory=lambda: dict(LAYER_PRIOR))
    # Concordance coefficient. Fitted on the analog set; 0.0 reduces the model to
    # a plain weighted mean in logit space, which is the honest default before
    # any fitting has happened.
    concordance_lambda: float = 0.0
    min_coverage: float = 0.60

    def _layer_score(self, layer: Layer, readings: Sequence[SignalReading]) -> LayerScore:
        sigs = {s.signal_id: s for s in self.registry.by_layer(layer)}
        num = den = 0.0
        total_w = 0.0
        contribs: list[tuple[str, float]] = []
        for r in readings:
            sig = sigs.get(r.signal_id)
            if sig is None:
                continue
            total_w += sig.prior_weight
            if r.value is None:
                continue
            w = sig.prior_weight * max(0.0, min(1.0, r.confidence))
            num += w * r.value
            den += w
            contribs.append((r.signal_id, w * r.value))
        if den <= 0:
            return LayerScore(layer, None, 0.0, ())
        contribs.sort(key=lambda kv: kv[1], reverse=True)
        # Normalise contributions to sum to the layer score for interpretability.
        scaled = tuple((sid, c / den) for sid, c in contribs)
        return LayerScore(layer, num / den, den / total_w if total_w else 0.0, scaled)

    def combine(self, layers: Sequence[LayerScore]) -> Optional[float]:
        present = [ls for ls in layers if ls.value is not None]
        if not present:
            return None
        wsum = sum(self.layer_weights.get(ls.layer, 0.0) for ls in present)
        if wsum <= 0:
            return None
        z = sum(self.layer_weights.get(ls.layer, 0.0) * _logit(ls.value) for ls in present) / wsum

        # Concordance: how one-sided is the panel, scaled by typical magnitude.
        # All layers at 0.5 -> term is 0 and the state is 0.5 regardless of lambda.
        frac_elevated = sum(1 for ls in present if ls.value > 0.5) / len(present)
        mean_abs = sum(abs(_logit(ls.value)) for ls in present) / len(present)
        concordance = (2.0 * frac_elevated - 1.0) * mean_abs
        return _sigmoid(z + self.concordance_lambda * concordance)

    def _bound(self, layers: Sequence[LayerScore], readings: Sequence[SignalReading], fill: float) -> float:
        """Recompute the state imputing every missing signal at ``fill``."""
        patched: list[LayerScore] = []
        for ls in layers:
            sigs = self.registry.by_layer(ls.layer)
            by_id = {r.signal_id: r for r in readings}
            num = den = 0.0
            for sig in sigs:
                r = by_id.get(sig.signal_id)
                if r is not None and r.value is not None:
                    w = sig.prior_weight * max(0.0, min(1.0, r.confidence))
                    num += w * r.value
                    den += w
                else:
                    w = sig.prior_weight
                    num += w * fill
                    den += w
            patched.append(LayerScore(ls.layer, (num / den) if den > 0 else fill, 1.0, ()))
        v = self.combine(patched)
        return fill if v is None else v

    def evaluate(self, store: DataStore, when: _dt.datetime) -> FragilityState:
        readings = self.registry.evaluate_all(store, when)
        layers = [self._layer_score(l, readings) for l in Layer]

        total_w = sum(s.prior_weight for s in self.registry.signals.values())
        obs_w = sum(
            self.registry.signals[r.signal_id].prior_weight
            for r in readings if r.value is not None
        )
        coverage = obs_w / total_w if total_w > 0 else 0.0

        lower = self._bound(layers, readings, 0.0)
        upper = self._bound(layers, readings, 1.0)
        point = self.combine(layers)

        notes: list[str] = []
        emitted: Optional[float] = point
        if coverage < self.min_coverage:
            emitted = None
            notes.append(
                f"coverage {coverage:.0%} below gate {self.min_coverage:.0%}: no point "
                f"estimate emitted. The interval below spans every value the unwired "
                f"signals could produce; it is not a confidence interval."
            )
        if self.concordance_lambda == 0.0:
            notes.append(
                "concordance_lambda is 0 (unfitted): layers are combined as a plain "
                "weighted mean, with no credit for breadth of agreement."
            )

        all_contribs: list[tuple[str, float]] = []
        for ls in layers:
            lw = self.layer_weights.get(ls.layer, 0.0)
            all_contribs += [(sid, c * lw) for sid, c in ls.contributors]
        all_contribs.sort(key=lambda kv: kv[1], reverse=True)

        missing = tuple(
            (r.signal_id, r.reason or "no data") for r in readings if r.value is None
        )
        return FragilityState(
            asof=when,
            value=emitted,
            lower=min(lower, upper),
            upper=max(lower, upper),
            coverage=coverage,
            layers=tuple(layers),
            top_contributors=tuple(all_contribs[:5]),
            missing=missing,
            notes=tuple(notes),
        )
