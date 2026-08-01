"""Construction of the custom cap-weighted AI-infra sleeve index.

This is the object the signal must predict. NDX is only the hedging instrument;
the book lives or dies on the sleeve.

Two construction decisions carry most of the result and are therefore explicit
parameters rather than buried defaults:

**Buyers are excluded by default.** MSFT/GOOGL/AMZN/META/ORCL are the demand side
of the stack, and they are also roughly a third of NDX by weight. Including them
would drag the sleeve toward NDX and destroy the very divergence the model is
built to detect -- sleeve-versus-NDX beta would be mechanically pushed toward 1.
They are tracked as a separate demand-side index (:func:`buyer_index_weights`)
and used as an explanatory variable, not as sleeve constituents.

**Revenue-exposure weighting on top of market cap.** AVGO and TSM are AI-infra
suppliers, but AI is a fraction of each business; CSCO more so. Weighting by full
market cap would make the sleeve a mega-cap index with an AI label. Each
constituent therefore carries an ``ai_revenue_share`` haircut, which is itself a
PIT estimate and tagged accordingly.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

from .contracts import DataStore, Epistemic
from .signals.physical import NODES

__all__ = ["Constituent", "SleeveSpec", "SleeveIndex", "DEFAULT_SLEEVE"]

# Nodes that constitute the supply-side sleeve. 'buyers' is deliberately absent.
SUPPLY_NODES: tuple[str, ...] = (
    "compute_silicon", "memory", "foundry_packaging", "semicap",
    "substrates", "optical", "networking", "power_grid", "thermal",
)


@dataclass(frozen=True, slots=True)
class Constituent:
    ticker: str
    node: str
    # Fraction of revenue attributable to AI-infrastructure demand. PIT estimate;
    # for most names this is INFERRED from segment disclosure plus management
    # commentary, and it should be re-estimated each quarter, not set once.
    ai_revenue_share: float
    currency: str = "USD"
    epistemic: Epistemic = Epistemic.INFERRED

    def __post_init__(self) -> None:
        if not 0.0 <= self.ai_revenue_share <= 1.0:
            raise ValueError(f"{self.ticker}: ai_revenue_share must be in [0,1]")


@dataclass
class SleeveSpec:
    """Declarative sleeve definition. Weights are computed PIT, never stored."""

    constituents: tuple[Constituent, ...]
    # Cap any single name's weight. The sleeve exists to measure the complex, not
    # to be an NVDA tracker; uncapped cap-weighting would make it one.
    max_weight: float = 0.12
    # Floor on node representation so a whole layer cannot vanish from the index
    # after a drawdown in that layer -- which is when it matters most.
    min_node_weight: float = 0.02
    rebalance_freq_days: int = 63   # quarterly

    def tickers(self) -> tuple[str, ...]:
        return tuple(c.ticker for c in self.constituents)

    def by_node(self) -> dict[str, list[Constituent]]:
        out: dict[str, list[Constituent]] = {}
        for c in self.constituents:
            out.setdefault(c.node, []).append(c)
        return out


def _default_constituents() -> tuple[Constituent, ...]:
    """Sleeve membership from the Layer-2 node map.

    ``ai_revenue_share`` values are NOT set here. There is no defensible way to
    assign them without point-in-time segment data, and hard-coding plausible
    numbers would be exactly the fabrication this package refuses elsewhere.
    :func:`SleeveIndex.weights` raises until they are supplied.
    """
    out: list[Constituent] = []
    for node in SUPPLY_NODES:
        for t in NODES[node]:
            out.append(Constituent(ticker=t, node=node, ai_revenue_share=float("nan")))
    return tuple(out)


DEFAULT_SLEEVE = SleeveSpec(constituents=_default_constituents())


@dataclass
class SleeveIndex:
    """Computes PIT sleeve weights and levels from a data store.

    Required series per constituent:
      ``mktcap.<ticker>``       free-float market cap in USD
      ``px.<ticker>``           total-return price index in USD
      ``airev.<ticker>``        AI revenue share estimate, PIT, in [0,1]
    """

    spec: SleeveSpec
    store: DataStore

    def _series_ids(self) -> list[str]:
        ids: list[str] = []
        for c in self.spec.constituents:
            t = c.ticker.lower()
            ids += [f"mktcap.{t}", f"px.{t}", f"airev.{t}"]
        return ids

    def missing_series(self) -> list[str]:
        return [sid for sid in self._series_ids() if self.store.get(sid) is None]

    def weights(self, when: _dt.datetime) -> dict[str, float]:
        """AI-revenue-adjusted, capped, node-floored cap weights as of ``when``."""
        missing = self.missing_series()
        if missing:
            raise KeyError(
                f"sleeve cannot be constructed: {len(missing)} required series unwired "
                f"(first few: {missing[:5]}). See docs/DATA_REQUIREMENTS.md."
            )

        raw: dict[str, float] = {}
        for c in self.spec.constituents:
            t = c.ticker.lower()
            mc = self.store.require(f"mktcap.{t}").asof(when)
            sh = self.store.require(f"airev.{t}").asof(when)
            if mc is None or sh is None:
                continue      # not yet observable at `when`; excluded, not imputed
            raw[c.ticker] = max(0.0, mc.value * min(1.0, max(0.0, sh.value)))

        total = sum(raw.values())
        if total <= 0:
            raise ValueError(f"no observable sleeve constituents at {when}")
        w = {k: v / total for k, v in raw.items()}
        w = self._apply_cap(w)
        w = self._apply_node_floor(w)
        return w

    def _apply_cap(self, w: dict[str, float]) -> dict[str, float]:
        """Iterative capping: redistribute excess to uncapped names until stable."""
        cap = self.spec.max_weight
        w = dict(w)
        for _ in range(100):
            over = {k: v for k, v in w.items() if v > cap + 1e-12}
            if not over:
                break
            excess = sum(v - cap for v in over.values())
            under = {k: v for k, v in w.items() if v <= cap + 1e-12}
            under_total = sum(under.values())
            if under_total <= 0:
                break
            for k in over:
                w[k] = cap
            for k in under:
                w[k] += excess * (under[k] / under_total)
        return w

    def _apply_node_floor(self, w: dict[str, float]) -> dict[str, float]:
        floor = self.spec.min_node_weight
        node_of = {c.ticker: c.node for c in self.spec.constituents}
        by_node: dict[str, list[str]] = {}
        for t in w:
            by_node.setdefault(node_of[t], []).append(t)

        deficit = 0.0
        for node, members in by_node.items():
            nw = sum(w[t] for t in members)
            if 0 < nw < floor:
                scale = floor / nw
                for t in members:
                    w[t] *= scale
                deficit += floor - nw
        if deficit > 0:
            donors = {
                t: w[t] for node, members in by_node.items()
                for t in members if sum(w[m] for m in members) > floor
            }
            dt = sum(donors.values())
            if dt > 0:
                for t in donors:
                    w[t] -= deficit * (donors[t] / dt)
        total = sum(w.values())
        return {k: v / total for k, v in w.items()} if total > 0 else w

    def level(
        self,
        when: _dt.datetime,
        prior: _dt.datetime,
        weights: Optional[Mapping[str, float]] = None,
    ) -> float:
        """Return of the sleeve between ``prior`` and ``when``.

        Weights are taken as of ``prior`` -- the weights an investor could have
        held -- not as of ``when``, which would be a lookahead of exactly the kind
        that flatters a concentrated index during a drawdown.
        """
        w = dict(weights) if weights is not None else self.weights(prior)
        acc = 0.0
        used = 0.0
        for t, wt in w.items():
            s = self.store.get(f"px.{t.lower()}")
            if s is None:
                continue
            p0 = s.asof(prior)
            p1 = s.asof(when)
            if p0 is None or p1 is None or p0.value <= 0:
                continue
            acc += wt * (p1.value / p0.value - 1.0)
            used += wt
        if used <= 0:
            raise ValueError(f"no price coverage between {prior} and {when}")
        return acc / used      # renormalise over observable names


def buyer_index_weights(store: DataStore, when: _dt.datetime) -> dict[str, float]:
    """Cap-weighted demand-side index. Explanatory variable, not a sleeve member."""
    raw: dict[str, float] = {}
    for t in NODES["buyers"]:
        s = store.get(f"mktcap.{t.lower()}")
        if s is None:
            continue
        o = s.asof(when)
        if o is not None and o.value > 0:
            raw[t] = o.value
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()} if total > 0 else {}
