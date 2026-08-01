"""Evidence-scored fragility snapshot, as of 2026-08-01.

This module exists because the full 66-series model is not wired. Rather than
report nothing, it scores each signal directly from *published, sourced*
observations gathered on 2026-08-01, and runs those scores through the same
:class:`~fragility.aggregate.Aggregator` the wired model would use -- same layer
priors, same logit combination, same concordance term, same coverage accounting.

What is different from the wired model, and matters:

* **Scores are judgemental mappings of evidence onto [0,1]**, not percentile
  ranks against the signal's own history. There is no trailing distribution, so
  there is no way to say "this reading is in its 92nd percentile". Each score
  below carries the observation it rests on and an epistemic tag.
* **No point-in-time discipline.** Every figure is as-reported today. For the
  market prices that is harmless (prices are not restated); for the capex,
  spread and share figures it is not, and a backtest built this way would be
  contaminated. This is a *snapshot*, not a backtest observation.
* **Roughly half the model is unobserved** and is recorded as missing rather
  than imputed, so the coverage number is real.

Run: ``python -m fragility.snapshot_2026_08``
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Optional

from .aggregate import Aggregator, LayerScore
from .contracts import Epistemic
from .model import build_registry
from .registry import LAYER_PRIOR, Layer

ASOF = _dt.date(2026, 8, 1)


@dataclass(frozen=True, slots=True)
class Scored:
    signal_id: str
    layer: Layer
    score: Optional[float]          # None = not observed
    epistemic: Epistemic
    evidence: str
    source: str = ""


# ---------------------------------------------------------------------------
# Market marks. Prices are not restated, so these are the one class of input
# here that is genuinely point-in-time.
# ---------------------------------------------------------------------------
MARKS = {
    "NDX":  dict(last=28_274.20, peak=30_660.0, peak_date="2026-06-02", asof="2026-07-31"),
    "SOX":  dict(last=None,      peak=None,     peak_date="2026-06-22", dd=-0.24, asof="2026-07-28"),
    "MU":   dict(last=823.03,    peak=1_255.00, peak_date="2026-06-25", low52=103.38, asof="2026-07-31"),
    "MRVL": dict(last=183.30,    peak=329.88,   peak_date=None,         low52=61.44,  asof="2026-07-31"),
    "COHR": dict(last=299.38,    peak=439.77,   peak_date=None,         low52=84.48,  asof="2026-07-15"),
}


def drawdowns() -> dict[str, float]:
    out: dict[str, float] = {}
    for k, m in MARKS.items():
        if m.get("dd") is not None:
            out[k] = m["dd"]
        elif m.get("last") and m.get("peak"):
            out[k] = m["last"] / m["peak"] - 1.0
    return out


SCORES: tuple[Scored, ...] = (
    # ------------------------- Layer 1: NDX regime -------------------------
    Scored(
        "ndx.breadth_divergence", Layer.NDX_REGIME, 0.92, Epistemic.OBSERVED,
        "S&P 500 ex-AI printed a fresh all-time high in the same week NDX fell "
        "~7.8% from its 2 Jun peak of 30,660 and SOX fell 24% from its 22 Jun peak "
        "into a bear market. This is the maximum-divergence configuration the "
        "signal is built to detect: the non-AI half is not merely holding up, it "
        "is making highs while the AI half breaks.",
        "Bloomberg/FNN 28 Jul 2026; Zschaepitz",
    ),
    Scored(
        "ndx.concentration_aggregate_weight", Layer.NDX_REGIME, 0.70, Epistemic.INFERRED,
        "AI cohort weight remains historically extreme but is now falling as the "
        "cohort de-rates. Level high, direction of change now negative -- which is "
        "the passive bid reversing, not concentration risk abating.",
        "inferred from index vs cohort moves; exact weights not verified",
    ),
    Scored(
        "ndx.levered_etf_rebalance_notional", Layer.NDX_REGIME, 0.80, Epistemic.INFERRED,
        "MU printed a -5.90% single session on 31 Jul. Levered and single-stock "
        "levered ETF rebalance notional scales with the square of the move, so "
        "amplification is mechanically elevated. AUM/ADV figures not obtained.",
        "inferred; issuer AUM files not retrieved",
    ),
    Scored(
        "ndx.implied_correlation_dispersion", Layer.NDX_REGIME, 0.55, Epistemic.INFERRED,
        "Dispersion is extreme (ex-AI at highs, AI in bear market). But low-implied-"
        "correlation-with-high-dispersion is the PRE-break setup, and the break has "
        "already begun -- this signal has largely discharged its information. Scored "
        "mid, deliberately, rather than high.",
        "inferred; COR1M/COR3M not retrieved",
    ),
    Scored("ndx.dealer_gamma_skew", Layer.NDX_REGIME, None, Epistemic.OBSERVED,
           "Not observed.", ""),
    Scored("ndx.distance_to_special_rebalance", Layer.NDX_REGIME, None, Epistemic.OBSERVED,
           "Registered at weight 0.0 -- methodology thresholds unverified.", ""),

    # ------------------------- Layer 2: physical ---------------------------
    Scored(
        "phys.hbm_second_source", Layer.PHYSICAL, 0.90, Epistemic.OBSERVED,
        "FIRED. Samsung reached HBM4 mass production in Feb 2026 on 10nm-class 1c "
        "at 11.7 Gb/s, clearing NVIDIA's 10 Gb/s requirement. This is the single "
        "highest-impact relief tell for this book: qualified second-source supply "
        "at the customer that sets HBM pricing power.",
        "Seoul Economic Daily 30 Jul 2026; Silicon Analysts",
    ),
    Scored(
        "phys.optical_price_erosion", Layer.PHYSICAL, 0.30, Epistemic.OBSERVED,
        "NOT firing. COHR closed +5.92% on 31 Jul on strong optical transceiver "
        "demand for AI infrastructure. No evidence of accelerating per-gigabit "
        "price erosion or share loss to Innolight/Eoptolink in the current data.",
        "TradingKey 31 Jul 2026",
    ),
    Scored("phys.cowos_capacity_relief", Layer.PHYSICAL, None, Epistemic.OBSERVED, "Not observed.", ""),
    Scored("phys.test_capacity_inflection", Layer.PHYSICAL, None, Epistemic.OBSERVED, "Not observed.", ""),
    Scored("phys.substrate_utilisation", Layer.PHYSICAL, None, Epistemic.OBSERVED, "Not observed.", ""),
    Scored("phys.power_constraint_relief", Layer.PHYSICAL, None, Epistemic.OBSERVED, "Not observed.", ""),
    Scored("phys.foundry_leadtime", Layer.PHYSICAL, None, Epistemic.OBSERVED, "Not observed.", ""),

    # ------------------------- Layer 3: memory -----------------------------
    Scored(
        "mem.hbm_cannibalisation_reversal", Layer.MEMORY, 0.20, Epistemic.OBSERVED,
        "NOT firing -- the strongest disconfirming evidence in the whole snapshot. "
        "HBM is still taking wafer share, not giving it back: ~23% of DRAM wafers "
        "in 2026 vs 19% in 2025, with HBM-dedicated capacity +29% against commodity "
        "DRAM +10%. The wafer diversion that has kept conventional DRAM tight is "
        "still intensifying.",
        "Silicon Analysts 2026 capacity analysis",
    ),
    Scored(
        "mem.hbm_pricing_and_terms", Layer.MEMORY, 0.45, Epistemic.INFERRED,
        "Mixed. HBM4 ASP is projected to RISE to ~$3.52/Gb next year from $1.61/Gb "
        "today, i.e. pricing is not breaking. Against that, MU stating HBM is "
        "'completely sold out through 2026' is the canonical peak-tightness "
        "statement, and take-or-pay/prepayment terms are not observable here.",
        "Seoul Economic Daily; MU May-quarter commentary",
    ),
    Scored(
        "mem.supply_growth_vs_demand", Layer.MEMORY, 0.55, Epistemic.INFERRED,
        "HSBC puts the 2026 HBM supply deficit near 8% -- still a deficit. But the "
        "capacity being added (+29% HBM, +10% commodity) is the supply that lands "
        "18-24 months out regardless of demand. Tight now, committed oversupply later.",
        "HSBC mid-2026 estimate via Silicon Analysts",
    ),
    Scored("mem.contract_spot_spread", Layer.MEMORY, None, Epistemic.OBSERVED, "Not observed.", ""),
    Scored("mem.inventory_days", Layer.MEMORY, None, Epistemic.OBSERVED, "Not observed.", ""),

    # ------------------------- Financing -----------------------------------
    Scored(
        "fin.neocloud_funding_stress", Layer.FINANCING, 0.95, Epistemic.OBSERVED,
        "CoreWeave 5y CDS at 855bp, implying roughly a 50% chance of default within "
        "five years, on total debt around 739x equity. The collateral-value "
        "assumption underpinning GPU-backed lending is being repriced in public.",
        "CNBC 24/26 Jul 2026; Tunguz",
    ),
    Scored(
        "fin.ai_issuer_credit_spreads", Layer.FINANCING, 0.92, Epistemic.OBSERVED,
        "Oracle 5y CDS at a multi-year high, reported at levels comparable to 2008, "
        "against ~500% debt-to-equity. ORCL CDS has become the market's proxy for "
        "AI debt risk.",
        "Sigmance; CNBC 26 Jul 2026",
    ),
    Scored(
        "fin.external_funding_gap", Layer.FINANCING, 0.90, Epistemic.OBSERVED,
        "The core measure, and it has tripled in 18 months: incremental annual debt "
        "as a share of hyperscaler capex went from 9% in FY24 to 32% LTM by mid-2026, "
        "with the group on track to spend more on capex than it generates in free "
        "cash flow next year. The build is now externally funded at scale.",
        "FactSet Insight; Sage Advisory",
    ),
    Scored(
        "fin.datacenter_abs_cmbs", Layer.FINANCING, 0.80, Epistemic.INFERRED,
        "Corporate borrowing costs for AI issuers rising and bond-market anxiety over "
        "AI capex budgets reported directly. DC ABS/CMBS spread and issuance-velocity "
        "series not obtained, so this is the weakest-supported financing score.",
        "CNBC 24/26 Jul 2026",
    ),
    Scored("fin.private_credit_marks", Layer.FINANCING, None, Epistemic.OBSERVED, "Not observed.", ""),

    # ------------------------- Novel ---------------------------------------
    Scored(
        "novel.circular_funding", Layer.NOVEL, 0.95, Epistemic.OBSERVED,
        "The reflexive configuration, explicitly. Over $800bn of arrangements in "
        "which vendors fund customers who buy the vendor's product; NVIDIA alone has "
        "announced $540bn+ of such deals this year, and on 27 Jul was reported "
        "weighing a guarantee of up to $250bn on OpenAI's datacenter leases. "
        "Circularity is RISING at the same moment external cash funding is "
        "deteriorating (see financing layer) -- which is the divergence the index "
        "is built to catch, not merely a high level. The market is now drawing the "
        "Nortel/telecom vendor-financing comparison itself.",
        "Bloomberg 27 Jul 2026; Axios 27 Jul 2026",
    ),
    Scored(
        "novel.bottleneck_relief_diffusion", Layer.NOVEL, 0.25, Epistemic.OBSERVED,
        "LOW, and this is the pivotal disconfirming reading. Of the seven tracked "
        "physical constraints, exactly ONE is confirmed easing (Samsung HBM4 "
        "qualification). Optical pricing is not eroding; HBM wafer cannibalisation "
        "is still intensifying; HBM remains in ~8% deficit. Breadth of relief is the "
        "variant perception, and it is absent. One constraint easing is "
        "idiosyncratic -- by this index's own construction, that is not a cycle turn.",
        "composite of the Layer-2 tells above",
    ),
)


def build_layer_scores(scores=SCORES) -> tuple[list[LayerScore], float, list[str]]:
    """Aggregate signal scores into layer scores, weighting by registry priors."""
    reg = build_registry()
    by_layer: dict[Layer, list[tuple[str, float, float]]] = {}
    total_w = 0.0
    obs_w = 0.0
    missing: list[str] = []

    for sc in scores:
        sig = reg.signals.get(sc.signal_id)
        if sig is None:
            raise KeyError(f"{sc.signal_id} is not a registered signal")
        total_w += sig.prior_weight
        if sc.score is None:
            missing.append(sc.signal_id)
            continue
        conf = sc.epistemic.default_confidence
        w = sig.prior_weight * conf
        obs_w += sig.prior_weight
        by_layer.setdefault(sc.layer, []).append((sc.signal_id, sc.score, w))

    layers: list[LayerScore] = []
    for layer in Layer:
        parts = by_layer.get(layer, [])
        if not parts:
            layers.append(LayerScore(layer, None, 0.0, ()))
            continue
        den = sum(w for _, _, w in parts)
        val = sum(s * w for _, s, w in parts) / den
        layer_total = sum(x.prior_weight for x in reg.by_layer(layer))
        observed = sum(
            reg.signals[sid].prior_weight for sid, _, _ in parts
        )
        contribs = tuple(sorted(
            ((sid, s * w / den) for sid, s, w in parts),
            key=lambda kv: kv[1], reverse=True,
        ))
        layers.append(LayerScore(layer, val, observed / layer_total if layer_total else 0.0, contribs))

    return layers, (obs_w / total_w if total_w else 0.0), missing


def main() -> int:
    reg = build_registry()
    agg = Aggregator(reg, layer_weights=dict(LAYER_PRIOR), concordance_lambda=0.0)
    layers, coverage, missing = build_layer_scores()

    print("=" * 78)
    print(f"FRAGILITY SNAPSHOT  as of {ASOF}   (evidence-scored, NOT point-in-time)")
    print("=" * 78)

    dd = drawdowns()
    print("\nMarks and drawdowns from peak")
    for k in ("NDX", "SOX", "MU", "MRVL", "COHR"):
        m = MARKS[k]
        last = f"{m['last']:>10,.2f}" if m.get("last") else "         -"
        peak = f"{m['peak']:>10,.2f}" if m.get("peak") else "         -"
        print(f"  {k:<5} last {last}  peak {peak}  drawdown {dd[k]:>7.1%}   (as of {m['asof']})")

    ndx_dd = dd["NDX"]
    print("\nRealised beta cascade (drawdown ratios, this episode)")
    print(f"  sleeve/NDX  (SOX proxy)   {dd['SOX']/ndx_dd:>5.2f}x")
    for k in ("MU", "MRVL", "COHR"):
        print(f"  {k}/NDX                  {dd[k]/ndx_dd:>5.2f}x    "
              f"{k}/sleeve {dd[k]/dd['SOX']:>5.2f}x")
    book_dd = (dd["MU"] + dd["MRVL"] + dd["COHR"]) / 3.0
    print(f"  equal-weight book/NDX     {book_dd/ndx_dd:>5.2f}x    "
          f"book/sleeve {book_dd/dd['SOX']:>5.2f}x")

    print("\nFragility state")
    composite = agg.combine(layers)
    print(f"  composite            {composite:.3f}")
    print(f"  signal-weight covered  {coverage:.0%}  ({len(missing)} signals unobserved)")
    for ls in layers:
        v = " n/a " if ls.value is None else f"{ls.value:.3f}"
        print(f"    {ls.layer.value:<12} {v}   layer coverage {ls.coverage:.0%}")

    print("\n  Top contributors (weighted, within layer):")
    allc: list[tuple[str, float]] = []
    for ls in layers:
        lw = LAYER_PRIOR.get(ls.layer, 0.0)
        allc += [(sid, c * lw) for sid, c in ls.contributors]
    for sid, c in sorted(allc, key=lambda kv: kv[1], reverse=True)[:5]:
        print(f"    {sid:<42} {c:+.4f}")

    print("\n  Unobserved:")
    for sid in missing:
        print(f"    {sid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
