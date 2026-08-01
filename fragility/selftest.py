"""End-to-end run on SYNTHETIC data.

Purpose: prove the pipeline computes -- PIT filtering, normalisation, layer
aggregation, coverage gating, beta cascade, ladder costing. It is a wiring test,
not a backtest.

The numbers this prints are generated from a deterministic random process. They
carry no information about any real market, and the output says so on every run.
"""

from __future__ import annotations

import datetime as _dt
import math
import random

from .aggregate import Aggregator
from .book import BookPosition, EquityLeg, OptionLeg, estimate_beta_cascade
from .contracts import DataStore, Epistemic, Series
from .ladder import cost_call_spread_conversion, basis_risk
from .model import FragilityModel, build_registry

BANNER = "=" * 78


def _synthetic_store(registry, end: _dt.date, n_days: int = 900, seed: int = 7) -> DataStore:
    """Fill every registered series with a random walk. Synthetic. Not market data."""
    rng = random.Random(seed)
    store = DataStore()
    for sid in registry.all_series_ids():
        s = Series(series_id=sid, unit="synthetic", higher_is_more_fragile=True)
        level = 100.0
        drift = rng.uniform(-0.0008, 0.0008)
        for k in range(n_days):
            d = end - _dt.timedelta(days=n_days - k)
            level *= math.exp(drift + rng.gauss(0, 0.012))
            # Publication lag of one day: the PIT filter must respect it.
            s.add(
                ref_date=d,
                pub_ts=_dt.datetime.combine(d + _dt.timedelta(days=1), _dt.time(12, 0)),
                value=level,
                source="SYNTHETIC/selftest",
                epistemic=Epistemic.SPECULATIVE,
                confidence=0.0,   # zero confidence: synthetic data must not look real
            )
        store.register(s)
    return store


def run_selftest() -> int:
    print(BANNER)
    print("SELFTEST -- SYNTHETIC DATA. Every number below is randomly generated.")
    print("It demonstrates that the pipeline computes. It says nothing about markets.")
    print(BANNER)

    end = _dt.date(2026, 8, 1)
    when = _dt.datetime.combine(end, _dt.time(16, 0))
    reg = build_registry()
    store = _synthetic_store(reg, end)

    # ---- 1. PIT discipline ------------------------------------------------
    print("\n[1] Point-in-time filtering")
    sid = reg.all_series_ids()[0]
    s = store.require(sid)
    early = _dt.datetime(2025, 6, 1, 12, 0)
    o_now, o_early = s.asof(when), s.asof(early)
    print(f"  {sid}")
    print(f"    asof {when:%Y-%m-%d} -> ref {o_now.ref_date}  value {o_now.value:.3f}")
    print(f"    asof {early:%Y-%m-%d} -> ref {o_early.ref_date}  value {o_early.value:.3f}")
    assert o_early.ref_date < o_now.ref_date
    print("    OK: the earlier query cannot see later vintages.")

    # ---- 2. Full evaluation ----------------------------------------------
    print("\n[2] Fragility state (synthetic inputs)")
    model = FragilityModel(registry=reg, store=store)
    state = model.evaluate(when)
    for line in state.describe().splitlines():
        print("  " + line)

    # ---- 3. Coverage gate -------------------------------------------------
    print("\n[3] Coverage gate")
    thin = DataStore()
    for sid in reg.all_series_ids()[:6]:
        thin.register(store.require(sid))
    thin_model = FragilityModel(registry=reg, store=thin)
    thin_state = thin_model.evaluate(when)
    print(f"  wired {len(thin.series)}/{len(reg.all_series_ids())} series -> "
          f"coverage {thin_state.coverage:.0%}")
    print(f"  point estimate emitted: {thin_state.emitted}   "
          f"interval [{thin_state.lower:.3f}, {thin_state.upper:.3f}]")
    assert not thin_state.emitted, "gate must suppress the point estimate on thin data"
    print("  OK: no point estimate on insufficient coverage.")

    # ---- 4. Beta cascade --------------------------------------------------
    print("\n[4] Beta cascade (synthetic returns)")
    rng = random.Random(11)
    ndx_r = [rng.gauss(0, 0.010) for _ in range(120)]
    sleeve_r = [1.7 * r + rng.gauss(0, 0.006) for r in ndx_r]
    book_r = [1.9 * r + rng.gauss(0, 0.008) for r in sleeve_r]
    bc = estimate_beta_cascade(ndx_r, sleeve_r, book_r, _dt.date(2026, 2, 1), end)
    print(f"  sleeve/NDX  = {bc.sleeve_to_ndx:.2f} (se {bc.sleeve_to_ndx_se:.3f})")
    print(f"  book/sleeve = {bc.book_to_sleeve:.2f} (se {bc.book_to_sleeve_se:.3f})")
    print(f"  book/NDX    = {bc.book_to_ndx:.2f}")
    print(f"  exceeds 1.5x prior at 2se: {bc.exceeds_prior()}")

    # ---- 5. Option elasticity and ladder rung 1 ---------------------------
    print("\n[5] Option elasticity and rung-1 cost")
    print("  Inputs below are ILLUSTRATIVE PLACEHOLDERS, not MU market data.")
    spot, vol, nav = 100.0, 0.45, 10_000_000.0
    expiry = _dt.date(2027, 12, 17)
    leg = OptionLeg("MU", 45.0, expiry, contracts=100, spot=spot, vol=vol)
    g = leg.greeks(end)
    print(f"    45c: price {g.price:.2f}  delta {g.delta:.3f}  "
          f"elasticity {g.elasticity(spot):.2f}x")
    for drift in (0.00, 0.08, 0.15):
        rc = cost_call_spread_conversion(leg, 140.0, end, nav, drift)
        print(f"    drift {drift:>5.0%} -> rung 1 = {rc.bps_per_year:7.1f} bps/yr "
              f"(premium ${rc.cash_today:,.0f})")
    print("    Note the drift sensitivity: at zero real-world drift the conversion is")
    print("    free by construction. The rung's cost IS the holder's upside view.")

    # ---- 6. Basis risk ----------------------------------------------------
    print("\n[6] Basis risk of a proxy hedge (synthetic)")
    hedge_r = [0.6 * r + rng.gauss(0, 0.011) for r in book_r]
    br = basis_risk(book_r, hedge_r)
    print(f"    hedge ratio {br['hedge_ratio']:.2f}   R2 {br['r_squared']:.2f}   "
          f"residual vol {br['residual_vol_annualised']:.1%}")
    print(f"    unhedged variance share: {br['unhedged_variance_share']:.0%}")

    print("\n" + BANNER)
    print("SELFTEST PASSED -- pipeline computes end to end.")
    print("NO REAL DATA WAS USED. No conclusion about any market follows from this.")
    print(BANNER)
    return 0
