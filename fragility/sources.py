"""Source attribution and PIT availability for every required series.

One entry per series id in the registry; :mod:`fragility.tests.test_sources`
enforces that the mapping and the registry stay in sync, so a signal cannot be
added without saying where its data comes from.

``pit_risk`` is the field to read carefully. It grades how hard it is to obtain
this series *as it was known at the time* rather than as it is reported now:

``low``
    Vendor publishes vintages, or the series is a market price that is never
    restated. Usable in a backtest as-is.
``medium``
    Obtainable point-in-time with effort -- original filings, dated vendor
    reports, archived releases -- but the convenient modern source is restated.
``high``
    Routinely restated with no vintage archive, or assembled by hand from
    disclosures. Backtesting on the modern version will overstate performance,
    sometimes dramatically. Treat any result driven by these with suspicion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["SourceSpec", "SOURCES", "missing_sources", "by_pit_risk"]

PitRisk = Literal["low", "medium", "high"]


@dataclass(frozen=True, slots=True)
class SourceSpec:
    series_id: str
    source: str
    frequency: str
    pit_risk: PitRisk
    note: str = ""


def _s(sid: str, src: str, freq: str, risk: PitRisk, note: str = "") -> SourceSpec:
    return SourceSpec(sid, src, freq, risk, note)


SOURCES: dict[str, SourceSpec] = {s.series_id: s for s in [
    # ---------------- Layer 1: NDX regime ----------------
    _s("ndx.ai_cohort_weight_pct", "Nasdaq index files / Bloomberg NDX weights", "daily", "medium",
       "Requires the cohort definition to be frozen ex ante; redefining the cohort "
       "after the fact is a lookahead that will make this signal look prescient."),
    _s("ndx.pp_to_rebalance_trigger", "Derived from Nasdaq-100 methodology + daily weights", "daily", "high",
       "Methodology has been revised more than once. A PIT series must apply the rules "
       "in force on each date, not today's rules retroactively."),
    _s("etf.levered_rebal_notional_pct_adv.nvda", "ETF AUM (issuer daily files: ProShares, Direxion, GraniteShares, "
       "Tradr, T-Rex) x leverage factor / ADV", "daily", "medium",
       "Issuers publish daily AUM and holdings; ADV from any consolidated tape. Must "
       "include single-stock levered products, which are the fast-growing part."),
    _s("etf.levered_rebal_notional_pct_adv.avgo", "as above", "daily", "medium"),
    _s("etf.levered_rebal_notional_pct_adv.mu", "as above", "daily", "medium"),
    _s("etf.levered_rebal_notional_pct_adv.mrvl", "as above", "daily", "medium"),
    _s("ndx.ew_cw_ratio", "QQQE or computed equal-weight NDX vs NDX", "daily", "low"),
    _s("ndx.pct_above_200dma", "Computed from constituent prices with PIT membership", "daily", "medium",
       "Survivorship bias is the trap: use the membership list in force on each date, "
       "not current members' full history."),
    _s("ndx.ad_line_non_ai", "Computed; requires the same frozen cohort definition", "daily", "medium"),
    _s("cboe.cor3m", "CBOE COR3M", "daily", "low"),
    _s("cboe.cor1m", "CBOE COR1M", "daily", "low"),
    _s("ndx.realised_dispersion", "Computed from constituent returns", "daily", "low"),
    _s("ndx.dealer_gamma_notional", "OCC open interest + option chain; or SpotGamma/Menthor Q", "daily", "medium",
       "Vendor gamma estimates embed a dealer-positioning model that differs by vendor; "
       "pick one and keep it fixed, since switching mid-sample creates a phantom regime change."),
    _s("ndx.skew_term_slope", "Option chains: 25d skew at 1m vs 6m", "daily", "low"),

    # ---------------- Layer 2: physical stack ----------------
    _s("pkg.osat_outsourcing_orders_idx", "ASE (3711.TW) and AMKR monthly revenue + advanced-packaging "
       "segment commentary; TSMC capex calls", "monthly", "high",
       "Assembled by hand. Taiwan monthly revenue prints are timely and not restated, "
       "which makes them the most reliable component of this index."),
    _s("pkg.cowos_capacity_kwpm", "TSMC guidance, supply-chain checks (TrendForce, "
       "sell-side Asia hardware teams)", "quarterly", "high",
       "Estimates diverge widely between sources. Track the dispersion between "
       "estimates as well as the level -- widening dispersion is itself informative."),
    _s("mem.samsung_hbm_qual_status", "NVDA and Samsung disclosures; supply-chain reporting", "event", "high",
       "Encode as an ordinal state (0=not submitted .. 4=volume shipping), not a "
       "binary. The interesting information is in the intermediate states."),
    _s("mem.hbm_supplier_share_hhi", "TrendForce HBM share estimates", "quarterly", "medium"),
    _s("semicap.advantest_hbm_tester_bookings", "Advantest (6857.JP) quarterly orders by segment", "quarterly", "medium",
       "Japanese quarterly reporting; segment detail requires the supplementary deck."),
    _s("semicap.tel_hbm_related_orders", "Tokyo Electron (8035.JP) segment orders", "quarterly", "medium"),
    _s("sub.abf_utilisation", "Ibiden (4062.JP) and Shinko (6967.JP) capacity/utilisation disclosure", "quarterly", "medium"),
    _s("sub.abf_new_line_capacity_adds", "Ibiden/Shinko capex plans and line-start announcements", "event", "high",
       "Announcement dates and actual line-start dates diverge, often by quarters. Record "
       "both: the gap between announced and actual timing is itself a tightness signal."),
    _s("opt.800g_1600g_price_per_gbps", "LightCounting, Cignal AI; module-maker ASP disclosure", "quarterly", "high",
       "Vendor price surveys are revised. Archive each release on receipt -- there is "
       "no vintage service for these."),
    _s("opt.innolight_eoptolink_share", "Innolight (300308.SZ) and Eoptolink (300502.SZ) monthly/quarterly revenue", "quarterly", "medium",
       "Chinese A-share reporting; revenue is timely, share must be computed against "
       "a defined denominator that stays fixed."),
    _s("opt.cohr_datacom_backlog_months", "COHR filings and calls", "quarterly", "medium",
       "Direct read-through to a book position; worth reconstructing carefully."),
    _s("power.turbine_slot_lead_months", "GEV, Siemens Energy, MHI order books and calls", "quarterly", "high",
       "Derived from qualitative call commentary rather than a reported number. Encode "
       "the extraction rule once and apply it mechanically, or the series will drift "
       "with the reader's mood."),
    _s("power.transformer_switchgear_lead_months", "ETN, Hitachi Energy, Schneider commentary; EPC surveys", "quarterly", "high",
       "Same extraction-rule caveat as turbine slots. EPC survey vintages are rarely "
       "archived by the publisher, so archive on receipt."),
    _s("power.ercot_queue_velocity", "ERCOT interconnection queue (public, dated snapshots)", "monthly", "low",
       "ERCOT publishes dated queue files -- genuinely point-in-time and one of the "
       "cleanest series in the whole model."),
    _s("power.pjm_queue_velocity", "PJM interconnection queue (public, dated snapshots)", "monthly", "low"),
    _s("fnd.tsmc_advanced_leadtime_weeks", "TSMC calls; distributor and supply-chain checks", "quarterly", "high",
       "TSMC does not disclose lead times directly; this is a checks-based estimate and "
       "the single largest source of subjectivity in Layer 2. Track estimate dispersion "
       "alongside the level."),
    _s("fnd.tsmc_utilisation", "TSMC monthly revenue + capacity disclosure", "monthly", "medium",
       "TSMC monthly revenue is published on a fixed schedule and not restated."),

    # ---------------- Layer 3: memory ----------------
    _s("mem.dram_contract_spot_spread", "TrendForce / DRAMeXchange contract and spot", "weekly", "medium",
       "Spot is timely and unrevised; contract settles with a lag and is occasionally "
       "restated. Archive weekly."),
    _s("mem.nand_contract_spot_spread", "TrendForce / DRAMeXchange", "weekly", "medium"),
    _s("mem.hbm_contract_price", "TrendForce HBM pricing; supply-chain checks", "quarterly", "high",
       "Thin market, few transactions, wide estimate dispersion. Treat as INFERRED."),
    _s("mem.hbm_takeorpay_coverage_pct", "MU/Hynix/Samsung disclosure; customer prepayment commentary", "quarterly", "high",
       "Assembled from disclosure language rather than a reported metric. This is the "
       "single most valuable series in the memory layer and the hardest to build."),
    _s("mem.hbm_prepayment_balance", "Balance-sheet customer deposits / deferred revenue lines", "quarterly", "medium",
       "Visible in filings as customer deposits; use the original filing, not a "
       "restated database."),
    _s("mem.inv_days_mu", "MU filings: inventory / COGS x days", "quarterly", "medium",
       "Compute from as-filed figures. Standard data vendors carry restated inventory."),
    _s("mem.inv_days_hynix", "SK Hynix (000660.KS) filings", "quarterly", "medium"),
    _s("mem.inv_days_samsung", "Samsung (005930.KS) filings, semiconductor segment", "quarterly", "medium"),
    _s("mem.inv_days_channel_modules", "Module makers (ADATA 3260.TW monthly revenue, Kingston, "
       "Netac); distributor commentary", "monthly", "medium",
       "ADATA monthly revenue is the best high-frequency proxy for channel inventory "
       "and leads manufacturer inventory."),
    _s("mem.industry_capex_to_bitgrowth", "Aggregate MU/Hynix/Samsung/Kioxia capex vs TrendForce bit supply", "quarterly", "medium"),
    _s("mem.wafer_starts_conversion", "TrendForce / Yole wafer start estimates", "quarterly", "high",
       "Heavily revised as fabs confirm conversions. The as-published vintage is what a "
       "PIT backtest needs, and it frequently differs from the settled number."),
    _s("mem.bit_supply_growth_yoy", "TrendForce", "quarterly", "medium"),
    _s("mem.bit_demand_growth_yoy", "TrendForce", "quarterly", "high",
       "Demand estimates are revised far more than supply estimates, because supply is "
       "observable and demand is inferred. Weight accordingly."),
    _s("mem.hbm_wafer_share", "TrendForce; supplier disclosure", "quarterly", "high",
       "Depends on an assumed HBM-to-conventional wafer-area ratio (~3x) that itself "
       "moves with stack height. Hold the assumption fixed across the sample and state it."),
    _s("mem.conventional_dram_wafer_starts", "TrendForce", "quarterly", "high",
       "Residual of total starts minus HBM starts, so it inherits the error of both. "
       "Noisier than either input."),

    # ---------------- Financing ----------------
    _s("fin.capex_minus_ocf.msft", "10-Q/10-K cash flow statements, as filed", "quarterly", "medium",
       "Use as-filed. The externally-funded gap is the measure, not capex."),
    _s("fin.capex_minus_ocf.googl", "as filed", "quarterly", "medium"),
    _s("fin.capex_minus_ocf.amzn", "as filed", "quarterly", "medium",
       "Adjust for finance leases, which are a material part of AMZN's capex and are "
       "not in the capex line."),
    _s("fin.capex_minus_ocf.meta", "as filed", "quarterly", "medium",
       "Include SPV/JV structures kept off the consolidated capex line -- the "
       "Hyperion-type arrangements are precisely what this signal is meant to catch."),
    _s("fin.capex_minus_ocf.orcl", "as filed", "quarterly", "medium"),
    _s("fin.capex_minus_ocf.aggregate", "Sum of the above", "quarterly", "medium"),
    _s("fin.orcl_cds_5y", "Markit/IHS CDS composite", "daily", "low"),
    _s("fin.orcl_oas", "ICE BofA or Bloomberg OAS on ORCL curve", "daily", "low"),
    _s("fin.ai_issuer_new_issue_concession_bp", "New-issue prints vs secondary comparables; "
       "IFR/Bond Radar deal data", "event", "medium",
       "Event-driven, irregular. The cleanest read on the price of incremental capital "
       "and worth the manual assembly."),
    _s("fin.neocloud_hy_oas", "TRACE prints; ICE/Bloomberg for CRWV and peer issues", "daily", "low"),
    _s("fin.neocloud_convert_implied_credit", "Convert prices + equity vol -> implied credit spread", "daily", "medium",
       "Requires a convert model; the implied credit is model-dependent, so keep the "
       "model fixed across the sample."),
    _s("fin.gpu_backed_loan_advance_rate", "Lender disclosure, ABS documents, private-credit reporting", "event", "high",
       "Sparse and partly private. Where unobservable, the honest treatment is a "
       "SPECULATIVE tag with an explicit probability weight, not an interpolation."),
    _s("fin.dc_abs_spread", "New-issue and secondary DC ABS spreads (Vantage, Switch, "
       "Aligned, CyrusOne, Stack, Sabey)", "event", "medium"),
    _s("fin.dc_abs_issuance_velocity", "Deal counts and volume, rolling 90d", "monthly", "low",
       "Volume breaks before price does: deals get pulled before they get repriced."),
    _s("fin.dc_cmbs_spread", "CMBS indices with DC collateral", "weekly", "medium"),
    _s("fin.private_credit_dc_mark", "BDC filings (ARCC, BXSL, OBDC) with DC/GPU exposure", "quarterly", "medium",
       "BDC marks are the only regularly-disclosed window into private-credit marks on "
       "this collateral."),
    _s("fin.private_credit_mark_to_model_gap", "BDC marks vs comparable traded credit", "quarterly", "high",
       "Constructed. The gap is the signal; construct it consistently or not at all."),

    # ---------------- Novel (computed, written back into the store) ----------------
    _s("novel.cfi_reflexivity", "Computed by fragility.signals.novel.CircularFundingIndex", "quarterly", "high",
       "Assembled from disclosed stakes, warrants, vendor financing terms, RPO "
       "counterparty detail and SPV documents. INFERRED by construction."),
    _s("novel.cfi_backlog_hhi", "Computed from the same arc set", "quarterly", "high",
       "Counterparty detail behind RPO disclosure is incomplete: issuers name large "
       "customers selectively. The HHI is therefore a LOWER bound on true concentration."),
    _s("novel.brd_index", "Computed by fragility.signals.novel.BottleneckReliefDiffusion", "monthly", "high",
       "Inherits the PIT risk of the seven underlying relief tells."),
]}


def missing_sources(series_ids) -> list[str]:
    return [sid for sid in series_ids if sid not in SOURCES]


def by_pit_risk(risk: PitRisk) -> list[SourceSpec]:
    return sorted((s for s in SOURCES.values() if s.pit_risk == risk), key=lambda s: s.series_id)
