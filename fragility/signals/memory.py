"""Layer 3 -- memory cycle. Templated on 2018, not 2022.

Why 2018 is the right template: MU's equity peaked in May 2018 while earnings
peaked two quarters later. An earnings-based or valuation-based read was flat
wrong at the top, because the multiple compressed against rising EPS. The tell
was in the physical market -- contract-versus-spot spread compression, inventory
days building at the module makers before they built at the manufacturers, and
supply growth crossing demand growth -- all of which were visible before the
first negative revision.

2022 is the wrong template for this book because it was a demand shock (PC/
handset destocking) arriving simultaneously with a rates shock. The current
configuration is a supply-response cycle inside an capex boom, which is 2018's
shape.

The HBM-specific rows have no historical precedent to fit against -- HBM did not
exist as a pricing regime in 2018. They are therefore INFERRED by analogy to
conventional DRAM contract dynamics and are flagged as such.
"""

from __future__ import annotations

from ..contracts import Epistemic
from ..normalize import level_and_roc, pct_rank, roc
from ..registry import Layer, Registry, Signal


def register(reg: Registry) -> Registry:
    reg.register(Signal(
        signal_id="mem.contract_spot_spread",
        layer=Layer.MEMORY,
        description=(
            "DRAM and NAND contract-versus-spot spread. Spot leads contract by roughly a "
            "quarter because contract resets lag; spread compression from the spot side "
            "is the earliest physical-market print of a turn. This was the 2018 tell."
        ),
        series_ids=(
            "mem.dram_contract_spot_spread",
            "mem.nand_contract_spot_spread",
        ),
        normalizer=level_and_roc(level_weight=0.35, horizon_days=60),
        lead_time_days=120,
        falsifier=(
            "Spread compresses more than one standard deviation and contract prices are "
            "flat-to-up over the following two reset cycles. Spot would be signalling "
            "channel noise rather than the contract path."
        ),
        prior_weight=1.4,
    ))

    reg.register(Signal(
        signal_id="mem.hbm_pricing_and_terms",
        layer=Layer.MEMORY,
        description=(
            "HBM contract pricing, take-or-pay coverage, and prepayment terms. Terms "
            "loosen before prices break: buyers stop pre-paying and stop committing to "
            "take-or-pay while headline pricing is still firm, because the scarcity that "
            "justified those terms has gone. Loosening coverage maps toward 1.0."
        ),
        series_ids=(
            "mem.hbm_contract_price",
            "mem.hbm_takeorpay_coverage_pct",
            "mem.hbm_prepayment_balance",
        ),
        normalizer=level_and_roc(level_weight=0.4, horizon_days=90),
        lead_time_days=150,
        falsifier=(
            "Take-or-pay coverage falls by a quarter or more and HBM ASPs hold flat for "
            "three consecutive quarters. Terms would be decoupled from price and the "
            "mechanism is wrong."
        ),
        epistemic=Epistemic.INFERRED,   # no HBM precedent in the fitted busts
        prior_weight=1.5,
    ))

    reg.register(Signal(
        signal_id="mem.inventory_days",
        layer=Layer.MEMORY,
        description=(
            "Supplier inventory days at MU, Hynix and Samsung, plus channel and module "
            "makers. Channel builds before manufacturer inventory does -- the module "
            "makers absorb the first oversupply, so the channel series leads."
        ),
        series_ids=(
            "mem.inv_days_mu",
            "mem.inv_days_hynix",
            "mem.inv_days_samsung",
            "mem.inv_days_channel_modules",
        ),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=90),
        lead_time_days=90,
        falsifier=(
            "Channel inventory days rise above the 80th percentile for two quarters with "
            "no contract price decline. The absorption mechanism would not be operating."
        ),
        prior_weight=1.2,
    ))

    reg.register(Signal(
        signal_id="mem.supply_growth_vs_demand",
        layer=Layer.MEMORY,
        description=(
            "Industry capex-to-bit-supply-growth conversion and wafer starts. Memory "
            "busts are supply events: capex committed 18-24 months earlier lands "
            "regardless of demand, which is why the cycle overshoots in both directions."
        ),
        series_ids=(
            "mem.industry_capex_to_bitgrowth",
            "mem.wafer_starts_conversion",
            "mem.bit_supply_growth_yoy",
            "mem.bit_demand_growth_yoy",
        ),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=180),
        lead_time_days=270,
        falsifier=(
            "Supply growth exceeds demand growth by more than 5pp for two consecutive "
            "quarters with contract pricing rising. The identity underlying the whole "
            "layer would be broken."
        ),
        prior_weight=1.3,
    ))

    reg.register(Signal(
        signal_id="mem.hbm_cannibalisation_reversal",
        layer=Layer.MEMORY,
        description=(
            "HBM consumes roughly 3x the wafer area per bit of conventional DRAM, so the "
            "HBM ramp has been tightening conventional DRAM by diverting wafers. That "
            "diversion reversing releases conventional supply and breaks the tightness "
            "that has supported the whole complex -- a supply event with no demand signal "
            "attached, which is why it is easy to miss."
        ),
        series_ids=("mem.hbm_wafer_share", "mem.conventional_dram_wafer_starts"),
        normalizer=roc(horizon_days=120),
        lead_time_days=180,
        falsifier=(
            "HBM wafer share falls while conventional DRAM contract pricing rises for two "
            "quarters. The cannibalisation channel would not be the binding mechanism."
        ),
        epistemic=Epistemic.INFERRED,
        prior_weight=1.2,
    ))

    return reg


# ---------------------------------------------------------------------------
# Hazard-model specification.
#
# Fit target: probability that MU experiences a peak-to-trough drawdown exceeding
# 35% beginning within the next `horizon` days.
#
# Fittable episodes: the 2015-16, 2018-19 and 2022-23 busts, and the 2017 and
# 2020-21 upcycles as negative cases. That is n=5 regime transitions, not n=5000
# daily observations -- daily obs inside one episode are ~perfectly autocorrelated
# and contribute almost no independent information.
#
# HONEST CONFIDENCE STATEMENT: with five transitions and five candidate
# covariates, a flexible hazard model will fit the training episodes essentially
# perfectly and generalise no better than a coin. Any reported in-sample
# discrimination is meaningless. Mitigations, all of which must be applied:
#   1. At most TWO covariates in the final specification, chosen on the analog
#      set (non-memory capex busts), never on the memory episodes themselves.
#   2. Leave-one-episode-out CV, reporting the out-of-episode concordance with
#      its bootstrap interval. Expect that interval to include 0.5.
#   3. Report the model's effective sample size (number of transitions), not the
#      number of daily rows, in every output.
# A hazard rate from this model is a weak prior to be combined with the physical
# signals above, never a standalone trigger.
# ---------------------------------------------------------------------------
MEMORY_EPISODES_FITTABLE = 5
MAX_HAZARD_COVARIATES = 2
