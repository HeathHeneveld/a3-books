"""Layer 2 -- AI-infra physical stack, mapped node by node.

The organising claim: in a capex cycle driven by physical scarcity, the turn does
not announce itself as weakness. Demand prints stay strong right through the top.
What changes first is that the *constraints stop binding* -- lead times shorten,
utilisation slips off ceilings, second-source qualification clears, capacity adds
land. Relief looks like good news in every individual headline and is the actual
tell.

Consequently most series here are registered with ``higher_is_more_fragile=False``:
falling lead times and falling utilisation map toward 1.0.
"""

from __future__ import annotations

from ..normalize import level_and_roc, roc
from ..registry import Layer, Registry, Signal

# Node map. Kept as data so the sleeve construction, the diffusion index and the
# documentation all read from one place rather than drifting apart.
NODES: dict[str, tuple[str, ...]] = {
    "compute_silicon": ("NVDA", "AMD", "AVGO", "MRVL", "3661.TW", "GUC.TW"),
    "memory": ("MU", "000660.KS", "005930.KS", "SNDK", "KIOXIA"),
    "foundry_packaging": ("TSM", "3711.TW", "AMKR"),
    "semicap": ("AMAT", "LRCX", "KLAC", "ASML", "8035.T", "6857.T"),
    "substrates": ("4062.T", "6967.T", "ATS.VI", "2802.T"),
    "optical": ("COHR", "LITE", "FN", "CRDO", "ALAB", "300308.SZ", "300502.SZ", "TSEM", "AAOI"),
    "networking": ("ANET", "CSCO", "NOK"),
    "power_grid": ("VST", "CEG", "TLN", "GEV", "ETN", "PWR", "ENR.DE", "7011.T", "CAT", "CMI", "BE"),
    "thermal": ("VRT", "NVT", "MOD"),
    "buyers": ("MSFT", "GOOGL", "AMZN", "META", "ORCL", "CRWV", "NBIS", "IREN"),
}

# Named relief tells from the brief, each bound to the series that instruments it.
# The diffusion index in signals/novel.py counts how many of these are easing at
# once; this dict is its universe.
RELIEF_TELLS: dict[str, tuple[str, str]] = {
    "cowos_insourcing": (
        "pkg.osat_outsourcing_orders_idx",
        "TSMC pulling CoWoS in-house shows up as OSAT outsourcing orders to ASE/AMKR "
        "being cut. Falling = capacity relief at the tightest node in the stack.",
    ),
    "samsung_hbm_qual": (
        "mem.samsung_hbm_qual_status",
        "Samsung HBM qualification clearing at NVDA is second-source relief; it "
        "de-rates MU's pricing power directly and is the single highest-impact "
        "relief tell for this book.",
    ),
    "advantest_hbm_tester": (
        "semicap.advantest_hbm_tester_bookings",
        "HBM test capacity is installed ahead of HBM bit output, so tester bookings "
        "inflecting down leads the bit-supply turn.",
    ),
    "abf_utilisation": (
        "sub.abf_utilisation",
        "Ibiden/Shinko ABF substrate utilisation and new-line timing. Falling "
        "utilisation with new lines landing is classic late-cycle capacity overshoot.",
    ),
    "transceiver_pricing": (
        "opt.800g_1600g_price_per_gbps",
        "800G->1.6T transceiver pricing. Accelerating declines with Innolight/Eoptolink "
        "share gains is margin relief flowing away from COHR specifically.",
    ),
    "turbine_slots": (
        "power.turbine_slot_lead_months",
        "GEV/Siemens/MHI turbine slot availability moving nearer in time. The power "
        "constraint has been the binding limit on datacenter energisation; it easing "
        "removes the scarcity narrative's physical floor.",
    ),
    "grid_leadtimes": (
        "power.transformer_switchgear_lead_months",
        "Transformer and switchgear lead times, plus ERCOT/PJM interconnect queue "
        "velocity. Queue velocity rising = the grid bottleneck clearing.",
    ),
}


def register(reg: Registry) -> Registry:
    reg.register(Signal(
        signal_id="phys.cowos_capacity_relief",
        layer=Layer.PHYSICAL,
        description=RELIEF_TELLS["cowos_insourcing"][1],
        series_ids=("pkg.osat_outsourcing_orders_idx", "pkg.cowos_capacity_kwpm"),
        normalizer=level_and_roc(level_weight=0.3, horizon_days=90),
        lead_time_days=120,
        falsifier=(
            "OSAT outsourcing orders fall for two consecutive quarters while advanced-"
            "package lead times *lengthen*. That combination means insourcing without "
            "net capacity relief, and the signal has mistaken a mix shift for a cycle turn."
        ),
        prior_weight=1.2,
    ))

    reg.register(Signal(
        signal_id="phys.hbm_second_source",
        layer=Layer.PHYSICAL,
        description=RELIEF_TELLS["samsung_hbm_qual"][1],
        series_ids=("mem.samsung_hbm_qual_status", "mem.hbm_supplier_share_hhi"),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=120),
        lead_time_days=150,
        falsifier=(
            "Samsung clears qualification at NVDA and MU's HBM contract pricing does not "
            "decline over the following two contract cycles. That would show qualification "
            "is not the same as volume and the signal is early by more than its stated lead."
        ),
        prior_weight=1.5,
    ))

    reg.register(Signal(
        signal_id="phys.test_capacity_inflection",
        layer=Layer.PHYSICAL,
        description=RELIEF_TELLS["advantest_hbm_tester"][1],
        series_ids=("semicap.advantest_hbm_tester_bookings", "semicap.tel_hbm_related_orders"),
        normalizer=roc(horizon_days=180),
        lead_time_days=180,
        falsifier=(
            "Tester bookings decline >20% over two quarters and HBM bit shipments "
            "accelerate over the following three. The lead relationship would be broken."
        ),
        prior_weight=1.1,
    ))

    reg.register(Signal(
        signal_id="phys.substrate_utilisation",
        layer=Layer.PHYSICAL,
        description=RELIEF_TELLS["abf_utilisation"][1],
        series_ids=("sub.abf_utilisation", "sub.abf_new_line_capacity_adds"),
        normalizer=level_and_roc(level_weight=0.5, horizon_days=90),
        lead_time_days=120,
        falsifier=(
            "ABF utilisation falls below 80% with substrate pricing flat or rising. "
            "Utilisation that decouples from price is a measurement artefact."
        ),
        prior_weight=0.9,
    ))

    reg.register(Signal(
        signal_id="phys.optical_price_erosion",
        layer=Layer.PHYSICAL,
        description=RELIEF_TELLS["transceiver_pricing"][1],
        series_ids=(
            "opt.800g_1600g_price_per_gbps",
            "opt.innolight_eoptolink_share",
            "opt.cohr_datacom_backlog_months",
        ),
        normalizer=level_and_roc(level_weight=0.4, horizon_days=90),
        lead_time_days=90,
        falsifier=(
            "Per-gigabit pricing erodes faster than trend while COHR datacom gross margin "
            "expands for two consecutive quarters. Volume/mix would be offsetting price and "
            "the read-through to the book is wrong."
        ),
        prior_weight=1.2,   # COHR is a direct book position
    ))

    reg.register(Signal(
        signal_id="phys.power_constraint_relief",
        layer=Layer.PHYSICAL,
        description=(
            RELIEF_TELLS["turbine_slots"][1] + " " + RELIEF_TELLS["grid_leadtimes"][1]
        ),
        series_ids=(
            "power.turbine_slot_lead_months",
            "power.transformer_switchgear_lead_months",
            "power.ercot_queue_velocity",
            "power.pjm_queue_velocity",
        ),
        normalizer=level_and_roc(level_weight=0.4, horizon_days=120),
        lead_time_days=180,
        falsifier=(
            "Turbine and transformer lead times shorten materially while announced "
            "datacenter energisation dates continue to slip. Relief upstream with no "
            "throughput downstream means the constraint moved rather than eased."
        ),
        prior_weight=1.0,
    ))

    reg.register(Signal(
        signal_id="phys.foundry_leadtime",
        layer=Layer.PHYSICAL,
        description=(
            "TSMC advanced-node and CoWoS-L/S lead times with utilisation. The apex "
            "constraint of the whole stack; relief here propagates to every node below it."
        ),
        series_ids=("fnd.tsmc_advanced_leadtime_weeks", "fnd.tsmc_utilisation"),
        normalizer=level_and_roc(level_weight=0.4, horizon_days=90),
        lead_time_days=150,
        falsifier=(
            "Lead times compress by more than four weeks with no deceleration in "
            "downstream accelerator shipments over two quarters."
        ),
        prior_weight=1.3,
    ))

    return reg
