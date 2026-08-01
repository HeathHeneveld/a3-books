"""Episode definitions for scoring and for analog training.

**No episode dates are hard-coded.** The brief asks for peak date, trough date and
drawdown for each episode, and the correct way to obtain those is to derive them
from a point-in-time price series -- not to recall them. Recalled dates are
routinely off by weeks, and a two-week error in a peak date silently destroys any
claim about what a signal printed "30/60/90 days prior".

:func:`derive_episodes` computes them from data. The registries below name the
episodes that must be covered and the analog set used for training, so coverage
can be checked, but they carry windows only as loose search hints and every one is
flagged unverified until derived.

**Train on analogs, test on NDX.** ``ANALOGS`` is the training set;
``NDX_EPISODES`` is held out. :func:`assert_no_ndx_in_training` enforces the
separation mechanically rather than by convention, because in-sample fitting on
five NDX episodes would produce a model that looks excellent and predicts nothing.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Optional, Sequence

__all__ = [
    "Episode",
    "EpisodeSpec",
    "NDX_EPISODES",
    "ANALOGS",
    "derive_episodes",
    "assert_no_ndx_in_training",
]


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    """A named episode to be located in the data. Windows are search hints only."""

    name: str
    hint_start: _dt.date
    hint_end: _dt.date
    market: str                      # 'NDX' | 'ANALOG'
    note: str = ""
    verified: bool = False           # True only once derived from a PIT price series


@dataclass(frozen=True, slots=True)
class Episode:
    """A drawdown episode located in actual data."""

    name: str
    peak_date: _dt.date
    trough_date: _dt.date
    drawdown: float                  # negative fraction
    recovery_date: Optional[_dt.date]
    source_series: str

    @property
    def duration_days(self) -> int:
        return (self.trough_date - self.peak_date).days


def _d(y: int, m: int, d: int) -> _dt.date:
    return _dt.date(y, m, d)


# Episodes to score. Hints are generous windows, deliberately wider than the
# episode, because the derivation routine locates the actual peak and trough.
NDX_EPISODES: tuple[EpisodeSpec, ...] = (
    EpisodeSpec("gfc_2007_09", _d(2007, 1, 1), _d(2009, 12, 31), "NDX",
                "credit-led; the financing-layer prior's strongest case"),
    EpisodeSpec("eurozone_2011", _d(2011, 1, 1), _d(2011, 12, 31), "NDX",
                "coincides with a precedent NDX special rebalance"),
    EpisodeSpec("semicap_memory_2015_16", _d(2015, 1, 1), _d(2016, 12, 31), "NDX",
                "memory/semicap-led; direct sleeve analog"),
    EpisodeSpec("q4_2018_memory", _d(2018, 1, 1), _d(2019, 6, 30), "NDX",
                "BEST ANALOG for the current book: MU equity peaked ~2 quarters "
                "before earnings; the tell was physical, not financial"),
    EpisodeSpec("covid_2020", _d(2020, 1, 1), _d(2020, 12, 31), "NDX",
                "exogenous; expect the model to miss it -- and it SHOULD miss it, "
                "since nothing in the fragility state anticipates a pandemic"),
    EpisodeSpec("rates_2021_22", _d(2021, 10, 1), _d(2023, 3, 31), "NDX",
                "discount-rate-led rather than cycle-led"),
    EpisodeSpec("carry_unwind_2024_08", _d(2024, 6, 1), _d(2024, 10, 31), "NDX",
                "positioning/funding shock; tests the levered-ETF amplification signal"),
    EpisodeSpec("deepseek_2025_01", _d(2025, 1, 1), _d(2025, 3, 31), "NDX",
                "efficiency shock to the demand narrative; tests whether the model "
                "distinguishes a demand-narrative shock from a supply-relief turn"),
    EpisodeSpec("tariff_2025_04", _d(2025, 3, 1), _d(2025, 7, 31), "NDX",
                "policy shock; another expected miss"),
    # 2025-26 episodes must be enumerated from data, not recalled. This build has
    # no market data access and the assistant's knowledge cutoff predates part of
    # the window, so any episode named here from memory would be unreliable.
    EpisodeSpec("post_2025_07_to_present", _d(2025, 7, 1), _d(2026, 8, 1), "NDX",
                "MUST BE ENUMERATED FROM DATA. Not populated in this build: no PIT "
                "price access, and the period extends past the assistant's training "
                "cutoff. Do not accept any episode list for this window that was not "
                "derived from a price series."),
)

# Analog training set. These are the episodes the mechanism weights are fitted on.
# All are capex/build cycles that broke at the funding layer while reported demand
# was still growing -- the structural claim the model encodes.
ANALOGS: tuple[EpisodeSpec, ...] = (
    EpisodeSpec("telecom_fiber_1999_2001", _d(1999, 1, 1), _d(2002, 12, 31), "ANALOG",
                "closest structural analog: circular vendor financing (Lucent, Nortel), "
                "capacity overbuild, demand growth intact at the peak"),
    EpisodeSpec("shale_2014_16", _d(2014, 1, 1), _d(2016, 12, 31), "ANALOG",
                "externally-funded capex; broke when HY energy repriced"),
    EpisodeSpec("china_solar_2011", _d(2010, 6, 1), _d(2012, 12, 31), "ANALOG",
                "state-directed circular funding; polysilicon capacity relief"),
    EpisodeSpec("china_solar_2018", _d(2017, 6, 1), _d(2019, 6, 30), "ANALOG",
                "subsidy withdrawal as a funding shock"),
    EpisodeSpec("dry_bulk_2008", _d(2007, 1, 1), _d(2009, 12, 31), "ANALOG",
                "orderbook-to-fleet ratio as the canonical bottleneck-relief measure"),
    EpisodeSpec("japan_semicap_1990s", _d(1990, 1, 1), _d(1998, 12, 31), "ANALOG",
                "long-cycle capital equipment deflation"),
    EpisodeSpec("crypto_mining_2018", _d(2017, 6, 1), _d(2019, 6, 30), "ANALOG",
                "ASIC demand shock; direct read-through to accelerator residual values"),
    EpisodeSpec("crypto_mining_2022", _d(2021, 6, 1), _d(2023, 6, 30), "ANALOG",
                "collateralised hardware lending unwound -- the GPU-backed-loan analog"),
)


def derive_episodes(
    dates: Sequence[_dt.date],
    levels: Sequence[float],
    series_name: str,
    min_drawdown: float = 0.10,
    min_separation_days: int = 60,
) -> list[Episode]:
    """Locate drawdown episodes in a price series.

    Uses a peak-to-trough scan with a minimum depth and a minimum separation, so
    that one long decline with a small bounce in the middle is reported as one
    episode rather than two. Operates only on the data passed in -- callers are
    responsible for that series being point-in-time.
    """
    if len(dates) != len(levels) or len(dates) < 3:
        raise ValueError("need aligned dates and levels of length >= 3")

    episodes: list[Episode] = []
    peak_i = 0
    peak_v = levels[0]
    trough_i = 0
    trough_v = levels[0]
    in_dd = False

    for i, v in enumerate(levels):
        if v > peak_v:
            if in_dd and (peak_v - trough_v) / peak_v >= min_drawdown:
                episodes.append(Episode(
                    name=f"{series_name}_{dates[peak_i]:%Y%m%d}",
                    peak_date=dates[peak_i],
                    trough_date=dates[trough_i],
                    drawdown=-(peak_v - trough_v) / peak_v,
                    recovery_date=dates[i],
                    source_series=series_name,
                ))
            peak_i, peak_v = i, v
            trough_i, trough_v = i, v
            in_dd = False
        elif v < trough_v:
            trough_i, trough_v = i, v
            if (peak_v - trough_v) / peak_v >= min_drawdown:
                in_dd = True

    if in_dd and (peak_v - trough_v) / peak_v >= min_drawdown:
        episodes.append(Episode(
            name=f"{series_name}_{dates[peak_i]:%Y%m%d}",
            peak_date=dates[peak_i],
            trough_date=dates[trough_i],
            drawdown=-(peak_v - trough_v) / peak_v,
            recovery_date=None,
            source_series=series_name,
        ))

    merged: list[Episode] = []
    for ep in episodes:
        if merged and (ep.peak_date - merged[-1].trough_date).days < min_separation_days:
            prev = merged[-1]
            deeper = ep if ep.drawdown < prev.drawdown else prev
            merged[-1] = Episode(
                name=prev.name,
                peak_date=prev.peak_date,
                trough_date=deeper.trough_date,
                drawdown=min(prev.drawdown, ep.drawdown),
                recovery_date=ep.recovery_date,
                source_series=series_name,
            )
        else:
            merged.append(ep)
    return merged


def assert_no_ndx_in_training(training: Sequence[EpisodeSpec]) -> None:
    """Hard guard against in-sample fitting on the test set."""
    leaks = [e.name for e in training if e.market == "NDX"]
    if leaks:
        raise ValueError(
            "NDX episodes present in the training set: "
            + ", ".join(leaks)
            + ". Mechanism weights are fitted on analogs only; NDX is the test set. "
            "Fitting on ~5 NDX episodes yields a model that scores beautifully in "
            "sample and carries no out-of-sample information."
        )
