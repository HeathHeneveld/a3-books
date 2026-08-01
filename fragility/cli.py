"""Command line interface.

    python -m fragility status      what is wired, what is missing, by feed
    python -m fragility selftest    end-to-end run on synthetic data
    python -m fragility ladder      cost the ladder from supplied book parameters
    python -m fragility episodes    list episodes to score and the analog training set

``ladder`` takes every book parameter as an explicit argument and has no
defaults for prices or volatilities. That is deliberate: a default spot price is
a fabricated spot price, and a ladder costed off one would be confidently wrong.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys

from .backtest.episodes import ANALOGS, NDX_EPISODES
from .book import OptionLeg
from .ladder import DEFAULT_LADDER, LadderSpec, cost_call_spread_conversion, cost_notional_cut
from .model import FragilityModel


def cmd_status(args: argparse.Namespace) -> int:
    model = FragilityModel()
    r = model.readiness()
    print(r.describe())
    print()
    print(f"Purged-CV embargo implied by claimed lead times: {model.embargo_days()} days")
    print()
    state = model.evaluate(_dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None))
    print(state.describe())
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    from .selftest import run_selftest
    return run_selftest()


def cmd_episodes(args: argparse.Namespace) -> int:
    print("NDX episodes to score (TEST SET -- never fitted on):")
    for e in NDX_EPISODES:
        flag = "" if e.verified else "  [dates UNVERIFIED -- derive from PIT prices]"
        print(f"  {e.name:<28} {e.hint_start} .. {e.hint_end}{flag}")
        if e.note:
            print(f"      {e.note}")
    print()
    print("Analog training set (mechanism weights fitted here):")
    for e in ANALOGS:
        print(f"  {e.name:<28} {e.hint_start} .. {e.hint_end}")
        if e.note:
            print(f"      {e.note}")
    return 0


def cmd_ladder(args: argparse.Namespace) -> int:
    asof = _dt.date.fromisoformat(args.asof)
    expiry = _dt.date.fromisoformat(args.expiry)

    leg45 = OptionLeg("MU", 45.0, expiry, args.contracts_45, args.spot, args.vol, args.rate)
    leg60 = OptionLeg("MU", 60.0, expiry, args.contracts_60, args.spot, args.vol, args.rate)

    print(f"MU spot {args.spot}  vol {args.vol:.1%}  expiry {expiry}  asof {asof}")
    for leg in (leg45, leg60):
        g = leg.greeks(asof)
        print(
            f"  {int(leg.strike)}c: px={g.price:8.2f}  delta={g.delta:5.3f}  "
            f"elasticity={g.elasticity(leg.spot):5.2f}x  vega={g.vega/100:7.2f}/vol-pt"
        )
    print(
        "\n  Elasticity is the amplifier: delta near 1.0 reads as stock-equivalent, "
        "but a\n  1% move in MU moves this leg by that multiple, and the multiple "
        "RISES as spot falls."
    )

    print("\nRung 1 -- convert to call spreads:")
    costs = {}
    for leg in (leg45, leg60):
        rc = cost_call_spread_conversion(
            leg, args.short_strike, asof, args.nav, args.drift, args.short_vol
        )
        print("  " + rc.describe())
        costs[rc.name] = rc
    rung1_bps = sum(c.bps_per_year for c in costs.values())
    verdict = "PASSES" if rung1_bps < 40 else "BREACHES"
    print(f"  rung 1 total: {rung1_bps:.1f} bps/yr -- {verdict} the 40bps budget")

    print("\nRung 3 -- notional cut, for comparison:")
    rc3 = cost_notional_cut(args.cut_fraction, args.nav, args.expected_return)
    print("  " + rc3.describe())

    print(
        "\nNOTE: total ladder drag requires the backtested distribution of the "
        "fragility\nstate across rungs. That distribution does not exist until the "
        "model is wired to\nPIT data, so the <150bps check cannot be evaluated here."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fragility", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="wiring status and current state").set_defaults(func=cmd_status)
    sub.add_parser("selftest", help="end-to-end run on synthetic data").set_defaults(func=cmd_selftest)
    sub.add_parser("episodes", help="episodes to score and analog training set").set_defaults(func=cmd_episodes)

    lp = sub.add_parser("ladder", help="cost ladder rungs from supplied parameters")
    lp.add_argument("--spot", type=float, required=True, help="MU spot (verified, PIT)")
    lp.add_argument("--vol", type=float, required=True, help="implied vol of the held strikes, decimal")
    lp.add_argument("--short-vol", type=float, default=None, help="implied vol at the short strike")
    lp.add_argument("--short-strike", type=float, required=True)
    lp.add_argument("--expiry", type=str, default="2027-12-17")
    lp.add_argument("--asof", type=str, required=True)
    lp.add_argument("--contracts-45", type=float, required=True)
    lp.add_argument("--contracts-60", type=float, required=True)
    lp.add_argument("--nav", type=float, required=True, help="book NAV in USD")
    lp.add_argument("--rate", type=float, default=0.0)
    lp.add_argument("--drift", type=float, required=True,
                    help="real-world expected drift for MU, decimal/yr. Using the "
                         "risk-free rate prices every rung at zero.")
    lp.add_argument("--cut-fraction", type=float, default=0.25)
    lp.add_argument("--expected-return", type=float, default=0.0,
                    help="expected annual book return, for costing a notional cut")
    lp.set_defaults(func=cmd_ladder)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
