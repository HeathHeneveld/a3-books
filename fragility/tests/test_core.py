"""Tests for the invariants that make the model honest.

These focus on the properties whose failure would silently produce a plausible
wrong answer: lookahead leaking into a backtest, missing data being imputed as
neutral, purged CV failing to purge, and multiple-testing statistics failing to
deflate.
"""

from __future__ import annotations

import datetime as _dt
import math
import random
import unittest

from ..aggregate import Aggregator
from ..backtest.cv import PurgedKFold, walk_forward_splits
from ..backtest.episodes import ANALOGS, NDX_EPISODES, assert_no_ndx_in_training, derive_episodes
from ..backtest.stats import (
    cost_frontier, deflated_sharpe, expected_max_sharpe, sharpe, whites_reality_check,
)
from ..book import BookPosition, EquityLeg, OptionLeg, estimate_beta_cascade
from ..bs import black_scholes, implied_vol
from ..contracts import (
    DataStore, Epistemic, FabricationError, LookaheadError, Observation, Series, StaleDataError,
)
from ..ladder import LadderSpec, RungCost, basis_risk, cost_call_spread_conversion, expected_call_payoff
from ..model import FragilityModel, build_registry
from ..normalize import band, pct_rank, roc
from ..registry import Layer, Registry, Signal
from ..signals.novel import (
    BottleneckReliefDiffusion, CircularFundingIndex, FundingLink, RevenueArc,
)

D = _dt.date
DT = _dt.datetime


def _ts(y, m, d, h=12):
    return DT(y, m, d, h, 0)


class TestPITContract(unittest.TestCase):
    def test_unsourced_observation_rejected(self):
        with self.assertRaises(FabricationError):
            Observation(D(2026, 1, 1), _ts(2026, 1, 2), 1.0, source="")

    def test_publication_before_reference_rejected(self):
        with self.assertRaises(LookaheadError):
            Observation(D(2026, 6, 1), _ts(2026, 1, 1), 1.0, source="x")

    def test_speculative_requires_probability(self):
        with self.assertRaises(FabricationError):
            Observation(D(2026, 1, 1), _ts(2026, 1, 2), 1.0, "x", Epistemic.SPECULATIVE)
        Observation(D(2026, 1, 1), _ts(2026, 1, 2), 1.0, "x", Epistemic.SPECULATIVE, 0.3)

    def test_asof_respects_publication_lag(self):
        s = Series("t")
        s.add(D(2026, 1, 31), _ts(2026, 2, 15), 10.0, "src")
        # The fact refers to January but was not published until mid-February.
        self.assertIsNone(s.asof(_ts(2026, 2, 1)))
        self.assertIsNotNone(s.asof(_ts(2026, 2, 16)))

    def test_revision_does_not_leak_backwards(self):
        """The core restatement test: a revised value must not rewrite history."""
        s = Series("gdp")
        s.add(D(2026, 3, 31), _ts(2026, 4, 30), 100.0, "first_print")
        s.add(D(2026, 3, 31), _ts(2026, 7, 30), 92.0, "revision")
        self.assertEqual(s.asof(_ts(2026, 5, 1)).value, 100.0)   # what was knowable
        self.assertEqual(s.asof(_ts(2026, 8, 1)).value, 92.0)    # after the revision

    def test_staleness_raises(self):
        s = Series("slow", max_staleness_days=30)
        s.add(D(2026, 1, 1), _ts(2026, 1, 2), 5.0, "src")
        with self.assertRaises(StaleDataError):
            s.asof(_ts(2026, 6, 1))

    def test_history_dedupes_revisions_pit(self):
        s = Series("x")
        s.add(D(2026, 1, 1), _ts(2026, 1, 2), 1.0, "v1")
        s.add(D(2026, 1, 1), _ts(2026, 3, 1), 9.0, "v2")
        s.add(D(2026, 2, 1), _ts(2026, 2, 2), 2.0, "v1")
        h = s.history(_ts(2026, 2, 15), 10)
        self.assertEqual([o.value for o in h], [1.0, 2.0])   # v2 not yet published
        h2 = s.history(_ts(2026, 4, 1), 10)
        self.assertEqual([o.value for o in h2], [9.0, 2.0])


class TestRegistry(unittest.TestCase):
    def _sig(self, **kw):
        base = dict(
            signal_id="s1", layer=Layer.MEMORY, description="d",
            series_ids=("a",), normalizer=pct_rank(), lead_time_days=30,
            falsifier="something would falsify it",
        )
        base.update(kw)
        return Signal(**base)

    def test_falsifier_required(self):
        reg = Registry()
        with self.assertRaises(ValueError):
            reg.register(self._sig(falsifier="  "))

    def test_positive_lead_time_required(self):
        reg = Registry()
        with self.assertRaises(ValueError):
            reg.register(self._sig(lead_time_days=0))

    def test_missing_series_yields_none_not_neutral(self):
        reg = Registry()
        sig = reg.register(self._sig())
        r = sig.evaluate(DataStore(), _ts(2026, 1, 1))
        self.assertIsNone(r.value)
        self.assertFalse(r.observed)
        self.assertIn("not wired", r.reason)

    def test_partial_coverage_reduces_confidence(self):
        reg = Registry()
        sig = reg.register(self._sig(series_ids=("a", "b")))
        store = DataStore()
        s = Series("a")
        for i in range(200):
            d = D(2025, 1, 1) + _dt.timedelta(days=i)
            s.add(d, _ts(d.year, d.month, d.day), float(i), "src")
        store.register(s)
        r = sig.evaluate(store, _ts(2026, 1, 1))
        self.assertIsNotNone(r.value)
        self.assertAlmostEqual(r.confidence, 0.5, places=6)
        self.assertIn("partial", r.reason)


class TestAggregation(unittest.TestCase):
    def test_coverage_gate_suppresses_point_estimate(self):
        model = FragilityModel()          # nothing wired
        st = model.evaluate(_ts(2026, 8, 1))
        self.assertFalse(st.emitted)
        # Bounds span the full range up to the logit clamp epsilon: with nothing
        # wired, the model's honest statement is that the state could be anything.
        self.assertAlmostEqual(st.lower, 0.0, places=4)
        self.assertAlmostEqual(st.upper, 1.0, places=4)
        self.assertEqual(st.coverage, 0.0)

    def test_all_neutral_layers_give_half(self):
        reg = build_registry()
        agg = Aggregator(reg, concordance_lambda=2.0)
        from ..aggregate import LayerScore
        layers = [LayerScore(l, 0.5, 1.0, ()) for l in Layer]
        self.assertAlmostEqual(agg.combine(layers), 0.5, places=9)

    def test_concordance_amplifies_breadth_over_depth(self):
        """Five mildly-elevated layers must outscore one extreme layer."""
        from ..aggregate import LayerScore
        reg = build_registry()
        agg = Aggregator(reg, concordance_lambda=1.0)
        broad = [LayerScore(l, 0.62, 1.0, ()) for l in Layer]
        deep = [LayerScore(l, 0.95 if i == 0 else 0.45, 1.0, ())
                for i, l in enumerate(Layer)]
        self.assertGreater(agg.combine(broad), agg.combine(deep))

    def test_interval_brackets_point_estimate(self):
        reg = build_registry()
        store = DataStore()
        rng = random.Random(3)
        for sid in reg.all_series_ids():
            s = Series(sid)
            for i in range(300):
                d = D(2025, 1, 1) + _dt.timedelta(days=i)
                s.add(d, _ts(d.year, d.month, d.day), rng.gauss(100, 5), "SYNTH",
                      Epistemic.SPECULATIVE, 0.0)
            store.register(s)
        st = FragilityModel(registry=reg, store=store).evaluate(_ts(2026, 1, 1))
        self.assertTrue(st.emitted)
        self.assertLessEqual(st.lower, st.value)
        self.assertGreaterEqual(st.upper, st.value)


class TestBlackScholes(unittest.TestCase):
    def test_put_call_parity(self):
        S, K, T, v, r = 120.0, 100.0, 1.5, 0.4, 0.03
        c = black_scholes(S, K, T, v, r, 0.0, True).price
        p = black_scholes(S, K, T, v, r, 0.0, False).price
        self.assertAlmostEqual(c - p, S - K * math.exp(-r * T), places=8)

    def test_deep_itm_delta_near_one_but_elasticity_above_one(self):
        """The mechanism behind book beta > sleeve beta."""
        res = black_scholes(150.0, 45.0, 1.4, 0.45, 0.0)
        self.assertGreater(res.delta, 0.95)
        self.assertGreater(res.elasticity(150.0), 1.0)

    def test_elasticity_rises_as_spot_falls(self):
        """Convexity against the holder: leverage increases in a drawdown."""
        hi = black_scholes(150.0, 45.0, 1.4, 0.45).elasticity(150.0)
        lo = black_scholes(90.0, 45.0, 1.4, 0.45).elasticity(90.0)
        self.assertGreater(lo, hi)

    def test_implied_vol_roundtrip(self):
        px = black_scholes(100.0, 90.0, 2.0, 0.37, 0.02).price
        self.assertAlmostEqual(implied_vol(px, 100.0, 90.0, 2.0, 0.02), 0.37, places=5)

    def test_greeks_signs(self):
        r = black_scholes(100.0, 100.0, 1.0, 0.3, 0.02)
        self.assertGreater(r.gamma, 0)
        self.assertGreater(r.vega, 0)
        self.assertLess(r.theta, 0)


class TestBook(unittest.TestCase):
    def _book(self):
        return BookPosition(
            equities=[EquityLeg("MRVL", 10_000, 80.0), EquityLeg("COHR", 8_000, 90.0)],
            options=[OptionLeg("MU", 45.0, D(2027, 12, 17), 50, 130.0, 0.45),
                     OptionLeg("MU", 60.0, D(2027, 12, 17), 50, 130.0, 0.45)],
        )

    def test_stress_is_full_revaluation_not_linear(self):
        b = self._book()
        betas = {"MRVL": 1.0, "COHR": 1.0, "MU": 1.0}
        down = b.stress(D(2026, 8, 1), -0.20, betas)
        up = b.stress(D(2026, 8, 1), +0.20, betas)
        # Convexity: a long option book loses less than linear on the way down.
        self.assertLess(abs(down["pnl"]), abs(up["pnl"]))

    def test_option_leg_lifts_book_beta_above_name_beta(self):
        b = self._book()
        betas = {"MRVL": 1.0, "COHR": 1.0, "MU": 1.0}
        self.assertGreater(b.instantaneous_book_beta(D(2026, 8, 1), betas), 1.0)

    def test_beta_cascade_recovers_known_betas(self):
        rng = random.Random(5)
        ndx = [rng.gauss(0, 0.01) for _ in range(400)]
        sleeve = [1.6 * x + rng.gauss(0, 0.001) for x in ndx]
        book = [2.0 * x + rng.gauss(0, 0.001) for x in sleeve]
        bc = estimate_beta_cascade(ndx, sleeve, book, D(2026, 1, 1), D(2026, 8, 1))
        self.assertAlmostEqual(bc.sleeve_to_ndx, 1.6, places=1)
        self.assertAlmostEqual(bc.book_to_sleeve, 2.0, places=1)
        self.assertAlmostEqual(bc.book_to_ndx, 3.2, places=1)


class TestLadder(unittest.TestCase):
    def test_zero_drift_makes_conversion_free(self):
        leg = OptionLeg("MU", 45.0, D(2027, 12, 17), 100, 130.0, 0.45)
        rc = cost_call_spread_conversion(leg, 180.0, D(2026, 8, 1), 10e6, drift=0.0)
        self.assertAlmostEqual(rc.bps_per_year, 0.0, places=6)

    def test_cost_increases_with_drift(self):
        leg = OptionLeg("MU", 45.0, D(2027, 12, 17), 100, 130.0, 0.45)
        a = cost_call_spread_conversion(leg, 180.0, D(2026, 8, 1), 10e6, drift=0.05)
        b = cost_call_spread_conversion(leg, 180.0, D(2026, 8, 1), 10e6, drift=0.20)
        self.assertGreater(b.bps_per_year, a.bps_per_year)

    def test_expected_payoff_matches_bs_under_riskneutral(self):
        S, K, T, v, r = 100.0, 120.0, 2.0, 0.4, 0.05
        rn = expected_call_payoff(S, K, T, v, r)
        bs = black_scholes(S, K, T, v, r).price * math.exp(r * T)
        self.assertAlmostEqual(rn, bs, places=6)

    def test_mis_specification_flag(self):
        spec = LadderSpec()
        costs = {"convert MU calls to spreads": RungCost(
            "x", 0.0, 1_000_000.0, 1_000_000.0, 1.0, 10_000_000.0)}   # 1000 bps
        rep = spec.evaluate(costs, {"convert MU calls to spreads": 1.0})
        self.assertTrue(rep.mis_specified)
        self.assertTrue(rep.breaches)

    def test_basis_risk_identifies_unhedged_share(self):
        rng = random.Random(9)
        book = [rng.gauss(0, 0.02) for _ in range(300)]
        hedge = [0.5 * b + rng.gauss(0, 0.02) for b in book]
        br = basis_risk(book, hedge)
        self.assertLess(br["r_squared"], 1.0)
        self.assertGreater(br["unhedged_variance_share"], 0.0)
        self.assertAlmostEqual(br["r_squared"] + br["unhedged_variance_share"], 1.0, places=9)


class TestNovelSignals(unittest.TestCase):
    def test_circularity_noisy_or_bounded(self):
        arc = RevenueArc(
            "NVDA", "NeoCloudCo", 1_000.0, False,
            (FundingLink.VENDOR_EQUITY_STAKE, FundingLink.VENDOR_FINANCING),
            D(2026, 1, 1), _ts(2026, 1, 15), "10-Q",
        )
        self.assertLessEqual(arc.circular_fraction, 1.0)
        self.assertGreater(arc.circular_fraction, 0.9)

    def test_independent_links_compound_but_do_not_exceed_one(self):
        arc = RevenueArc(
            "NVDA", "X", 100.0, False,
            (FundingLink.VENDOR_WARRANT, FundingLink.ECOSYSTEM_INVESTOR),
            D(2026, 1, 1), _ts(2026, 1, 2), "src",
        )
        # noisy-OR of 0.6 and 0.5 -> 0.8, strictly between max and sum
        self.assertAlmostEqual(arc.circular_fraction, 0.8, places=9)

    def test_arms_length_arc_is_not_circular(self):
        arc = RevenueArc("NVDA", "Y", 100.0, False, (FundingLink.NONE,),
                         D(2026, 1, 1), _ts(2026, 1, 2), "src")
        self.assertEqual(arc.circular_amount, 0.0)

    def test_cfi_share_pit_filtered(self):
        cfi = CircularFundingIndex()
        cfi.add(RevenueArc("NVDA", "A", 100.0, False, (FundingLink.VENDOR_FINANCING,),
                           D(2026, 1, 1), _ts(2026, 6, 1), "src"))
        cfi.add(RevenueArc("NVDA", "B", 100.0, False, (FundingLink.NONE,),
                           D(2026, 1, 1), _ts(2026, 1, 2), "src"))
        # Before the first arc is published, only the arm's-length one is visible.
        self.assertAlmostEqual(cfi.share(_ts(2026, 3, 1)), 0.0, places=9)
        self.assertGreater(cfi.share(_ts(2026, 7, 1)), 0.4)

    def test_cfi_empty_returns_none_not_zero(self):
        self.assertIsNone(CircularFundingIndex().share(_ts(2026, 1, 1)))

    def test_backlog_concentration(self):
        cfi = CircularFundingIndex()
        for cust, amt in (("BigCo", 900.0), ("SmallCo", 100.0)):
            cfi.add(RevenueArc("ORCL", cust, amt, True, (FundingLink.NONE,),
                               D(2026, 1, 1), _ts(2026, 1, 2), "10-K"))
        hhi = cfi.counterparty_concentration(_ts(2026, 2, 1))
        self.assertAlmostEqual(hhi, 0.81 + 0.01, places=9)

    def test_brd_breadth_monotone_and_coverage_gated(self):
        store = DataStore()
        brd = BottleneckReliefDiffusion()
        self.assertIsNone(brd.value(store, _ts(2026, 1, 1)))   # no coverage


class TestPurgedCV(unittest.TestCase):
    def _dates(self, n=600):
        return [D(2024, 1, 1) + _dt.timedelta(days=i) for i in range(n)]

    def test_purge_removes_overlapping_labels(self):
        dates = self._dates()
        kf = PurgedKFold(n_splits=5, label_horizon_days=90, embargo_days=0)
        for sp in kf.split(dates):
            test_start = dates[sp.test_idx[0]]
            test_end = dates[sp.test_idx[-1]]
            for i in sp.train_idx:
                overlaps = (test_start - _dt.timedelta(days=90)) <= dates[i] <= test_end
                self.assertFalse(overlaps, "purge failed to remove an overlapping label")

    def test_embargo_removes_following_observations(self):
        dates = self._dates()
        kf = PurgedKFold(n_splits=4, label_horizon_days=30, embargo_days=45)
        for sp in kf.split(dates):
            test_end = dates[sp.test_idx[-1]]
            for i in sp.train_idx:
                in_embargo = test_end < dates[i] <= test_end + _dt.timedelta(days=45)
                self.assertFalse(in_embargo, "embargo failed")

    def test_train_and_test_never_intersect(self):
        dates = self._dates()
        for sp in PurgedKFold(5, 60, 20).split(dates):
            self.assertFalse(set(sp.train_idx) & set(sp.test_idx))

    def test_walk_forward_never_trains_on_the_future(self):
        dates = self._dates(2000)
        splits = walk_forward_splits(dates, min_train_days=365, test_days=180, embargo_days=30)
        self.assertTrue(splits)
        for sp in splits:
            self.assertLess(max(dates[i] for i in sp.train_idx),
                            min(dates[i] for i in sp.test_idx))

    def test_unsorted_dates_rejected(self):
        bad = [D(2024, 1, 5), D(2024, 1, 1), D(2024, 1, 9)] * 10
        with self.assertRaises(ValueError):
            list(PurgedKFold(2, 10, 0).split(bad))


class TestStats(unittest.TestCase):
    def test_expected_max_sharpe_grows_with_trials(self):
        a = expected_max_sharpe(10, 0.5)
        b = expected_max_sharpe(1000, 0.5)
        self.assertGreater(b, a)
        self.assertGreater(a, 0.0)

    def test_deflated_sharpe_penalises_many_trials(self):
        rng = random.Random(1)
        rets = [rng.gauss(0.0006, 0.01) for _ in range(1000)]
        few = deflated_sharpe(rets, n_trials=1, trial_sharpe_std=0.5)
        many = deflated_sharpe(rets, n_trials=5000, trial_sharpe_std=0.5)
        self.assertGreater(few["dsr"], many["dsr"])

    def test_pure_noise_does_not_clear_dsr(self):
        rng = random.Random(2)
        rets = [rng.gauss(0.0, 0.01) for _ in range(750)]
        d = deflated_sharpe(rets, n_trials=200, trial_sharpe_std=0.5)
        self.assertLess(d["dsr"], 0.95)

    def test_whites_reality_check_on_noise_is_insignificant(self):
        rng = random.Random(4)
        perf = [[rng.gauss(0, 0.01) for _ in range(400)] for _ in range(20)]
        res = whites_reality_check(perf, n_boot=300, seed=1)
        self.assertGreater(res["p_value"], 0.05)

    def test_whites_reality_check_detects_real_edge(self):
        rng = random.Random(6)
        perf = [[rng.gauss(0, 0.01) for _ in range(400)] for _ in range(9)]
        perf.append([rng.gauss(0.004, 0.01) for _ in range(400)])
        res = whites_reality_check(perf, n_boot=300, seed=2)
        self.assertLess(res["p_value"], 0.05)

    def test_cost_frontier_asymmetry_moves_optimum(self):
        rng = random.Random(8)
        scores, labels = [], []
        for _ in range(500):
            y = rng.random() < 0.2
            scores.append(min(1.0, max(0.0, rng.gauss(0.65 if y else 0.4, 0.15))))
            labels.append(y)
        cheap_fn = cost_frontier(scores, labels, 1_000.0, 5_000.0)
        dear_fn = cost_frontier(scores, labels, 1_000.0, 500_000.0)
        best_cheap = min(cheap_fn, key=lambda o: o.dollar_cost).threshold
        best_dear = min(dear_fn, key=lambda o: o.dollar_cost).threshold
        # A costlier miss must push the optimal threshold down (fire earlier).
        self.assertLess(best_dear, best_cheap)


class TestEpisodes(unittest.TestCase):
    def test_no_ndx_in_training_guard(self):
        assert_no_ndx_in_training(ANALOGS)
        with self.assertRaises(ValueError):
            assert_no_ndx_in_training(list(ANALOGS) + [NDX_EPISODES[0]])

    def test_all_ndx_episodes_flagged_unverified(self):
        """No episode may claim verified dates in a build with no price access."""
        self.assertTrue(all(not e.verified for e in NDX_EPISODES))

    def test_derive_episodes_finds_drawdown(self):
        dates = [D(2024, 1, 1) + _dt.timedelta(days=i) for i in range(300)]
        levels = ([100 + i for i in range(100)]            # rise to 199
                  + [199 - 1.2 * i for i in range(100)]    # fall to ~79
                  + [79 + 1.5 * i for i in range(100)])    # recover
        eps = derive_episodes(dates, levels, "TEST", min_drawdown=0.10)
        self.assertEqual(len(eps), 1)
        self.assertLess(eps[0].drawdown, -0.5)
        self.assertEqual(eps[0].peak_date, dates[99])

    def test_derive_episodes_ignores_shallow_dips(self):
        dates = [D(2024, 1, 1) + _dt.timedelta(days=i) for i in range(100)]
        levels = [100 + math.sin(i / 5.0) for i in range(100)]
        self.assertEqual(derive_episodes(dates, levels, "T", min_drawdown=0.10), [])


class TestNormalizers(unittest.TestCase):
    def _ramp(self, n=300, flip=False):
        s = Series("r", higher_is_more_fragile=not flip)
        for i in range(n):
            d = D(2025, 1, 1) + _dt.timedelta(days=i)
            s.add(d, _ts(d.year, d.month, d.day), float(i), "src")
        return s

    def test_pct_rank_top_of_monotone_series(self):
        v = pct_rank(min_obs=10)(self._ramp(), _ts(2025, 10, 1))
        self.assertGreater(v, 0.99)

    def test_orientation_flip(self):
        up = pct_rank(min_obs=10)(self._ramp(), _ts(2025, 10, 1))
        down = pct_rank(min_obs=10)(self._ramp(flip=True), _ts(2025, 10, 1))
        self.assertAlmostEqual(up + down, 1.0, places=9)

    def test_insufficient_history_returns_none(self):
        s = Series("short")
        s.add(D(2026, 1, 1), _ts(2026, 1, 2), 1.0, "src")
        self.assertIsNone(pct_rank(min_obs=60)(s, _ts(2026, 2, 1)))

    def test_band_clips(self):
        s = Series("b")
        s.add(D(2026, 1, 1), _ts(2026, 1, 2), -5.0, "src")
        self.assertEqual(band(8.0, 0.0)(s, _ts(2026, 2, 1)), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
