"""Sources must stay in sync with the registry."""

from __future__ import annotations

import unittest

from ..model import build_registry
from ..sources import SOURCES, by_pit_risk, missing_sources


class TestSources(unittest.TestCase):
    def test_every_required_series_has_a_source(self):
        missing = missing_sources(build_registry().all_series_ids())
        self.assertEqual(missing, [], f"series with no source attribution: {missing}")

    def test_no_orphan_source_entries(self):
        needed = set(build_registry().all_series_ids())
        orphans = sorted(set(SOURCES) - needed)
        self.assertEqual(orphans, [], f"sources for unregistered series: {orphans}")

    def test_pit_risk_values_valid(self):
        for s in SOURCES.values():
            self.assertIn(s.pit_risk, ("low", "medium", "high"), s.series_id)

    def test_high_pit_risk_entries_carry_a_note(self):
        """A high-risk series with no explanation is a trap for a future reader."""
        for s in by_pit_risk("high"):
            self.assertTrue(s.note.strip(), f"{s.series_id} is high PIT risk with no note")


if __name__ == "__main__":
    unittest.main()
