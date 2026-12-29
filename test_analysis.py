"""Regression checks for the included January–March 2025 snapshot."""
import unittest

import pandas as pd

from analyze import DATA, DAYS, hourly_rates, prepare, schedules


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.high = prepare(pd.read_csv(DATA, parse_dates=["Toll Week"]))

    def test_volume_and_labels(self):
        self.assertEqual(self.df["CRZ Entries"].sum(), 30_176_962)
        self.assertEqual(self.df["CRZ Entries"].median(), 3746)
        self.assertEqual(self.high.sum(), 4538)

    def test_early_weekday_pattern(self):
        selected = self.df["Day of Week"].isin(DAYS[:5]) & (self.df["Hour of Day"] == 5)
        self.assertEqual(selected.sum(), 270)
        self.assertTrue(hourly_rates(self.df, self.high).loc[DAYS[:5], 5].eq(0).all())

    def test_schedule_tradeoff(self):
        table = schedules(self.df, self.high)
        self.assertEqual(table["fp"].tolist(), [1266, 512])
        self.assertEqual(table["fn"].tolist(), [188, 298])
        self.assertEqual(table["errors"].tolist(), [1454, 810])


if __name__ == "__main__":
    unittest.main()
