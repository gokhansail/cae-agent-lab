"""Behaviour test of the task feature-custom-bands: make_band_table in view.py.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_custom_bands.FeatureTests.test_band_table
"""
import unittest

from test_base_project import bracket  # noqa: F401  (loads the shared path setup)


TOLERANCE = 0.005  # a lookup table keeps its colours in 8 bits


class FeatureTests(unittest.TestCase):
    @staticmethod
    def colour(table, value):
        rgb = [0.0, 0.0, 0.0]
        table.GetColor(value, rgb)
        return rgb

    def check(self, make_band_table, low, high, start, end, bands):
        table = make_band_table(low, high, start, end, bands)
        self.assertEqual(table.GetNumberOfTableValues(), bands)
        self.assertAlmostEqual(table.GetRange()[0], low, places=6)
        self.assertAlmostEqual(table.GetRange()[1], high, places=6)
        entries = [table.GetTableValue(i)[:3] for i in range(bands)]
        for got, want in zip(entries[0], start):
            self.assertAlmostEqual(got, want, delta=TOLERANCE)
        for got, want in zip(entries[-1], end):
            self.assertAlmostEqual(got, want, delta=TOLERANCE)
        width = (high - low) / bands
        for k in range(bands):                                   # a value inside band k gives colour k
            for fraction in (0.1, 0.5, 0.9):
                got = self.colour(table, low + (k + fraction) * width)
                for g, e in zip(got, entries[k]):
                    self.assertAlmostEqual(g, e, delta=TOLERANCE)
            for channel in range(3):                             # colours run between the two end colours
                lo, hi = sorted((start[channel], end[channel]))
                self.assertGreaterEqual(entries[k][channel], lo - TOLERANCE)
                self.assertLessEqual(entries[k][channel], hi + TOLERANCE)
        for k in range(bands - 1):                               # neighbouring bands differ
            self.assertNotEqual(entries[k], entries[k + 1])
        for g, e in zip(self.colour(table, low), start):
            self.assertAlmostEqual(g, e, delta=TOLERANCE)
        for g, e in zip(self.colour(table, high), end):
            self.assertAlmostEqual(g, e, delta=TOLERANCE)

    def test_band_table(self):
        from view import make_band_table  # new name: import inside the method

        self.check(make_band_table, 0.0, 1500.0, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 7)
        self.check(make_band_table, -2.0, 3.0, (0.9, 0.9, 0.0), (0.1, 0.4, 0.2), 2)
        self.check(make_band_table, 10.0, 50.0, (0.0, 1.0, 0.0), (1.0, 1.0, 1.0), 12)


if __name__ == "__main__":
    unittest.main()
