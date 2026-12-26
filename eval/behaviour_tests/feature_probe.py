"""Behaviour test of the task feature-probe: value_at(grid, point, name) in report.py.

Expected values: at an exact node position the value of the CSV row; at the
centroid of a tetrahedron the mean of its four node values (linear interpolation
gives exactly the mean there). Points in the empty space of the bounding box must
give None. Time limit: 200 calls in 2 s in total. The reference solution builds
its search structure once (about 0.12 s) and then needs well under 1 ms per call.
A plain Python scan over all 640197 elements for every call needs seconds per call.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_probe.FeatureTests.test_value_at
"""
import math
import unittest

import feature_support as support

TIME_LIMIT_SECONDS = 2.0


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()
        cls.rows = support.csv_rows()

    def test_value_at(self):
        from report import value_at  # new name: import inside the method

        grid = self.grid
        pts = support.points(grid)
        flat = support.corners(grid)
        stress = grid.GetPointData().GetArray("ver_stress")
        queries, wanted = [], []
        for i in range(0, grid.GetNumberOfPoints(), 1080):          # 120 exact node positions
            queries.append((grid, pts[i], "ver_stress"))
            wanted.append(float(self.rows[i]["ver_stress"]))
        for c in range(7, grid.GetNumberOfCells(), 8100):            # 80 tetrahedron centroids
            ids = flat[4 * c:4 * c + 4]
            queries.append((grid, tuple(sum(pts[n][k] for n in ids) / 4 for k in range(3)), "ver_stress"))
            wanted.append(sum(stress.GetValue(n) for n in ids) / 4)
        self.assertEqual(len(queries), 200)
        got = support.timed_calls(self, value_at, queries, TIME_LIMIT_SECONDS)
        for value, expected in zip(got, wanted):
            self.assertIsNotNone(value)
            self.assertAlmostEqual(value, expected, delta=1e-4 * (1.0 + abs(expected)))
        # A vector array gives a tuple of three values.
        row = self.rows[777]
        vector = value_at(grid, pts[777], "tor_disp")
        self.assertEqual(len(vector), 3)
        for got_v, key in zip(vector, "xyz"):
            self.assertAlmostEqual(got_v, float(row[f"tor_{key}disp"]), places=5)
        # Outside the part: the corners of the bounding box that are far from every node, and a far point.
        b = grid.GetBounds()
        far_corners = []
        for x in (b[0], b[1]):
            for y in (b[2], b[3]):
                for z in (b[4], b[5]):
                    nearest = min(math.dist((x, y, z), p) for p in pts)
                    if nearest > 2.0:
                        far_corners.append((x, y, z))
        self.assertGreaterEqual(len(far_corners), 2)
        for corner in far_corners + [(b[1] + 50.0, 0.0, 0.0)]:
            self.assertIsNone(value_at(grid, corner, "ver_stress"))


if __name__ == "__main__":
    unittest.main()
