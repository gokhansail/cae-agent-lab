"""Behaviour test of the task feature-deformed: deformed(grid, case, scale) in report.py.

Expected positions come straight from the node coordinates and the displacement
arrays of the loaded mesh, checked on a sample of nodes that includes both ends.
Coordinates are compared with an absolute tolerance of 1e-4 (the new points may be
single precision).
The input mesh must not change and the connectivity must stay the same.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_deformed.FeatureTests.test_deformed
"""
import unittest

import feature_support as support


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()

    def element_nodes(self, mesh, element):
        ids = mesh.GetCell(element).GetPointIds()
        return [ids.GetId(k) for k in range(ids.GetNumberOfIds())]

    def test_deformed(self):
        from report import deformed  # new name: import inside the method

        grid = self.grid
        count = grid.GetNumberOfPoints()
        sample = [0, 1, 777, 64629, count - 2, count - 1] + list(range(0, count, 997))
        before = [grid.GetPoint(i) for i in sample]
        stamp = grid.GetMTime()
        cells = grid.GetNumberOfCells()
        element_sample = list(range(0, cells, 331)) + [cells - 1]
        for case, scale in (("ver", 10.0), ("tor", -3.5), ("hor", 0.0)):
            disp = grid.GetPointData().GetArray(case + "_disp")
            moved = deformed(grid, case, scale)
            self.assertIsNot(moved, grid)
            self.assertEqual(moved.GetNumberOfPoints(), count)
            self.assertEqual(moved.GetNumberOfCells(), cells)
            for i in sample:
                want = [x + scale * d for x, d in zip(grid.GetPoint(i), disp.GetTuple3(i))]
                for got, expected in zip(moved.GetPoint(i), want):
                    self.assertAlmostEqual(got, expected, delta=1e-4,
                                           msg=f"node {i}, case {case}, scale {scale}: wrong position")
            for element in element_sample:
                self.assertEqual(self.element_nodes(moved, element), self.element_nodes(grid, element))
            self.assertEqual([grid.GetPoint(i) for i in sample], before,
                             "the input mesh changed: its node coordinates moved")
            self.assertEqual(grid.GetMTime(), stamp,
                             "the input mesh changed: its modification time moved (the points, the cells or an array "
                             "setting such as the active vectors were touched)")
        self.assertEqual(grid.GetPointData().GetNumberOfArrays(), 13,
                         "the input mesh changed: its number of node arrays is not 13 any more")


if __name__ == "__main__":
    unittest.main()
