"""Behaviour test of the task feature-threshold: elements_above(grid, name, level) in report.py.

Expected values are computed in plain Python from the node values of the mesh
and the element connectivity. One level equals a node value exactly, so
"at or above" is tested at the border.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_threshold.FeatureTests.test_elements_above
"""
import unittest

import feature_support as support


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()

    def expected(self, name, level):
        array = self.grid.GetPointData().GetArray(name)
        ok = {i for i in range(array.GetNumberOfTuples()) if array.GetValue(i) >= level}
        return support.elements_with_nodes_in(self.grid, ok)

    def test_elements_above(self):
        from report import elements_above  # new name: import inside the method

        grid = self.grid
        stress = grid.GetPointData().GetArray("ver_stress")
        cases = [("ver_stress", stress.GetValue(500)),   # a level equal to a node value
                 ("ver_stress", 300.0),
                 ("tor_magdisp", 0.05)]
        for name, level in cases:
            want = self.expected(name, level)
            self.assertGreater(len(want), 0)
            self.assertLess(len(want), grid.GetNumberOfCells())
            self.assertEqual([int(i) for i in elements_above(grid, name, level)], want)
        self.assertEqual(list(elements_above(grid, "ver_stress", 1e9)), [])
        everything = elements_above(grid, "ver_stress", -1.0)
        self.assertEqual(len(everything), grid.GetNumberOfCells())
        self.assertEqual(int(everything[0]), 0)
        self.assertEqual(int(everything[-1]), grid.GetNumberOfCells() - 1)


if __name__ == "__main__":
    unittest.main()
