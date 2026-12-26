"""Behaviour test of the task feature-box-elements: select_elements_in_box(grid, bounds) in report.py.

Expected values are computed in plain Python from the node coordinates and the
element connectivity. Time limit: 40 boxes in 30 s in total. The reference
solution needs about 0.18 s per box (7 s for the 40); a plain Python loop over all
640197 elements needs about 1.4 to 2.3 s per box (60 s or more for the 40).

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_box_elements.FeatureTests.test_select_elements_in_box
"""
import unittest

import feature_support as support

TIME_LIMIT_SECONDS = 30.0


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()

    def test_select_elements_in_box(self):
        from report import select_elements_in_box  # new name: import inside the method

        grid = self.grid
        all_boxes = support.boxes(grid, 40)
        # Correctness on a few boxes, including borders that touch node coordinates exactly.
        p = support.points(grid)[100]
        touching = (p[0] - 5, p[0], p[1] - 5, p[1], p[2] - 5, p[2])
        for box in (all_boxes[0], all_boxes[13], all_boxes[39], touching):
            expected = support.elements_with_nodes_in(grid, set(support.nodes_in_box(grid, box)))
            self.assertGreater(len(expected), 0)
            got = select_elements_in_box(grid, box)
            self.assertEqual([int(i) for i in got], expected)
        far = (1000.0, 1001.0, 1000.0, 1001.0, 1000.0, 1001.0)
        self.assertEqual(list(select_elements_in_box(grid, far)), [])
        whole = tuple(grid.GetBounds())
        self.assertEqual(list(select_elements_in_box(grid, whole)), list(range(grid.GetNumberOfCells())))
        # Speed on many boxes.
        support.timed_calls(self, select_elements_in_box, [(grid, box) for box in all_boxes], TIME_LIMIT_SECONDS)


if __name__ == "__main__":
    unittest.main()
