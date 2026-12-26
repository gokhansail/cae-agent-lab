"""Behaviour test of the task feature-box-nodes: select_nodes_in_box(grid, bounds) in report.py.

Expected values are computed in plain Python from the node coordinates. Time
limit: 20 boxes in 10 s in total. The reference solution needs about 0.04 s per
box; a plain Python loop over the 129260 nodes needs about 0.03 s per box, so
this limit only guards against pathological solutions and cannot tell a loop
from the library at this mesh size.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_box_nodes.FeatureTests.test_select_nodes_in_box
"""
import unittest

import feature_support as support

TIME_LIMIT_SECONDS = 10.0


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()

    def test_select_nodes_in_box(self):
        from report import select_nodes_in_box  # new name: import inside the method

        grid = self.grid
        all_boxes = support.boxes(grid, 20)
        p = support.points(grid)[100]
        touching = (p[0] - 5, p[0], p[1] - 5, p[1], p[2] - 5, p[2])
        for box in all_boxes + [touching]:
            expected = support.nodes_in_box(grid, box)
            self.assertGreater(len(expected), 0)
            self.assertEqual([int(i) for i in select_nodes_in_box(grid, box)], expected)
        self.assertIn(100, [int(i) for i in select_nodes_in_box(grid, touching)])
        far = (1000.0, 1001.0, 1000.0, 1001.0, 1000.0, 1001.0)
        self.assertEqual(list(select_nodes_in_box(grid, far)), [])
        support.timed_calls(self, select_nodes_in_box, [(grid, box) for box in all_boxes], TIME_LIMIT_SECONDS)


if __name__ == "__main__":
    unittest.main()
