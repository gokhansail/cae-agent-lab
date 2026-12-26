"""Behaviour test of the task feature-highlight: highlight_actor(grid, ids, kind) in view.py.

No window is opened. The test reads the geometry under the actor and compares it with
the loaded mesh, with a small tolerance on coordinates (a solution may keep single
precision points).
  node actor     the points are exactly the asked nodes and every point is drawn by
                 a vertex or poly-vertex cell (nothing else is in the data).
  element actor  either whole tetrahedra, or the four boundary triangles of each asked
                 element; in both cases exactly the asked elements, no more, no less.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_highlight.FeatureTests.test_highlight_actor
"""
import unittest

import vtk

import feature_support as support

BODY_GREY = (0.8, 0.82, 0.86)
VERTEX_TYPES = {vtk.VTK_VERTEX, vtk.VTK_POLY_VERTEX}


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()

    def geometry(self, actor):
        mapper = actor.GetMapper()
        mapper.Update()
        return mapper.GetInputDataObject(0, 0)

    def check_nodes(self, data, nodes):
        pts = support.points(self.grid)
        want = [pts[n] for n in nodes]
        got = [data.GetPoint(i) for i in range(data.GetNumberOfPoints())]
        self.assertEqual(len(got), len(want), "the actor does not hold exactly the asked nodes")
        self.assertIsNotNone(support.match_points(got, want), "the actor's points are not the asked nodes")
        drawn = set()
        for c in range(data.GetNumberOfCells()):
            self.assertIn(data.GetCellType(c), VERTEX_TYPES, "the node actor holds something besides vertices")
            ids = data.GetCell(c).GetPointIds()
            drawn.update(ids.GetId(k) for k in range(ids.GetNumberOfIds()))
        self.assertEqual(drawn, set(range(len(got))), "some asked node is not drawn as a vertex")

    def check_elements(self, data, elements):
        pts = support.points(self.grid)
        flat = support.corners(self.grid)
        corner_nodes = sorted({n for e in elements for n in flat[4 * e:4 * e + 4]})
        corner_points = [pts[n] for n in corner_nodes]
        cells = data.GetNumberOfCells()
        self.assertGreater(cells, 0)
        kinds = {data.GetCellType(c) for c in range(cells)}
        shown = []
        for c in range(cells):
            ids = data.GetCell(c).GetPointIds()
            got = [data.GetPoint(ids.GetId(k)) for k in range(ids.GetNumberOfIds())]
            matched = support.match_points(got, corner_points)
            self.assertIsNotNone(matched, "the element actor shows a point that is not a corner of an asked element")
            shown.append(frozenset(corner_nodes[k] for k in matched))
        if kinds == {vtk.VTK_TETRA}:                                   # whole tetrahedra
            want = {frozenset(flat[4 * e:4 * e + 4]) for e in elements}
            self.assertEqual(cells, len(elements), "not exactly the asked elements")
        elif kinds == {vtk.VTK_TRIANGLE}:                              # the four boundary triangles of each
            want = set()
            for e in elements:
                a, b, c, d = flat[4 * e:4 * e + 4]
                want.update(frozenset(face) for face in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)))
            self.assertEqual(cells, 4 * len(elements), "not the four triangles of every asked element")
        else:
            self.fail(f"the element actor holds cell types {sorted(kinds)}; expected whole tetrahedra or triangles")
        self.assertEqual(set(shown), want, "the shown elements are not exactly the asked ones")

    def test_highlight_actor(self):
        from view import highlight_actor  # new name: import inside the method

        grid = self.grid
        stamp, point_count, cell_count = grid.GetMTime(), grid.GetNumberOfPoints(), grid.GetNumberOfCells()
        arrays = grid.GetPointData().GetNumberOfArrays()

        nodes = [5, 777, 40000, 64629, 129259]
        actor = highlight_actor(grid, nodes, "node")
        self.check_nodes(self.geometry(actor), nodes)

        elements = [0, 12345, 300000, 640196]
        actor2 = highlight_actor(grid, elements, "element")
        self.check_elements(self.geometry(actor2), elements)

        for each in (actor, actor2):
            colour = tuple(round(v, 3) for v in each.GetProperty().GetColor())
            self.assertNotEqual(colour, (1.0, 1.0, 1.0))                # a colour of its own
            self.assertNotEqual(colour, BODY_GREY)

        # The input mesh is untouched.
        self.assertEqual(grid.GetMTime(), stamp)
        self.assertEqual(grid.GetNumberOfPoints(), point_count)
        self.assertEqual(grid.GetNumberOfCells(), cell_count)
        self.assertEqual(grid.GetPointData().GetNumberOfArrays(), arrays)


if __name__ == "__main__":
    unittest.main()
