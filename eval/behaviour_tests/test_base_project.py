"""Behaviour tests for eval/base_project (SimJEB bracket 148). No window is opened.

The tests need the real data in eval/data (run eval/fetch_data.py once). When the
data is missing they FAIL with a message that names the fetch script; nothing is
skipped. The window code (show and its key handling) is not tested.

Run from the repository root:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest discover -s eval/behaviour_tests
"""
import csv
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base_project"))

import vtk  # noqa: E402,F401

import mesh_io  # noqa: E402
import report  # noqa: E402
import view  # noqa: E402

_CACHE = {}


def bracket():
    """The loaded bracket, read once per test run."""
    if "grid" not in _CACHE:
        try:
            _CACHE["grid"] = mesh_io.load_bracket()
        except FileNotFoundError as error:
            raise AssertionError(f"bracket data is missing, run eval/fetch_data.py first: {error}")
    return _CACHE["grid"]


def csv_rows():
    if "rows" not in _CACHE:
        with open(mesh_io.data_path("148field.csv"), newline="") as handle:
            _CACHE["rows"] = list(csv.DictReader(handle))
    return _CACHE["rows"]


def surface():
    if "surface" not in _CACHE:
        _CACHE["surface"] = view.numbered_surface(bracket())
    return _CACHE["surface"]


class LoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = bracket()
        cls.rows = csv_rows()

    def test_mesh_size(self):
        info = report.mesh_summary(self.grid)
        self.assertEqual(info["nodes"], 129260)
        self.assertEqual(info["elements"], 640197)
        self.assertEqual(info["cell_types"], ["vtkTetra"])
        for got, want in zip(info["size"], (106.52, 180.16, 62.50)):
            self.assertAlmostEqual(got, want, delta=0.01)
        self.assertAlmostEqual(info["volume"], 130190.6, delta=0.5)

    def test_result_arrays_exist(self):
        data = self.grid.GetPointData()
        for case in ("ver", "hor", "dia", "tor"):
            self.assertEqual(data.GetArray(case + "_stress").GetNumberOfComponents(), 1)
            self.assertEqual(data.GetArray(case + "_magdisp").GetNumberOfComponents(), 1)
            self.assertEqual(data.GetArray(case + "_disp").GetNumberOfComponents(), 3)
            self.assertEqual(data.GetArray(case + "_stress").GetNumberOfTuples(), 129260)
        self.assertEqual(data.GetArray("surf").GetNumberOfTuples(), 129260)

    def test_results_follow_csv_order(self):
        self.assertEqual(len(self.rows), self.grid.GetNumberOfPoints())
        data = self.grid.GetPointData()
        for i in (0, 1, 777, 64629, 129258, 129259):
            row = self.rows[i]
            for got, key in zip(self.grid.GetPoint(i), "xyz"):
                self.assertAlmostEqual(got, float(row[key]), delta=0.001)
            self.assertAlmostEqual(data.GetArray("ver_stress").GetValue(i), float(row["ver_stress"]), places=3)
            self.assertAlmostEqual(data.GetArray("tor_magdisp").GetValue(i), float(row["tor_magdisp"]), places=5)
            want = [float(row[f"hor_{axis}disp"]) for axis in "xyz"]
            for got, expected in zip(data.GetArray("hor_disp").GetTuple3(i), want):
                self.assertAlmostEqual(got, expected, places=5)
            self.assertEqual(data.GetArray("surf").GetValue(i), int(row["surf"]))

    def test_surface_flag_count(self):
        array = self.grid.GetPointData().GetArray("surf")
        flagged = sum(1 for i in range(array.GetNumberOfTuples()) if array.GetValue(i) != 0)
        self.assertEqual(flagged, 50994)
        self.assertEqual(array.GetRange(), (0.0, 3.0))

    def test_displacement_vector_matches_its_length(self):
        data = self.grid.GetPointData()
        for case in ("ver", "dia"):
            for i in (5, 19704, 100000):
                length = math.sqrt(sum(v * v for v in data.GetArray(case + "_disp").GetTuple3(i)))
                self.assertAlmostEqual(length, data.GetArray(case + "_magdisp").GetValue(i), places=4)

    def test_missing_data_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as empty:
            with mock.patch.dict(os.environ, {"BRACKET_DATA_DIR": empty}):
                with self.assertRaises(FileNotFoundError) as caught:
                    mesh_io.load_bracket()
        self.assertIn("fetch_data.py", str(caught.exception))


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = bracket()

    def test_field_ranges(self):
        expected = {"ver": (0.616, 1719.315), "hor": (0.236, 1225.197),
                    "dia": (0.349, 792.345), "tor": (0.138, 364.211)}
        for case, (low, high) in expected.items():
            got = report.field_range(self.grid, case + "_stress")
            self.assertAlmostEqual(got[0], low, places=2)
            self.assertAlmostEqual(got[1], high, places=2)
        self.assertAlmostEqual(report.field_range(self.grid, "ver_magdisp")[1], 2.491, places=3)

    def test_vector_field_range_is_its_length(self):
        self.assertAlmostEqual(report.field_range(self.grid, "ver_disp")[1], 2.491, places=3)

    def test_node_of_largest_value_is_a_row_of_the_csv(self):
        node, value = report.node_of_max(self.grid, "ver_stress")
        rows = csv_rows()
        best = max(range(len(rows)), key=lambda i: float(rows[i]["ver_stress"]))
        self.assertEqual(node, best)
        self.assertAlmostEqual(value, 1719.315, places=2)
        self.assertEqual(int(rows[node]["id"]), node + 1)

    def test_element_volume_range(self):
        low, high = report.volume_range(self.grid)
        self.assertGreater(low, 0.0)
        self.assertAlmostEqual(low, 9.9e-5, delta=1e-5)
        self.assertAlmostEqual(high, 6.544, places=2)

    def test_aspect_ratio_range(self):
        low, high = report.aspect_ratio_range(self.grid)
        self.assertGreaterEqual(low, 1.0)
        self.assertAlmostEqual(high, 18.74, places=1)


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = bracket()
        cls.surface = surface()

    def test_surface_keeps_node_positions_and_numbers(self):
        surf = self.surface
        self.assertGreater(surf.GetNumberOfCells(), 0)
        node_ids = surf.GetPointData().GetArray("node_id")
        for i in range(0, surf.GetNumberOfPoints(), 997):
            node = int(node_ids.GetValue(i))
            for got, want in zip(surf.GetPoint(i), self.grid.GetPoint(node)):
                self.assertAlmostEqual(got, want, places=6)

    def test_surface_nodes_are_the_flagged_surface_nodes(self):
        flags = self.grid.GetPointData().GetArray("surf")
        node_ids = self.surface.GetPointData().GetArray("node_id")
        on_surface = {int(node_ids.GetValue(i)) for i in range(node_ids.GetNumberOfTuples())}
        flagged = {i for i in range(flags.GetNumberOfTuples()) if flags.GetValue(i) != 0}
        self.assertEqual(on_surface, flagged)

    def test_every_face_nodes_belong_to_its_element(self):
        surf = self.surface
        node_ids = surf.GetPointData().GetArray("node_id")
        element_ids = surf.GetCellData().GetArray("element_id")
        for face in range(0, surf.GetNumberOfCells(), 331):
            corners = surf.GetCell(face).GetPointIds()
            face_nodes = {int(node_ids.GetValue(corners.GetId(k))) for k in range(corners.GetNumberOfIds())}
            element = int(element_ids.GetValue(face))
            self.assertTrue(face_nodes <= set(view.element_nodes(self.grid, element)))

    def test_element_nodes_of_a_tetrahedron(self):
        nodes = view.element_nodes(self.grid, 0)
        self.assertEqual(len(nodes), 4)
        self.assertEqual(len(set(nodes)), 4)
        self.assertTrue(all(0 <= n < 129260 for n in nodes))

    def test_locate_reports_original_numbers(self):
        surf = self.surface
        node_ids = surf.GetPointData().GetArray("node_id")
        face = 1234
        corner = surf.GetCell(face).GetPointIds().GetId(0)
        found = view.locate(self.grid, surf, face, surf.GetPoint(corner))
        self.assertEqual(found["element"], int(surf.GetCellData().GetArray("element_id").GetValue(face)))
        self.assertEqual(found["nodes"], view.element_nodes(self.grid, found["element"]))
        self.assertEqual(found["nearest_node"], int(node_ids.GetValue(corner)))
        self.assertIn(found["nearest_node"], found["nodes"])


if __name__ == "__main__":
    unittest.main()
