"""Behaviour test of the task feature-section: section(grid, origin, normal) in report.py.

The test adds two arrays that are linear in the coordinates (the x coordinate and
the position itself) to a copy of the mesh. A linear field is interpolated exactly
along every element edge, so on the cut each such value must equal the position
of its point, whatever way the cut was made. The input mesh itself is not changed.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_section.FeatureTests.test_section
"""
import math
import unittest

import vtk

import feature_support as support


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grid = support.bracket()
        cls.work = vtk.vtkUnstructuredGrid()
        cls.work.ShallowCopy(grid)
        lin_x = vtk.vtkDoubleArray()
        lin_x.SetName("lin_x")
        lin_pos = vtk.vtkDoubleArray()
        lin_pos.SetName("lin_pos")
        lin_pos.SetNumberOfComponents(3)
        for p in support.points(grid):
            lin_x.InsertNextValue(p[0])
            lin_pos.InsertNextTuple3(*p)
        cls.work.GetPointData().AddArray(lin_x)
        cls.work.GetPointData().AddArray(lin_pos)

    def test_section(self):
        from report import section  # new name: import inside the method

        work = self.work
        b = work.GetBounds()
        origin = ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2)
        normal = (1.0, 1.0, 0.0)
        length = math.sqrt(2.0)
        cut = section(work, origin, normal)
        self.assertGreater(cut.GetNumberOfPoints(), 100)
        self.assertGreater(cut.GetNumberOfCells(), 100)
        self.assertEqual(cut.GetCell(0).GetCellDimension(), 2)  # surface geometry
        data = cut.GetPointData()
        for name in ("lin_x", "lin_pos", "ver_stress", "ver_disp", "surf"):
            self.assertIsNotNone(data.GetArray(name), f"array {name} is missing on the cut")
        lin_x, lin_pos, stress = data.GetArray("lin_x"), data.GetArray("lin_pos"), data.GetArray("ver_stress")
        self.assertEqual(lin_pos.GetNumberOfComponents(), 3)
        low, high = work.GetPointData().GetArray("ver_stress").GetRange()
        for i in range(cut.GetNumberOfPoints()):
            p = cut.GetPoint(i)
            distance = sum(n * (p[k] - origin[k]) for k, n in enumerate(normal)) / length
            self.assertAlmostEqual(distance, 0.0, delta=1e-5)             # on the plane
            self.assertAlmostEqual(lin_x.GetValue(i), p[0], delta=1e-5)    # scalar interpolated along edges
            for got, want in zip(lin_pos.GetTuple3(i), p):
                self.assertAlmostEqual(got, want, delta=1e-5)              # vector interpolated along edges
            self.assertGreaterEqual(stress.GetValue(i), low - 1e-9)        # stays between the end values
            self.assertLessEqual(stress.GetValue(i), high + 1e-9)
        # A plane that misses the part gives an empty result, not an error.
        miss = section(work, (b[1] + 100.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        self.assertEqual(miss.GetNumberOfPoints(), 0)
        self.assertEqual(miss.GetNumberOfCells(), 0)
        # The input is not changed.
        self.assertEqual(work.GetNumberOfPoints(), 129260)
        self.assertEqual(work.GetNumberOfCells(), 640197)


if __name__ == "__main__":
    unittest.main()
