"""Behaviour test of the task feature-hide-show: class ElementVisibility in view.py.

The test reads the mesh returned by visible(): which original element numbers it
carries in element_id, whether each of its cells is the right original element
(same corner coordinates within 1e-3, so single precision points are fine), and whether the node results travel with it.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_hide_show.FeatureTests.test_hide_and_show
"""
import unittest

import feature_support as support


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = support.bracket()

    def numbers(self, mesh):
        array = mesh.GetCellData().GetArray("element_id")
        self.assertIsNotNone(array, "visible() has no element_id array on its cells")
        return [int(array.GetValue(i)) for i in range(array.GetNumberOfTuples())]

    def check_cells(self, mesh, numbers):
        grid = self.grid
        pts = support.points(grid)
        flat = support.corners(grid)
        stress = grid.GetPointData().GetArray("ver_stress")
        shown = mesh.GetPointData().GetArray("ver_stress")
        self.assertIsNotNone(shown, "the node results are missing on the visible mesh")
        for c in range(0, mesh.GetNumberOfCells(), 997):
            element = numbers[c]
            ids = mesh.GetCell(c).GetPointIds()
            got = [mesh.GetPoint(ids.GetId(k)) for k in range(4)]
            self.assertIsNotNone(support.match_points(got, [pts[n] for n in flat[4 * element:4 * element + 4]]),
                                 f"cell {c} is not the corners of element {element} (tolerance 1e-3)")
            self.assertEqual(sorted(shown.GetValue(ids.GetId(k)) for k in range(4)),
                             sorted(stress.GetValue(n) for n in flat[4 * element:4 * element + 4]))

    def test_hide_and_show(self):
        from view import ElementVisibility  # new name: import inside the method

        grid = self.grid
        total = grid.GetNumberOfCells()
        stamp = grid.GetMTime()
        visibility = ElementVisibility(grid)

        everything = visibility.visible()
        self.assertEqual(everything.GetNumberOfCells(), total)
        numbers = self.numbers(everything)
        self.assertEqual(sorted(numbers), list(range(total)))
        self.check_cells(everything, numbers)

        visibility.hide([0, 5, 640196])
        mesh = visibility.visible()
        numbers = self.numbers(mesh)
        self.assertEqual(len(numbers), total - 3)
        self.assertFalse({0, 5, 640196} & set(numbers))
        self.check_cells(mesh, numbers)

        visibility.hide([10, 5])                                        # accumulates, 5 only once
        mesh = visibility.visible()
        numbers = self.numbers(mesh)
        self.assertEqual(len(numbers), total - 4)
        self.assertFalse({0, 5, 10, 640196} & set(numbers))
        self.check_cells(mesh, numbers)

        visibility.show_all()
        mesh = visibility.visible()
        self.assertEqual(mesh.GetNumberOfCells(), total)
        self.assertEqual(sorted(self.numbers(mesh)), list(range(total)))

        visibility.hide([7])                                            # hiding works again after show_all
        self.assertEqual(visibility.visible().GetNumberOfCells(), total - 1)

        self.assertEqual(grid.GetNumberOfCells(), total)                # the input is untouched
        self.assertEqual(grid.GetMTime(), stamp)
        self.assertIsNone(grid.GetCellData().GetArray("element_id"))


if __name__ == "__main__":
    unittest.main()
