"""Behaviour test of the FAKE feature example in tasks.example.toml.

The module is named feature_*.py on purpose: `unittest discover` only picks up
test*.py, so this test does not belong to the baseline suite (it fails on the
clean project until the feature exists). The new name is imported inside the
test method, so the module itself always loads. It needs the real data in
eval/data (run eval/fetch_data.py once).

Run the single test with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_example.FeatureTests.test_isosurface_area
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base_project"))

from mesh_io import load_bracket  # noqa: E402


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.grid = load_bracket()
        except FileNotFoundError as error:
            raise AssertionError(f"bracket data is missing, run eval/fetch_data.py first: {error}")

    def test_isosurface_area(self):
        from report import isosurface_area  # new name: import inside the method

        area = isosurface_area(self.grid, "ver_stress", 500.0)
        self.assertAlmostEqual(area, 3410.5, delta=5.0)
        self.assertEqual(isosurface_area(self.grid, "ver_stress", 5000.0), 0.0)
        self.assertEqual(isosurface_area(self.grid, "ver_stress", 0.0), 0.0)
        self.assertGreater(isosurface_area(self.grid, "ver_stress", 100.0),
                           isosurface_area(self.grid, "ver_stress", 1000.0))
        self.assertGreater(isosurface_area(self.grid, "ver_magdisp", 1.0), 0.0)


if __name__ == "__main__":
    unittest.main()
