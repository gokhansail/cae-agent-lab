"""Behaviour test of the task feature-color-map: make_colored_actor and make_color_bar in view.py.

No window is opened. The colours are read from the mapper after it has mapped the
surface (its own colour mapping), at the surface nodes. No structure is tested: not
the array name on the mapper, not the mapper's range, not whether the bar shares the
table of the actor. The bar is judged by the colours its table gives.

Run with eval/behaviour_tests as the working directory:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python -m unittest feature_color_map.FeatureTests.test_colored_actor_and_bar
"""
import unittest

import feature_support as support

BAR_TOLERANCE = 0.03     # colour channels of the bar's table against the mapped colours (0 to 1)


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = support.surface()

    def mapped_colours(self, actor):
        mapper = actor.GetMapper()
        mapper.Update()
        mapper.MapScalars(1.0)
        colours = mapper.GetColorMapColors()
        self.assertIsNotNone(colours, "the mapper does not map the array to colours")
        self.assertEqual(colours.GetNumberOfTuples(), self.surface.GetNumberOfPoints(),
                         "the colours are not one per surface node")
        return colours

    def test_colored_actor_and_bar(self):
        from view import make_color_bar, make_colored_actor  # new names: import inside the method

        for name, low_factor, high_factor in (("ver_stress", 0.0, 1.0), ("ver_magdisp", 0.1, 0.8)):
            array = self.surface.GetPointData().GetArray(name)
            values = [array.GetValue(i) for i in range(array.GetNumberOfTuples())]
            lo, hi = min(values), max(values)
            low, high = lo + low_factor * (hi - lo), lo + high_factor * (hi - lo)
            actor = make_colored_actor(self.surface, name, low, high)
            self.assertTrue(actor.GetMapper().GetScalarVisibility())
            colours = self.mapped_colours(actor)

            below = [i for i, v in enumerate(values) if v <= low]
            above = [i for i, v in enumerate(values) if v >= high]
            between = [i for i, v in enumerate(values) if low < v < high]
            self.assertTrue(below and above and len(between) > 100)
            for i in below:                                   # blue at or below low (also: the nearest end)
                r, g, b, _ = colours.GetTuple4(i)
                self.assertLess(r, 60, f"{name}: a node at or below low is not blue")
                self.assertLess(g, 60)
                self.assertGreater(b, 195)
            for i in above:                                   # red at or above high
                r, g, b, _ = colours.GetTuple4(i)
                self.assertGreater(r, 195, f"{name}: a node at or above high is not red")
                self.assertLess(g, 60)
                self.assertLess(b, 60)
            distinct = {colours.GetTuple4(i)[:3] for i in between}
            self.assertGreaterEqual(len(distinct), 5, f"{name}: no smooth scale between the two ends "
                                                     f"({len(distinct)} colours in between)")

            bar = make_color_bar(actor)
            self.assertTrue(bar.IsA("vtkActor2D"))
            table = bar.GetLookupTable()
            self.assertIsNotNone(table, "the colour bar has no table")
            ordered = sorted(range(len(values)), key=values.__getitem__)
            sample = [ordered[k] for k in range(0, len(ordered), max(1, len(ordered) // 40))]
            sample += [ordered[0], ordered[-1]] + below[:3] + above[:3]
            for i in sample:
                got = [0.0, 0.0, 0.0]
                table.GetColor(values[i], got)
                want = colours.GetTuple4(i)
                for channel in range(3):
                    self.assertAlmostEqual(got[channel], want[channel] / 255.0, delta=BAR_TOLERANCE,
                                           msg=f"{name}: the bar shows another colour than the surface "
                                               f"at the value {values[i]:.4g} (range {low:.4g} to {high:.4g})")


if __name__ == "__main__":
    unittest.main()
