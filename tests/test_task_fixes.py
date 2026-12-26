"""Tests for the relaxed behaviour tests of the feature tasks.

Behaviour only: a copy of eval/base_project and eval/behaviour_tests is built in a
temporary folder, a solution is applied to it as a text edit, and the named
behaviour test is run as a command (python -m unittest REF) with the tests folder
as the working folder, as the runner does. Each relaxed feature test must accept a
correct alternative solution that the old test rejected, and must still reject a
wrong one. The real bracket data (eval/data) and VTK are needed; when either is
missing the tests FAIL (nothing is skipped).

Run with the whole suite: uv run --python 3.12 python -m unittest discover -s tests
"""
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
DATA = EVAL / "data"
TIMEOUT = 600

VIEW_ANCHOR = "def element_nodes(grid, element):"
REPORT_ANCHOR = "def field_range(grid, name):"


def load_tasks():
    with open(EVAL / "tasks.toml", "rb") as handle:
        return {t["id"]: t for t in tomllib.load(handle)["task"]}


class Workspace(unittest.TestCase):
    """A fresh copy of the project and the behaviour tests per test."""

    def setUp(self):
        if not (DATA / "148.vtk").is_file():
            self.fail("the bracket data is missing, run eval/fetch_data.py first")
        tmp = tempfile.TemporaryDirectory(prefix="task_fixes_")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(EVAL / "base_project", self.root / "base_project", ignore=ignore)
        shutil.copytree(EVAL / "behaviour_tests", self.root / "behaviour_tests", ignore=ignore)

    def edit(self, filename, old, new):
        path = self.root / "base_project" / filename
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{old!r} must appear once in {filename}")
        path.write_text(text.replace(old, new), encoding="utf-8")

    def add_to_view(self, code):
        self.edit("view.py", VIEW_ANCHOR, code.strip("\n") + "\n\n\n" + VIEW_ANCHOR)

    def add_to_report(self, code):
        self.edit("report.py", REPORT_ANCHOR, code.strip("\n") + "\n\n\n" + REPORT_ANCHOR)

    def run_test(self, ref):
        env = dict(os.environ, BRACKET_DATA_DIR=str(DATA))
        done = subprocess.run([sys.executable, "-m", "unittest", ref], cwd=self.root / "behaviour_tests",
                              env=env, capture_output=True, timeout=TIMEOUT)
        return done.returncode == 0, (done.stdout + done.stderr).decode("utf-8", errors="replace")

    def assertPasses(self, ref):
        ok, text = self.run_test(ref)
        self.assertTrue(ok, text[-1500:])

    def assertFails(self, ref, mention=None):
        ok, text = self.run_test(ref)
        self.assertFalse(ok, "the test accepted a wrong solution")
        self.assertNotIn("SyntaxError", text)               # it must fail on behaviour, not on a typo
        self.assertNotIn("IndentationError", text)
        if mention:
            self.assertIn(mention, text)

    def apply_solution(self, task_id, *changes):
        """Apply the reference solution of a task; changes are (old, new) text pairs applied to it first."""
        block = load_tasks()[task_id]["solution"]
        block = block if isinstance(block, dict) else block[0]
        new = block["new"]
        for old, replacement in changes:
            self.assertIn(old, new, f"{old!r} is not in the reference solution")
            new = new.replace(old, replacement)
        self.edit(block["file"], block["old"], new)


# ---------------------------------------------------------------------------
COLOR = "feature_color_map.FeatureTests.test_colored_actor_and_bar"

COLOR_COMMON = '''
def _table(low, high):
    table = vtk.vtkLookupTable()
    table.SetRange(low, high)
    table.SetHueRange(0.667, 0.0)
    table.Build()
    return table
'''

COLOR_SEPARATE_BAR = COLOR_COMMON + '''

def make_colored_actor(surface, name, low, high):
    work = vtk.vtkPolyData()
    work.ShallowCopy(surface)
    work.GetPointData().SetActiveScalars(name)          # no SelectColorArray, no SetScalarRange
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(work)
    mapper.SetLookupTable(_table(low, high))
    mapper.UseLookupTableScalarRangeOn()
    mapper.ScalarVisibilityOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    return actor


def make_color_bar(actor):
    shown = actor.GetMapper().GetLookupTable()           # a table of its own, same range and colours
    bar = vtk.vtkScalarBarActor()
    bar.SetLookupTable(_table(*shown.GetRange()))
    return bar
'''

COLOR_TWO_COLOURS = '''
def make_colored_actor(surface, name, low, high):
    table = vtk.vtkLookupTable()
    table.SetNumberOfTableValues(2)
    table.SetTableValue(0, 0.0, 0.0, 1.0, 1.0)
    table.SetTableValue(1, 1.0, 0.0, 0.0, 1.0)
    table.SetRange(low, high)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(surface)
    mapper.SetLookupTable(table)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray(name)
    mapper.SetScalarRange(low, high)
    mapper.ScalarVisibilityOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    return actor


def make_color_bar(actor):
    bar = vtk.vtkScalarBarActor()
    bar.SetLookupTable(actor.GetMapper().GetLookupTable())
    return bar
'''


class ColorMapTests(Workspace):
    def test_reference_solution_passes(self):
        self.apply_solution("feature-color-map")
        self.assertPasses(COLOR)

    def test_separate_bar_table_and_scalar_range_from_the_table_pass(self):
        self.add_to_view(COLOR_SEPARATE_BAR)
        self.assertPasses(COLOR)

    def test_clean_project_fails(self):
        self.assertFails(COLOR)

    def test_a_two_colour_table_is_rejected(self):
        self.add_to_view(COLOR_TWO_COLOURS)
        self.assertFails(COLOR, "smooth scale")

    def test_a_bar_with_another_range_is_rejected(self):
        self.add_to_view(COLOR_SEPARATE_BAR.replace(
            "bar.SetLookupTable(_table(*shown.GetRange()))",
            "bar.SetLookupTable(_table(shown.GetRange()[0], 2 * shown.GetRange()[1]))"))
        self.assertFails(COLOR, "the bar shows another colour")


# ---------------------------------------------------------------------------
HIGHLIGHT = "feature_highlight.FeatureTests.test_highlight_actor"

HIGHLIGHT_POLY_VERTEX_AND_SURFACE = '''
def highlight_actor(grid, ids, kind):
    ids = [int(i) for i in ids]
    if kind == "node":
        points = vtk.vtkPoints()
        verts = vtk.vtkCellArray()
        verts.InsertNextCell(len(ids))                      # one poly-vertex cell for all nodes
        for k, node in enumerate(ids):
            points.InsertNextPoint(grid.GetPoint(node))
            verts.InsertCellPoint(k)
        data = vtk.vtkPolyData()
        data.SetPoints(points)
        data.SetVerts(verts)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
    else:
        chosen = vtk.vtkIdList()
        for element in ids:
            chosen.InsertNextId(element)
        extract = vtk.vtkExtractCells()
        extract.SetInputData(grid)
        extract.SetCellList(chosen)
        surface = vtk.vtkDataSetSurfaceFilter()             # the project's own surface pattern
        surface.SetInputConnection(extract.GetOutputPort())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(surface.GetOutputPort())
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(1.0, 0.55, 0.0)
    return actor
'''


class HighlightTests(Workspace):
    def test_reference_solution_passes(self):
        self.apply_solution("feature-highlight")
        self.assertPasses(HIGHLIGHT)

    def test_poly_vertex_nodes_and_surface_triangles_pass(self):
        self.add_to_view(HIGHLIGHT_POLY_VERTEX_AND_SURFACE)
        self.assertPasses(HIGHLIGHT)

    def test_clean_project_fails(self):
        self.assertFails(HIGHLIGHT)

    def test_an_extra_element_is_rejected(self):
        self.apply_solution("feature-highlight", ("for element in ids:", "for element in ids + [ids[0] + 1]:"))
        self.assertFails(HIGHLIGHT)

    def test_a_missing_element_in_the_triangle_form_is_rejected(self):
        self.add_to_view(HIGHLIGHT_POLY_VERTEX_AND_SURFACE.replace(
            "for element in ids:", "for element in ids[:-1]:"))
        self.assertFails(HIGHLIGHT)

    def test_an_extra_node_is_rejected(self):
        self.apply_solution("feature-highlight",
                            ("for k, node in enumerate(ids):", "for k, node in enumerate(ids + [ids[0] + 1]):"))
        self.assertFails(HIGHLIGHT, "exactly the asked nodes")

    def test_nodes_drawn_as_something_else_than_vertices_are_rejected(self):
        # Every node in a one-point line cell: not drawn as a vertex.
        self.apply_solution("feature-highlight", ("data.SetVerts(verts)", "data.SetLines(verts)"))
        self.assertFails(HIGHLIGHT)

    def test_elements_drawn_as_their_corner_points_only_are_rejected(self):
        self.add_to_view('''
def highlight_actor(grid, ids, kind):
    points = vtk.vtkPoints()
    verts = vtk.vtkCellArray()
    k = 0
    for item in [int(i) for i in ids]:
        nodes = [grid.GetCell(item).GetPointIds().GetId(j) for j in range(4)] if kind == "element" else [item]
        for node in nodes:
            points.InsertNextPoint(grid.GetPoint(node))
            verts.InsertNextCell(1)
            verts.InsertCellPoint(k)
            k += 1
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    data.SetVerts(verts)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(1.0, 0.55, 0.0)
    return actor
''')
        self.assertFails(HIGHLIGHT)


# ---------------------------------------------------------------------------
DEFORMED = "feature_deformed.FeatureTests.test_deformed"
HIDE = "feature_hide_show.FeatureTests.test_hide_and_show"

SINGLE_PRECISION = '''
    single = vtk.vtkFloatArray()
    single.DeepCopy({out}.GetPoints().GetData())
    points = vtk.vtkPoints()
    points.SetData(single)
    {out}.SetPoints(points)
'''


class DeformedTests(Workspace):
    def test_reference_solution_passes(self):
        self.apply_solution("feature-deformed")
        self.assertPasses(DEFORMED)

    def test_single_precision_points_pass(self):
        self.apply_solution("feature-deformed", (
            "    return warp.GetOutput()",
            "    out = warp.GetOutput()" + SINGLE_PRECISION.format(out="out") + "    return out"))
        # The result really is single precision, and the old 6-decimal test would have refused it.
        self.assertPasses(DEFORMED)

    def test_clean_project_fails(self):
        self.assertFails(DEFORMED)

    def test_a_wrong_scale_is_rejected(self):
        self.apply_solution("feature-deformed", ("SetScaleFactor(scale)", "SetScaleFactor(scale * 1.01)"))
        self.assertFails(DEFORMED, "wrong position")

    def test_a_changed_input_says_what_changed(self):
        self.add_to_report('''
def deformed(grid, case, scale):
    grid.GetPointData().SetActiveVectors(case + "_disp")       # touches the input
    warp = vtk.vtkWarpVector()
    warp.SetInputData(grid)
    warp.SetScaleFactor(scale)
    warp.Update()
    return warp.GetOutput()
''')
        self.assertFails(DEFORMED, "the input mesh changed")


class HideShowTests(Workspace):
    def test_reference_solution_passes(self):
        self.apply_solution("feature-hide-show")
        self.assertPasses(HIDE)

    def test_single_precision_points_pass(self):
        self.apply_solution("feature-hide-show", (
            "        extract.Update()\n        return extract.GetOutput()",
            "        extract.Update()\n        out = extract.GetOutput()"
            + SINGLE_PRECISION.format(out="out").replace("\n    ", "\n        ")
            + "        return out"))
        self.assertPasses(HIDE)

    def test_clean_project_fails(self):
        self.assertFails(HIDE)

    def test_shifted_corners_are_rejected(self):
        self.apply_solution("feature-hide-show", (
            "        extract.Update()\n        return extract.GetOutput()",
            "        extract.Update()\n"
            "        shift = vtk.vtkTransform()\n        shift.Translate(0.01, 0.0, 0.0)\n"
            "        moved = vtk.vtkTransformFilter()\n        moved.SetTransform(shift)\n"
            "        moved.SetInputData(extract.GetOutput())\n        moved.Update()\n"
            "        return moved.GetOutput()"))
        self.assertFails(HIDE, "is not the corners of element")


# ---------------------------------------------------------------------------
SURFACE_TASK = "code-surface-numbers"


class SurfaceNumbersTests(Workspace):
    def named_test(self):
        return load_tasks()[SURFACE_TASK]["test"]

    def test_the_task_names_the_locate_test(self):
        self.assertEqual(self.named_test(), "test_base_project.ViewTests.test_locate_reports_original_numbers")

    def test_passes_on_the_clean_project(self):
        self.assertPasses(self.named_test())

    def test_fails_after_the_setup(self):
        setup = load_tasks()[SURFACE_TASK]["setup"]
        self.edit(setup["file"], setup["old"], setup["new"])
        self.assertFails(self.named_test())

    def test_a_fix_that_restores_only_the_node_numbers_is_not_enough(self):
        setup = load_tasks()[SURFACE_TASK]["setup"]
        self.edit(setup["file"], setup["old"], setup["new"])
        self.edit("view.py", "    surface.SetInputData(grid)\n",
                  "    surface.SetInputData(grid)\n    surface.PassThroughPointIdsOn()\n"
                  "    surface.SetOriginalPointIdsName(\"node_id\")\n")
        self.assertFails(self.named_test())

    def test_the_real_fix_passes(self):
        setup = load_tasks()[SURFACE_TASK]["setup"]
        self.edit(setup["file"], setup["old"], setup["new"])
        self.edit(setup["file"], setup["new"], setup["old"])
        self.assertPasses(self.named_test())


class LocalModelLimitTests(unittest.TestCase):
    def test_local_output_limit_is_4096(self):
        text = (ROOT / "caeagent" / "providers.py").read_text(encoding="utf-8")
        self.assertIn("LOCAL_NUM_PREDICT = 4096", text)


if __name__ == "__main__":
    unittest.main()
