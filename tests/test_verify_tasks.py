"""Behaviour tests for eval/verify_tasks.py.

The verifier is run as a command on a small fake project and fake test modules
built in a temporary directory (--base-project, --tests-dir). Standard library
only, no VTK, no network. The verifier only imports VTK as an environment check,
so these tests pass --vtk-module json (a standard-library module) to stand in for
it; one test names a module that does not exist to prove the "NOT RUN" exit.
Needs Python 3.11 or newer (tomllib); on older versions these tests fail loudly.
Run them with: uv run --no-project --python 3.12 python -m unittest discover -s tests
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

VERIFIER = Path(__file__).resolve().parent.parent / "eval" / "verify_tasks.py"

BASE_FILE = "VALUE = 1\nOTHER = 1\n"
HEADER = (
    "import os\nimport sys\nimport unittest\n\n"
    "sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'proj'))\n\n"
)
DEFECT_TEST = HEADER + (
    "class Checks(unittest.TestCase):\n"
    "    def test_value(self):\n"
    "        import a\n"
    "        self.assertEqual(a.VALUE, 1)\n\n"
    "    def test_other(self):\n"
    "        import a\n"
    "        self.assertEqual(a.OTHER, 1)\n\n"
    "    def test_value_with_data_dir(self):\n"
    "        import a\n"
    "        folder = os.environ['BRACKET_DATA_DIR']\n"
    "        self.assertTrue(os.path.isabs(folder))\n"
    "        self.assertTrue(os.path.isfile(os.path.join(folder, 'marker.txt')))\n"
    "        self.assertEqual(a.VALUE, 1)\n"
    "\n"
    "    def test_wrong_expectation(self):\n"
    "        import a\n"
    "        self.assertEqual(a.VALUE, 5)\n\n"
    "    def test_sleeps(self):\n"
    "        import time\n"
    "        time.sleep(30)\n"
)
BASELINE_TEST = HEADER + (
    "class Baseline(unittest.TestCase):\n"
    "    def test_value_is_one(self):\n"
    "        import a\n"
    "        self.assertEqual(a.VALUE, 1)\n"
)
FEATURE_TEST = HEADER + (
    "class Feature(unittest.TestCase):\n"
    "    def test_double(self):\n"
    "        from a import double\n"
    "        self.assertEqual(double(2), 4)\n\n"
    "    def test_already_true(self):\n"
    "        import a\n"
    "        self.assertEqual(a.VALUE, 1)\n"
)
TOP_IMPORT_TEST = HEADER + (
    "import a  # imported at module level\n\n\n"
    "class Top(unittest.TestCase):\n"
    "    def test_value(self):\n"
    "        self.assertEqual(a.VALUE, 1)\n"
)
BROKEN_TEST = "def broken(:\n"

GOOD_DOUBLE = "def double(x):\n    return x * 2\n"
BAD_DOUBLE = "def double(x):\n    return x + 3\n"


def toml_value(value):
    return json.dumps(value)


def task_text(task):
    lines = ["[[task]]"]
    blocks = []
    for key, value in task.items():
        if isinstance(value, dict):
            blocks.append((key, value))
        else:
            lines.append(f"{key} = {toml_value(value)}")
    for key, block in blocks:
        lines.append(f"[task.{key}]")
        lines.extend(f"{k} = {toml_value(v)}" for k, v in block.items())
    return "\n".join(lines) + "\n"


def defect(ref, old="VALUE = 1", new="VALUE = 2", **over):
    task = {"id": "d1", "type": "code", "test": ref,
            "setup": {"file": "a.py", "old": old, "new": new}}
    task.update(over)
    return task


def feature(ref="feature_new.Feature.test_double", new=None, old="OTHER = 1", **over):
    task = {"id": "f1", "type": "code", "test": ref,
            "solution": {"file": "a.py", "old": old,
                         "new": new if new is not None else "OTHER = 1\n" + GOOD_DOUBLE}}
    task.update(over)
    return task


class VerifyTasksTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.base = self.dir / "proj"
        self.tests = self.dir / "checks"
        self.data = self.dir / "data"
        self.data.mkdir()
        (self.data / "marker.txt").write_text("x", encoding="utf-8")
        self.base.mkdir()
        self.tests.mkdir()
        self.write("a.py", BASE_FILE, self.base)
        self.write("defect_fix.py", DEFECT_TEST)
        self.write("test_base.py", BASELINE_TEST)
        self.write("feature_new.py", FEATURE_TEST)

    def write(self, name, text, folder=None):
        (folder or self.tests).joinpath(name).write_text(text, encoding="utf-8")

    def snapshot(self):
        return {p.relative_to(self.dir).as_posix(): p.read_bytes()
                for p in sorted(self.dir.rglob("*")) if p.is_file() and p.name != "tasks.toml"}

    def run_verifier(self, tasks=None, raw=None, timeout=None, module="json", path=None):
        file = self.dir / "tasks.toml"
        if raw is not None:
            file.write_text(raw, encoding="utf-8")
        elif tasks is not None:
            file.write_text("\n".join(task_text(t) for t in tasks), encoding="utf-8")
        cmd = [sys.executable, str(VERIFIER), str(path or file), "--base-project", str(self.base),
               "--tests-dir", str(self.tests), "--vtk-module", module,
               "--data-dir", str(self.data)]
        if timeout is not None:
            cmd += ["--timeout", str(timeout)]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout + done.stderr

    def problems(self, output):
        return [line for line in output.splitlines() if line.startswith("PROBLEM:")]

    def assert_proved(self, tasks, **kw):
        before = self.snapshot()
        code_, out = self.run_verifier(tasks, **kw)
        self.assertEqual(code_, 0, out)
        self.assertEqual(self.problems(out), [])
        self.assertTrue(any(line.startswith("PROVED:") for line in out.splitlines()), out)
        self.assertIn("RESULT: no problems found", out)
        self.assertEqual(self.snapshot(), before, "the verifier changed the original files")
        return out

    def assert_refused(self, tasks, fragment, **kw):
        before = self.snapshot()
        code_, out = self.run_verifier(tasks, **kw)
        self.assertEqual(code_, 1, out)
        self.assertTrue(any(fragment in line for line in self.problems(out)), out)
        self.assertNotIn("PROVED:", out)
        self.assertEqual(self.snapshot(), before, "the verifier changed the original files")
        return out

    # --- defect tasks -----------------------------------------------------
    def test_good_defect_task_is_proved(self):
        out = self.assert_proved([defect("defect_fix.Checks.test_value")])
        self.assertIn("passes on the clean project and fails after the setup", out)

    def test_defect_whose_test_still_passes_after_setup_is_refused(self):
        self.assert_refused([defect("defect_fix.Checks.test_value", old="OTHER = 1", new="OTHER = 2")],
                            "still passes after the setup")

    def test_test_that_fails_on_the_clean_project_is_refused(self):
        self.assert_refused([defect("defect_fix.Checks.test_wrong_expectation")],
                            "does not pass on the clean project")

    def test_test_module_that_cannot_be_loaded_is_a_broken_run_not_a_failure(self):
        self.write("defect_fix.py", BROKEN_TEST)
        self.assert_refused([defect("defect_fix.Checks.test_value")], "the test run broke")

    def test_unknown_test_name_is_a_broken_run(self):
        self.assert_refused([defect("defect_fix.Checks.test_missing")], "the test run broke")

    def test_setup_that_breaks_the_project_import_is_a_broken_run(self):
        self.write("defect_top.py", TOP_IMPORT_TEST)
        task = defect("defect_top.Top.test_value", old="OTHER = 1", new="OTHER = (")
        self.assert_refused([task], "the test run broke after the setup")

    def test_setup_that_makes_the_test_raise_counts_as_an_ordinary_failure(self):
        task = defect("defect_fix.Checks.test_other", old="OTHER = 1", new="OTHER = 1 / 0")
        self.assert_proved([task])

    def test_timeout_is_always_a_problem(self):
        self.write("defect_fix.py", DEFECT_TEST.replace("self.assertEqual(a.VALUE, 1)", "pass"))
        out = self.assert_refused([defect("defect_fix.Checks.test_sleeps")], "timeout after", timeout=1.5)
        self.assertIn("on the clean project", out)

    def test_tests_get_the_original_data_folder_in_the_environment(self):
        self.assert_proved([defect("defect_fix.Checks.test_value_with_data_dir")])

    def test_missing_default_data_folder_is_not_run(self):
        tools = self.dir / "tools"
        tools.mkdir()
        for name in ("verify_tasks.py", "check_tasks.py"):
            shutil.copy(VERIFIER.parent / name, tools / name)
        tasks_file = self.dir / "tasks.toml"
        tasks_file.write_text(task_text(defect("defect_fix.Checks.test_value")), encoding="utf-8")
        cmd = [sys.executable, str(tools / "verify_tasks.py"), str(tasks_file),
               "--base-project", str(self.base), "--tests-dir", str(self.tests), "--vtk-module", "json"]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 2, out)
        self.assertIn("NOT RUN:", out)
        self.assertNotIn("PROVED:", out)
        self.assertNotIn("RESULT: no problems", out)

    def test_missing_explicit_data_folder_is_an_error(self):
        shutil.rmtree(self.data)
        code_, out = self.run_verifier([defect("defect_fix.Checks.test_value")])
        self.assertEqual(code_, 2, out)
        self.assertTrue(any("does not exist" in line for line in self.problems(out)), out)

    # --- feature tasks ----------------------------------------------------
    def test_good_feature_task_is_proved(self):
        out = self.assert_proved([feature()])
        self.assertIn("fails on the clean project and passes after the solution", out)
        self.assertIn("baseline suite passes", out)

    def test_feature_test_that_already_passes_on_clean_is_refused(self):
        self.assert_refused([feature("feature_new.Feature.test_already_true")],
                            "already passes on the clean project")

    def test_solution_that_does_not_make_the_test_pass_is_refused(self):
        self.assert_refused([feature(new="OTHER = 1\n" + BAD_DOUBLE)],
                            "does not pass after the solution")

    def test_solution_that_breaks_the_baseline_suite_is_refused(self):
        task = feature(old="VALUE = 1", new="VALUE = 2\n" + GOOD_DOUBLE)
        self.assert_refused([task], "baseline suite does not pass")

    def test_feature_and_defect_modules_are_not_part_of_the_discovered_baseline(self):
        done = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(self.tests)],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("Ran 1 test", done.stderr)

    # --- whole-file behaviour ---------------------------------------------
    def test_one_bad_task_does_not_hide_a_good_one(self):
        good, bad = defect("defect_fix.Checks.test_value"), defect("defect_fix.Checks.test_other", id="d2")
        before = self.snapshot()
        code_, out = self.run_verifier([good, bad])
        self.assertEqual(code_, 1, out)
        self.assertIn("PROVED: d1", out)
        self.assertTrue(any(line.startswith("PROBLEM: d2") for line in out.splitlines()), out)
        self.assertEqual(self.snapshot(), before)

    def test_search_tasks_are_skipped_and_counted(self):
        search = {"id": "s1", "type": "search"}
        out = self.assert_proved([search, defect("defect_fix.Checks.test_value")])
        self.assertIn("1 other skipped", out)

    def test_code_task_with_both_or_neither_edit_is_refused(self):
        both = defect("defect_fix.Checks.test_value", solution={"file": "a.py", "old": "OTHER = 1", "new": "x"})
        neither = {"id": "n1", "type": "code", "test": "defect_fix.Checks.test_value"}
        self.assert_refused([both], "exactly one of")
        self.assert_refused([neither], "exactly one of")

    def test_missing_vtk_is_not_run_and_never_reported_as_passed(self):
        code_, out = self.run_verifier([defect("defect_fix.Checks.test_value")], module="no_such_module_xyz")
        self.assertEqual(code_, 2, out)
        self.assertIn("NOT RUN:", out)
        self.assertNotIn("PROVED", out)
        self.assertNotIn("RESULT: no problems", out)

    def test_unreadable_file_is_an_error(self):
        code_, out = self.run_verifier(path=self.dir / "absent.toml")
        self.assertEqual(code_, 2, out)
        self.assertTrue(self.problems(out), out)

    def test_invalid_toml_is_an_error(self):
        code_, out = self.run_verifier(raw="[[task]\nid = ")
        self.assertEqual(code_, 2, out)
        self.assertTrue(self.problems(out), out)


if __name__ == "__main__":
    unittest.main()
