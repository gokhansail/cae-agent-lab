"""Behaviour tests for eval/check_tasks.py.

The checker is run as a command on small task files built in a temporary
directory. Standard library only, no VTK, no network. The checker needs Python
3.11 or newer (tomllib); on older versions these tests fail loudly on purpose.
Run them with: uv run --no-project --python 3.12 python -m unittest discover -s tests
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parent.parent / "eval" / "check_tasks.py"

BASE_FILE = "x = 1\ny = 2\ny = 2\n"
TEST_FILE = (
    "import unittest\n\n\n"
    "class Checks(unittest.TestCase):\n"
    "    def test_one(self):\n"
    "        pass\n"
)
TEST_REF = "test_fix.Checks.test_one"


def toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value)


def task_text(task):
    """One [[task]] block; 'setup' and 'solution' hold a dict or a list of dicts."""
    lines = ["[[task]]"]
    blocks = []
    for key, value in task.items():
        if key in ("setup", "solution"):
            blocks.append((key, value if isinstance(value, list) else [value]))
        else:
            lines.append(f"{key} = {toml_value(value)}")
    for key, items in blocks:
        for block in items:
            lines.append(f"[[task.{key}]]")
            lines.extend(f"{k} = {toml_value(v)}" for k, v in block.items())
    return "\n".join(lines) + "\n"


def prompt_for(index):
    return "Question " + hashlib.sha256(str(index).encode()).hexdigest()


def search(index, **over):
    task = {"id": f"s{index}", "type": "search", "prompt": prompt_for(index),
            "difficulty": "easy", "expected_classes": ["vtkAlpha"]}
    task.update(over)
    return {k: v for k, v in task.items() if v is not None}


def code(index, **over):
    task = {"id": f"c{index}", "type": "code", "prompt": prompt_for(1000 + index),
            "difficulty": "medium", "expected_classes": ["vtkBeta"],
            "test": TEST_REF, "setup": {"file": "a.py", "old": "x = 1", "new": "x = 9"}}
    task.update(over)
    return {k: v for k, v in task.items() if v is not None}


def full_set():
    return [search(i) for i in range(15)] + [code(i) for i in range(15)]


class CheckTasksTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.base = self.dir / "base"
        self.tests = self.dir / "behaviour"
        self.base.mkdir()
        self.tests.mkdir()
        (self.base / "a.py").write_text(BASE_FILE, encoding="utf-8")
        (self.tests / "test_fix.py").write_text(TEST_FILE, encoding="utf-8")

    def run_checker(self, tasks=None, raw=None, partial=False, corpus=None, path=None):
        file = self.dir / "tasks.toml"
        if raw is not None:
            file.write_text(raw, encoding="utf-8")
        elif tasks is not None:
            file.write_text("\n".join(task_text(t) for t in tasks), encoding="utf-8")
        cmd = [sys.executable, str(CHECKER), str(path or file),
               "--base-project", str(self.base), "--tests-dir", str(self.tests)]
        if partial:
            cmd.append("--partial")
        if corpus is not None:
            cmd += ["--corpus", str(corpus)]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr

    def problems(self, output):
        return [line for line in output.splitlines() if line.startswith("PROBLEM:")]

    def assert_clean(self, tasks, **kw):
        code_, out = self.run_checker(tasks, **kw)
        self.assertEqual(code_, 0, out)
        self.assertEqual(self.problems(out), [])
        return out

    def assert_refused(self, tasks, fragment, **kw):
        code_, out = self.run_checker(tasks, **kw)
        self.assertNotEqual(code_, 0, out)
        self.assertTrue(any(fragment in line for line in self.problems(out)), out)
        return out

    # --- the legal case as a whole -------------------------------------
    def test_complete_valid_file_passes(self):
        out = self.assert_clean(full_set())
        self.assertIn("count search: 15 of 15", out)
        self.assertIn("count code: 15 of 15", out)

    # --- required fields and values ------------------------------------
    def test_each_missing_required_field_is_refused(self):
        for field in ("id", "type", "prompt", "difficulty", "expected_classes"):
            with self.subTest(field=field):
                self.assert_refused([search(0, **{field: None})], field, partial=True)

    def test_every_allowed_type_and_difficulty_passes(self):
        tasks = [search(i, difficulty=d) for i, d in enumerate(("easy", "medium", "hard"))]
        tasks += [code(i, difficulty=d) for i, d in enumerate(("easy", "medium", "hard"))]
        self.assert_clean(tasks, partial=True)

    def test_unknown_type_is_refused(self):
        self.assert_refused([search(0, type="essay")], "'type'", partial=True)

    def test_unknown_difficulty_is_refused(self):
        self.assert_refused([search(0, difficulty="trivial")], "'difficulty'", partial=True)

    def test_empty_expected_classes_is_refused(self):
        self.assert_refused([search(0, expected_classes=[])], "expected_classes", partial=True)

    def test_class_name_without_vtk_prefix_is_refused(self):
        self.assert_refused([search(0, expected_classes=["Contour"])], "not a VTK class name", partial=True)

    def test_several_valid_classes_pass(self):
        self.assert_clean([search(0, expected_classes=["vtkAlpha", "vtkBeta"])], partial=True)

    def test_unknown_field_is_refused(self):
        self.assert_refused([search(0, hint="use X")], "'hint'", partial=True)

    def test_code_fields_on_a_search_task_are_refused(self):
        self.assert_refused([search(0, test=TEST_REF)], "'test'", partial=True)

    def test_duplicate_ids_are_refused(self):
        self.assert_refused([search(0), search(1, id="s0")], "more than once", partial=True)

    def test_unique_ids_pass(self):
        self.assert_clean([search(0), search(1)], partial=True)

    # --- counts ---------------------------------------------------------
    def test_wrong_counts_are_refused(self):
        for tasks in (full_set()[1:], full_set() + [search(99)], full_set()[:15]):
            with self.subTest(size=len(tasks)):
                self.assert_refused(tasks, "required")

    def test_partial_reports_counts_without_refusing(self):
        out = self.assert_clean([search(0), search(1), code(0)], partial=True)
        self.assertIn("count search: 2 of 15", out)
        self.assertIn("count code: 1 of 15", out)

    def test_partial_still_refuses_too_many(self):
        tasks = [search(i) for i in range(16)]
        self.assert_refused(tasks, "more than 15", partial=True)

    # --- examples ---------------------------------------------------------
    def test_example_task_is_refused_in_a_final_file(self):
        tasks = full_set()[1:] + [search(0, example=True)]
        self.assert_refused(tasks, "example task")

    def test_example_task_is_allowed_with_partial_and_not_counted(self):
        out = self.assert_clean([search(0, example=True)], partial=True)
        self.assertIn("count search: 0 of 15", out)

    # --- near duplicates --------------------------------------------------
    def test_identical_prompts_are_refused(self):
        self.assert_refused([search(0), search(1, prompt=prompt_for(0))], "near-duplicates", partial=True)

    def test_lightly_reworded_prompt_is_refused(self):
        a = search(0, prompt="Which class turns a scalar value into a color through a table?")
        b = search(1, prompt="Which class turns a scalar value into a color through a table ?")
        self.assert_refused([a, b], "near-duplicates", partial=True)

    def test_different_prompts_pass(self):
        a = search(0, prompt="Which class turns a scalar value into a color?")
        b = search(1, prompt="How do I extract a surface at a fixed value from volume data?")
        self.assert_clean([a, b], partial=True)

    # --- difficulty report ------------------------------------------------
    def test_difficulty_spread_is_reported_per_type(self):
        tasks = [search(0, difficulty="easy"), search(1, difficulty="hard"),
                 search(2, difficulty="hard"), code(0, difficulty="medium")]
        out = self.assert_clean(tasks, partial=True)
        self.assertIn("difficulty search (examples excluded): easy 1, medium 0, hard 2", out)
        self.assertIn("difficulty code (examples excluded): easy 0, medium 1, hard 0", out)

    # --- setup blocks -----------------------------------------------------
    def test_two_setup_blocks_are_refused(self):
        blocks = [{"file": "a.py", "old": "x = 1", "new": "x = 2"},
                  {"file": "a.py", "old": "x = 1", "new": "x = 3"}]
        self.assert_refused([code(0, setup=blocks)], "at most 1", partial=True)

    def test_one_setup_block_passes(self):
        self.assert_clean([code(0)], partial=True)

    def test_feature_task_with_a_solution_passes(self):
        solution = {"file": "a.py", "old": "x = 1", "new": "x = 1\nz = 3"}
        self.assert_clean([code(0, setup=None, solution=solution)], partial=True)

    def test_code_task_with_both_setup_and_solution_is_refused(self):
        solution = {"file": "a.py", "old": "x = 1", "new": "x = 5"}
        self.assert_refused([code(0, solution=solution)], "not both", partial=True)

    def test_code_task_with_neither_setup_nor_solution_is_refused(self):
        self.assert_refused([code(0, setup=None)], "needs one of 'setup'", partial=True)

    def test_search_task_with_a_solution_is_refused(self):
        solution = {"file": "a.py", "old": "x = 1", "new": "x = 5"}
        self.assert_refused([search(0, solution=solution)], "'solution' is not allowed", partial=True)

    def test_two_solution_blocks_are_refused(self):
        blocks = [{"file": "a.py", "old": "x = 1", "new": "x = 2"},
                  {"file": "a.py", "old": "x = 1", "new": "x = 3"}]
        self.assert_refused([code(0, setup=None, solution=blocks)], "at most 1", partial=True)

    def test_solution_text_that_is_absent_is_refused(self):
        solution = {"file": "a.py", "old": "z = 5", "new": "z = 6"}
        self.assert_refused([code(0, setup=None, solution=solution)], "solution 'old' text appears 0 times",
                            partial=True)

    def test_solution_text_that_appears_twice_is_refused(self):
        solution = {"file": "a.py", "old": "y = 2", "new": "y = 3"}
        self.assert_refused([code(0, setup=None, solution=solution)], "solution 'old' text appears 2 times",
                            partial=True)

    def test_solution_file_outside_the_project_is_refused(self):
        solution = {"file": "missing.py", "old": "x = 1", "new": "x = 2"}
        self.assert_refused([code(0, setup=None, solution=solution)], "not in the base project", partial=True)

    def test_solution_missing_a_field_is_refused(self):
        self.assert_refused([code(0, setup=None, solution={"file": "a.py", "old": "x = 1"})],
                            "solution needs a text field 'new'", partial=True)

    def test_setup_text_that_is_absent_is_refused(self):
        setup = {"file": "a.py", "old": "z = 5", "new": "z = 6"}
        self.assert_refused([code(0, setup=setup)], "appears 0 times", partial=True)

    def test_setup_text_that_appears_twice_is_refused(self):
        setup = {"file": "a.py", "old": "y = 2", "new": "y = 3"}
        self.assert_refused([code(0, setup=setup)], "appears 2 times", partial=True)

    def test_multi_line_setup_text_that_appears_once_passes(self):
        setup = {"file": "a.py", "old": "x = 1\ny = 2\ny = 2", "new": "x = 1"}
        self.assert_clean([code(0, setup=setup)], partial=True)

    def test_setup_file_outside_the_project_is_refused(self):
        setup = {"file": "missing.py", "old": "x = 1", "new": "x = 2"}
        self.assert_refused([code(0, setup=setup)], "not in the base project", partial=True)

    def test_setup_that_changes_nothing_is_refused(self):
        setup = {"file": "a.py", "old": "x = 1", "new": "x = 1"}
        self.assert_refused([code(0, setup=setup)], "identical", partial=True)

    def test_setup_missing_a_field_is_refused(self):
        self.assert_refused([code(0, setup={"file": "a.py", "old": "x = 1"})], "'new'", partial=True)

    # --- behaviour test reference ----------------------------------------
    def test_code_task_without_a_test_is_refused(self):
        self.assert_refused([code(0, test=None)], "needs a 'test'", partial=True)

    def test_missing_test_module_class_or_method_is_refused(self):
        cases = {"nothere.Checks.test_one": "does not exist",
                 "test_fix.Other.test_one": "not found",
                 "test_fix.Checks.test_two": "no method"}
        for ref, fragment in cases.items():
            with self.subTest(ref=ref):
                self.assert_refused([code(0, test=ref)], fragment, partial=True)

    def test_badly_shaped_test_reference_is_refused(self):
        self.assert_refused([code(0, test="test_fix")], "module.Class.method", partial=True)

    def test_existing_test_reference_passes(self):
        self.assert_clean([code(0)], partial=True)

    # --- answer keys against a corpus -------------------------------------
    def make_corpus(self, *filenames):
        corpus = self.dir / "corpus"
        corpus.mkdir()
        for name in filenames:
            target = corpus / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("x", encoding="utf-8")
        return corpus

    def test_class_missing_from_the_corpus_is_refused(self):
        corpus = self.make_corpus("vtkAlpha.h")
        self.assert_refused([search(0, expected_classes=["vtkMissing"])],
                            "vtkMissing not found", partial=True, corpus=corpus)

    def test_classes_found_in_the_corpus_pass_and_the_check_is_reported_as_run(self):
        corpus = self.make_corpus("Filters/vtkAlpha.h", "classvtkBeta.html")
        out = self.assert_clean([search(0), code(0)], partial=True, corpus=corpus)
        self.assertIn("answer-key check ran", out)
        self.assertNotIn("NOT RUN", out)

    def test_class_name_inside_a_longer_name_does_not_count(self):
        corpus = self.make_corpus("vtkAlphaExtended.h")
        self.assert_refused([search(0)], "vtkAlpha not found", partial=True, corpus=corpus)

    def test_without_a_corpus_the_check_says_it_did_not_run(self):
        out = self.assert_clean([search(0, expected_classes=["vtkNeverChecked"])], partial=True)
        self.assertIn("NOT RUN: answer-key check", out)
        self.assertNotIn("answer-key check ran", out)
        self.assertIn("did not run", out.splitlines()[-1])

    def test_missing_corpus_directory_is_an_error(self):
        code_, out = self.run_checker([search(0)], partial=True, corpus=self.dir / "nope")
        self.assertNotEqual(code_, 0, out)
        self.assertNotIn("answer-key check ran", out)

    # --- input and output form ------------------------------------------------
    def test_each_problem_is_one_line(self):
        tasks = [search(0, difficulty="bad"), search(1, type="bad")]
        code_, out = self.run_checker(tasks, partial=True)
        self.assertNotEqual(code_, 0)
        self.assertEqual(len(self.problems(out)), 2, out)

    def test_unreadable_file_is_an_error(self):
        code_, out = self.run_checker(path=self.dir / "absent.toml")
        self.assertNotEqual(code_, 0)
        self.assertTrue(self.problems(out), out)

    def test_invalid_toml_is_an_error(self):
        code_, out = self.run_checker(raw="[[task]\nid = ", partial=True)
        self.assertNotEqual(code_, 0)
        self.assertTrue(self.problems(out), out)

    def test_unknown_top_level_table_is_refused(self):
        raw = task_text(search(0)) + "\n[extra]\na = 1\n"
        code_, out = self.run_checker(raw=raw, partial=True)
        self.assertNotEqual(code_, 0)
        self.assertTrue(any("'extra'" in line for line in self.problems(out)), out)

    def test_shipped_example_file_is_accepted_with_partial(self):
        example = CHECKER.parent / "tasks.example.toml"
        done = subprocess.run([sys.executable, str(CHECKER), str(example), "--partial"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("NOT RUN: answer-key check", done.stdout)


if __name__ == "__main__":
    unittest.main()
