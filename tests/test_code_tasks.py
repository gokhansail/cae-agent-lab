"""Tests for the code-task tools, loop rule, runner and report.

They check outside behaviour only: the commands
`python -m caeagent ask ... --project DIR`, `python eval/run_agent.py --type
code` and `python eval/report_runs.py`, their exit codes, the files they
write and the run logs. Only the fake provider is used; the fake project and
its tests are built in a temporary folder and use the standard library only
(no VTK, no Ollama, no network).

What the tests rely on:

Command: `caeagent ask Q --provider fake --fake-script S --project DIR
--tests-dir DIR --test module.Class.method [--data-dir DIR]
[--test-timeout SECONDS] [--search none|keyword|...]`. --project is the
working copy the model edits; --tests-dir holds the behaviour tests and
is the working folder of the test run; the project and the tests are sibling
folders, as in eval/verify_tasks.py. The test run gets BRACKET_DATA_DIR
(absolute) in its environment.

Tools of a project run: read_file, edit_file(path, old, new), run_test()
plus, unless --search none, search_docs. The result of run_test starts with
one of the words pass, fail, too_slow, broken, timeout. An error result of
a tool starts with "Error". The turn limit is 15 with --project, 10 without.

Log: a tool_calls entry of edit_file carries "edit": {"status", "repeated"},
an entry of run_test carries "test": {"status"} (status = the same word as
in the result). The outcome line of a project run carries "edit_calls",
"repeated_edits" and "test_runs" (counts).

Runner: `--type code --base-project DIR --tests-dir DIR --data-dir DIR
--test-timeout S`. The header has "task_type": "code", "task_kind":
"defect" | "feature" and "project_origin" (a text). The outcome line of a code run
has "outcome" in pass | fail | too_slow | broken | timeout | the search-run
kinds, and "project_imports" (bool). Report JSON: the cell keys
"by_type" ({"defect"|"feature": {"n", "correct"}}), "mean_edits",
"mean_repeated_edits", "mean_test_runs", "project_broken".
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_run_agent import Env, ROOT, REPORT, turn

A_PY = ("VALUE = 2\n\n\ndef total(items):\n    result = 0\n"
        "    for item in items:\n        result += item\n    return result\n")
B_PY = ("def one():\n    if True:\n        return 1\n\n\n"
        "def two():\n    if True:\n        return 1\n")

HEADER = ("import os\nimport sys\nimport unittest\n\n"
          "sys.path.insert(0, os.path.join(os.path.dirname("
          "os.path.abspath(__file__)), '..', 'base_project'))\n\n")
TEST_A = HEADER + (
    "class Checks(unittest.TestCase):\n"
    "    def test_value(self):\n"
    "        import a\n"
    "        self.assertEqual(a.VALUE, 2)\n\n"
    "    def test_total(self):\n"
    "        import a\n"
    "        self.assertEqual(a.total([1, 2, 3]), 6)\n\n"
    "    def test_data_dir(self):\n"
    "        folder = os.environ['BRACKET_DATA_DIR']\n"
    "        self.assertTrue(os.path.isabs(folder))\n"
    "        self.assertTrue(os.path.isfile(os.path.join(folder, "
    "'marker.txt')))\n")
MISC = HEADER + (
    "class Misc(unittest.TestCase):\n"
    "    def test_noisy(self):\n"
    "        for i in range(1000):\n"
    "            print('noise line %d' % i)\n"
    "        self.assertEqual(1, 2, 'LAST_ASSERTION_MARKER')\n\n"
    "    def test_sleeps(self):\n"
    "        import time\n"
    "        time.sleep(600)\n\n"
    "    def test_project_error(self):\n"
    "        import a\n"
    "        a.total(None)\n\n"
    "    def test_secrets_hidden(self):\n"
    "        bad = [k for k in os.environ if k.upper().endswith(('_API_KEY', "
    "'_TOKEN', '_SECRET', '_PASSWORD'))]\n"
    "        self.assertEqual(bad, [])\n"
    "        self.assertTrue(os.environ.get('PATH'))\n")
FEATURE_F = HEADER + (
    "class FeatureTests(unittest.TestCase):\n"
    "    def test_double(self):\n"
    "        from a import double\n"
    "        self.assertEqual(double(4), 8)\n\n"
    "    def test_slow(self):\n"
    "        self.assertLess(5.0, 1.0, 'too slow: 3 of 40 calls took 5.0 s, "
    "the limit is 1.0 s')\n")
BROKEN_TEST = "import this_module_does_not_exist\n"

OUTSIDE = "OUTSIDE_PROJECT_MARKER_5521"

TASKS = """
[[task]]
id = "code-d"
type = "code"
prompt = "Fix the value."
difficulty = "easy"
expected_classes = ["vtkIntArray"]
test = "test_a.Checks.test_value"

[task.setup]
file = "a.py"
old = "VALUE = 2"
new = "VALUE = 1"

[[task]]
id = "code-data"
type = "code"
prompt = "Data check."
difficulty = "easy"
expected_classes = ["vtkIntArray"]
test = "test_a.Checks.test_data_dir"

[task.setup]
file = "a.py"
old = "VALUE = 2"
new = "VALUE = 2"

[[task]]
id = "search-a"
type = "search"
prompt = "Which class makes a sphere?"
difficulty = "easy"
expected_classes = ["vtkSphereSource"]

[[task]]
id = "feature-f"
type = "code"
prompt = "Add double."
difficulty = "easy"
expected_classes = ["vtkIntArray"]
test = "feature_f.FeatureTests.test_double"

[task.solution]
file = "a.py"
old = "VALUE = 2"
new = "VALUE = 2"

[[task]]
id = "feature-slow"
type = "code"
prompt = "Make it fast."
difficulty = "hard"
expected_classes = ["vtkIntArray"]
test = "feature_f.FeatureTests.test_slow"

[task.solution]
file = "a.py"
old = "VALUE = 2"
new = "VALUE = 2"

[[task]]
id = "feature-broken"
type = "code"
prompt = "Broken test module."
difficulty = "easy"
expected_classes = ["vtkIntArray"]
test = "broken_module.X.y"

[task.solution]
file = "a.py"
old = "VALUE = 2"
new = "VALUE = 2"

[[task]]
id = "feature-hang"
type = "code"
prompt = "A test that hangs."
difficulty = "easy"
expected_classes = ["vtkIntArray"]
test = "misc_checks.Misc.test_sleeps"

[task.solution]
file = "a.py"
old = "VALUE = 2"
new = "VALUE = 2"
"""

TEST_BASELINE_EXTRA = ""  # the baseline suite is the discovered test_*.py


def edit(path, old, new):
    return {"name": "edit_file",
            "arguments": {"path": path, "old": old, "new": new}}


def tcall(name, **arguments):
    return {"name": name, "arguments": arguments}


def run_test_call():
    return tcall("run_test")


def snapshot(folder):
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            out[p.relative_to(folder).as_posix()] = hashlib.sha256(
                p.read_bytes()).hexdigest()
    return out


def build_fixture(root):
    """orig/base_project, orig/behaviour_tests, orig/data. Returns paths."""
    proj, tests, data = (root / "base_project", root / "behaviour_tests",
                         root / "data")
    for d in (proj, tests, data):
        d.mkdir(parents=True)
    (proj / "a.py").write_text(A_PY, encoding="utf-8")
    (proj / "b.py").write_text(B_PY, encoding="utf-8")
    (tests / "test_a.py").write_text(TEST_A, encoding="utf-8")
    (tests / "misc_checks.py").write_text(MISC, encoding="utf-8")
    (tests / "feature_f.py").write_text(FEATURE_F, encoding="utf-8")
    (tests / "broken_module.py").write_text(BROKEN_TEST,
                                                 encoding="utf-8")
    (data / "marker.txt").write_text("x", encoding="utf-8")
    return proj, tests, data


class CliProject(unittest.TestCase):
    """`caeagent ask --project` on a working copy built from the fixture."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.tmp = Path(self._t.name)
        self.work = self.tmp / "work"
        self.proj, self.tests, self.data = build_fixture(self.work)
        (self.tmp / "outside.txt").write_text(OUTSIDE, encoding="utf-8")
        self.corpus = ROOT / "tests" / "fixtures" / "caeagent" / "corpus"

    def ask(self, turns, test="test_a.Checks.test_total", search="none",
            test_timeout="60", extra=(), env=None):
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        cmd = [sys.executable, "-m", "caeagent", "ask", "Fix it.",
               "--provider", "fake", "--fake-script", str(script),
               "--search", search, "--corpus", str(self.corpus),
               "--project", str(self.proj), "--tests-dir", str(self.tests),
               "--test", test, "--data-dir", str(self.data),
               "--test-timeout", test_timeout, "--log", str(log), *extra]
        self.proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                                   text=True, timeout=300, env=env)
        lines = [json.loads(x) for x in
                 log.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.turns, self.outcome = lines[:-1], lines[-1]
        return self.proc

    def results(self):
        """Result texts of all tool calls, in order."""
        return [c["result"] for t in self.turns for c in t["tool_calls"]]

    def calls(self):
        return [c for t in self.turns for c in t["tool_calls"]]

    def read(self, name="a.py"):
        return (self.proj / name).read_text(encoding="utf-8")


class EditToolTests(CliProject):
    def edit_once(self, path, old, new):
        self.ask([turn("tool_use", [edit(path, old, new)]),
                  turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="x")] * 1)
        return self.results()[0]

    def test_exact_match_is_applied(self):
        result = self.edit_once("a.py", "result = 0", "result = 10")
        self.assertFalse(result.startswith("Error"), result)
        self.assertIn("result = 10", self.read())
        self.assertNotIn("result = 0", self.read())
        self.assertIn("return result", self.read())

    def test_indentation_difference_is_applied_with_file_indentation(self):
        # The model gives the block without the file's indentation.
        old = "for item in items:\n    result += item"
        new = "for item in items:\n    if item:\n        result += item"
        result = self.edit_once("a.py", old, new)
        self.assertFalse(result.startswith("Error"), result)
        self.assertEqual(
            self.read(),
            "VALUE = 2\n\n\ndef total(items):\n    result = 0\n"
            "    for item in items:\n        if item:\n"
            "            result += item\n    return result\n")

    def test_indentation_difference_wider_than_the_file(self):
        old = ("            for item in items:\n"
               "                result += item")
        new = ("            for item in items:\n"
               "                result += 2 * item")
        result = self.edit_once("a.py", old, new)
        self.assertFalse(result.startswith("Error"), result)
        self.assertIn("    for item in items:\n        result += 2 * item\n",
                      self.read())

    def test_no_match_returns_error_and_leaves_file_unchanged(self):
        before = self.read()
        result = self.edit_once("a.py", "result = 99", "result = 1")
        self.assertTrue(result.startswith("Error"), result)
        self.assertEqual(self.read(), before)

    def test_more_than_one_match_is_refused(self):
        before = self.read("b.py")
        result = self.edit_once("b.py", "return 1", "return 2")
        self.assertTrue(result.startswith("Error"), result)
        self.assertEqual(self.read("b.py"), before)

    def test_more_than_one_indentation_tolerant_match_is_refused(self):
        before = self.read("b.py")
        result = self.edit_once("b.py", "if True:\nreturn 1", "if True:\nreturn 2")
        self.assertTrue(result.startswith("Error"), result)
        self.assertEqual(self.read("b.py"), before)

    def test_missing_file_is_an_error(self):
        result = self.edit_once("nope.py", "a", "b")
        self.assertTrue(result.startswith("Error"), result)
        self.assertFalse((self.proj / "nope.py").exists())

    def test_paths_outside_the_working_copy_are_refused(self):
        outside = self.tmp / "outside.txt"
        for bad in (str(outside), "../../outside.txt", "..\\..\\outside.txt",
                    "../behaviour_tests/test_a.py"):
            tests_before = snapshot(self.tests)
            result = self.edit_once(bad, OUTSIDE if "outside" in bad else "import",
                                    "CHANGED")
            self.assertTrue(result.startswith("Error"), bad + ": " + result)
            self.assertEqual(outside.read_text(encoding="utf-8"), OUTSIDE)
            self.assertEqual(snapshot(self.tests), tests_before)

    def test_dot_slash_path_inside_the_copy_works(self):
        result = self.edit_once("./a.py", "result = 0", "result = 5")
        self.assertFalse(result.startswith("Error"), result)
        self.assertIn("result = 5", self.read())

    def test_edit_is_logged_with_status(self):
        self.ask([turn("tool_use", [edit("a.py", "result = 0", "result = 1")]),
                  turn("tool_use", [edit("a.py", "result = 77", "x")]),
                  turn("end_turn", text="x")])
        entries = [c["edit"] for c in self.calls() if c["name"] == "edit_file"]
        self.assertEqual(len(entries), 2)
        self.assertNotEqual(entries[0]["status"], entries[1]["status"])
        self.assertFalse(entries[0]["repeated"])


class ReadFileTests(CliProject):
    def test_project_file_is_read(self):
        self.ask([turn("tool_use", [tcall("read_file", path="a.py")]),
                  turn("end_turn", text="x")])
        self.assertIn("def total(items):", self.results()[0])

    def test_outside_paths_are_refused(self):
        outside = str(self.tmp / "outside.txt")
        for bad in (outside, "../../outside.txt", "..\\..\\outside.txt"):
            self.ask([turn("tool_use", [tcall("read_file", path=bad)]),
                      turn("end_turn", text="x")])
            self.assertTrue(self.results()[0].startswith("Error"), bad)
            self.assertNotIn(OUTSIDE, self.results()[0])

    def test_tests_folder_is_not_readable_through_the_tool(self):
        self.ask([turn("tool_use",
                       [tcall("read_file", path="../behaviour_tests/test_a.py")]),
                  turn("end_turn", text="x")])
        self.assertTrue(self.results()[0].startswith("Error"))

    def test_search_none_offers_project_tools_only(self):
        self.ask([turn("end_turn", text="x")], search="none")
        names = self.turns[0]["tools"]
        self.assertCountEqual(names, ["read_file", "edit_file", "run_test"])

    def test_with_search_all_tools_are_offered_and_corpus_pages_still_read(self):
        self.ask([turn("tool_use", [tcall("read_file", path="vtkSphereSource.html")]),
                  turn("tool_use", [tcall("read_file", path="a.py")]),
                  turn("end_turn", text="x")], search="keyword")
        self.assertCountEqual(self.turns[0]["tools"],
                              ["search_docs", "read_file", "edit_file",
                               "run_test"])
        self.assertIn("vtkSphereSource", self.results()[0])
        self.assertIn("def total(items):", self.results()[1])

    def test_project_free_run_is_unchanged(self):
        """Without --project: the tool set and corpus reader of a search run."""
        script = self.tmp / "s.json"
        script.write_text(json.dumps({"turns": [turn(
            "tool_use", [tcall("read_file", path="vtkSphereSource.html")]),
            turn("end_turn", text="done")]}), encoding="utf-8")
        log = self.tmp / "l.jsonl"
        subprocess.run([sys.executable, "-m", "caeagent", "ask", "q",
                        "--provider", "fake", "--fake-script", str(script),
                        "--corpus", str(self.corpus), "--search", "keyword",
                        "--log", str(log)], cwd=str(ROOT), timeout=120,
                       capture_output=True, text=True)
        lines = [json.loads(x) for x in
                 log.read_text(encoding="utf-8").splitlines()]
        self.assertCountEqual(lines[0]["tools"], ["search_docs", "read_file"])
        self.assertIn("vtkSphereSource", lines[0]["tool_calls"][0]["result"])


class RunTestToolTests(CliProject):
    def run_named(self, test, test_timeout="60"):
        self.ask([turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="x")], test=test,
                 test_timeout=test_timeout)
        return self.results()[0]

    def test_pass(self):
        result = self.run_named("test_a.Checks.test_total")
        self.assertTrue(result.startswith("pass"), result)

    def test_fail_with_short_output_tail(self):
        result = self.run_named("misc_checks.Misc.test_noisy")
        self.assertTrue(result.startswith("fail"), result[:200])
        self.assertIn("LAST_ASSERTION_MARKER", result)
        self.assertLess(len(result), 3000)
        self.assertNotIn("noise line 3\n", result)

    def test_too_slow_is_told_apart_from_fail(self):
        result = self.run_named("feature_f.FeatureTests.test_slow")
        self.assertTrue(result.startswith("too_slow"), result[:200])

    def test_broken_test_module(self):
        result = self.run_named("broken_module.X.y")
        self.assertTrue(result.startswith("broken"), result[:200])

    def test_timeout(self):
        result = self.run_named("misc_checks.Misc.test_sleeps", test_timeout="2")
        self.assertTrue(result.startswith("timeout"), result[:200])

    def test_secrets_are_not_passed_to_the_test_process(self):
        env = dict(os.environ, ANTHROPIC_API_KEY="k1", MY_SERVICE_TOKEN="k2",
                   other_secret="k3", Db_Password="k4")
        self.ask([turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="x")],
                 test="misc_checks.Misc.test_secrets_hidden", env=env)
        self.assertTrue(self.results()[0].startswith("pass"),
                        self.results()[0])

    def test_run_env_drops_secrets_and_keeps_the_rest(self):
        sys.path.insert(0, str(ROOT))
        from caeagent.projecttest import run_env
        saved = dict(os.environ)
        try:
            os.environ.update(ANTHROPIC_API_KEY="k1", X_TOKEN="k2",
                              y_secret="k3", Z_PASSWORD="k4", KEEP_ME="1")
            os.environ.setdefault("PATH", "p")
            env = run_env(self.data)
        finally:
            os.environ.clear()
            os.environ.update(saved)
        for name in ("ANTHROPIC_API_KEY", "X_TOKEN", "y_secret",
                     "Z_PASSWORD"):
            self.assertNotIn(name, env)
        self.assertIn("PATH", {k.upper() for k in env})
        self.assertEqual(env["KEEP_ME"], "1")
        self.assertTrue(os.path.isabs(env["BRACKET_DATA_DIR"]))

    def test_run_env_drops_secret_names_in_any_part(self):
        sys.path.insert(0, str(ROOT))
        from caeagent.projecttest import run_env
        secret = ("AWS_SECRET_ACCESS_KEY", "aws_access_key_id", "SSH_KEY",
                  "OPENAI_APIKEY", "TOKEN_FILE", "CLIENT_SECRETS",
                  "PGPASSWORD_PASSWORD", "DB_PASSWD", "MYSQL_PWD",
                  "GOOGLE_APPLICATION_CREDENTIALS", "X_CREDENTIAL_FILE")
        kept = ("PWD", "OLDPWD", "SystemRoot", "TEMP", "KEYBOARD_LAYOUT",
                "MONKEYS", "TOKENIZERS_PARALLELISM")
        saved = dict(os.environ)
        try:
            os.environ.update({name: "v" for name in secret + kept})
            env = {name.upper() for name in run_env(self.data)}
        finally:
            os.environ.clear()
            os.environ.update(saved)
        self.assertEqual([n for n in secret if n.upper() in env], [])
        self.assertEqual([n for n in kept if n.upper() not in env], [])

    def test_no_absolute_local_path_reaches_the_model(self):
        for test in ("misc_checks.Misc.test_project_error",
                     "misc_checks.Misc.test_noisy",
                     "broken_module.X.y"):
            self.ask([turn("tool_use", [run_test_call()]),
                      turn("end_turn", text="x")], test=test)
            result = self.results()[0]
            self.assertNotRegex(result, r"[A-Za-z]:[\\/]", test)
            self.assertNotIn("Users", result)
            self.assertNotIn(str(self.tmp), result)
            self.assertNotIn(os.path.basename(str(self.tmp)), result)
        self.ask([turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="x")],
                 test="misc_checks.Misc.test_project_error")
        # The file name and the line number stay.
        self.assertRegex(self.results()[0], r'a\.py", line \d+')
        self.assertRegex(self.results()[0], r'misc_checks\.py", line \d+')

    def test_data_dir_reaches_the_test(self):
        result = self.run_named("test_a.Checks.test_data_dir")
        self.assertTrue(result.startswith("pass"), result)

    def test_run_test_sees_the_edit(self):
        self.ask([turn("tool_use", [edit("a.py", "result += item",
                                         "result += 0")]),
                  turn("tool_use", [run_test_call()]),
                  turn("tool_use", [edit("a.py", "result += 0",
                                         "result += item")]),
                  turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="x")], test="test_a.Checks.test_total")
        tests = [c["test"]["status"] for c in self.calls()
                 if c["name"] == "run_test"]
        self.assertEqual(tests, ["fail", "pass"])

    def test_test_run_does_not_write_bytecode_into_the_tests(self):
        before = snapshot(self.tests)
        self.run_named("test_a.Checks.test_total")
        self.assertEqual(snapshot(self.tests), before)


class LoopRuleTests(CliProject):
    def test_loop_continues_after_stop_on_failing_test_then_ends_on_pass(self):
        self.ask([turn("tool_use", [edit("a.py", "result += item",
                                         "result -= item")]),
                  turn("tool_use", [run_test_call()]),                 # fail
                  turn("end_turn", text="Done."),                      # nudged
                  turn("tool_use", [edit("a.py", "result -= item",
                                         "result += item")]),
                  turn("tool_use", [run_test_call()]),                 # pass
                  turn("end_turn", text="Fixed.")],
                 test="test_a.Checks.test_total")
        self.assertEqual(self.outcome["outcome"], "answer")
        self.assertEqual(len(self.turns), 6)
        self.assertIn("Fixed.", self.proc.stdout)

    def test_stop_without_any_test_run_continues(self):
        self.ask([turn("end_turn", text="Nothing to do."),
                  turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="Checked.")],
                 test="test_a.Checks.test_total")
        self.assertEqual(self.outcome["outcome"], "answer")
        self.assertEqual(len(self.turns), 3)

    def test_stop_with_passing_test_ends_at_once(self):
        self.ask([turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="Passes.")],
                 test="test_a.Checks.test_total")
        self.assertEqual(self.outcome["outcome"], "answer")
        self.assertEqual(len(self.turns), 2)

    def test_edit_after_the_last_test_run_counts_as_not_tested(self):
        self.ask([turn("tool_use", [run_test_call()]),                 # pass
                  turn("tool_use", [edit("a.py", "result = 0", "result = 0.0")]),
                  turn("end_turn", text="Done."),                      # nudged
                  turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="Done again.")],
                 test="test_a.Checks.test_total")
        self.assertEqual(self.outcome["outcome"], "answer")
        self.assertEqual(len(self.turns), 5)

    def test_code_task_turn_limit_is_15(self):
        self.ask([turn("end_turn", text="Done.")] * 20,
                 test="misc_checks.Misc.test_noisy")
        self.assertEqual(self.outcome["outcome"], "turn_limit")
        self.assertEqual(len(self.turns), 15)

    def test_search_task_turn_limit_stays_10(self):
        script = self.tmp / "s.json"
        script.write_text(json.dumps({"turns": [turn(
            "tool_use", [tcall("read_file", path="notes.txt")])] * 20}),
            encoding="utf-8")
        log = self.tmp / "l.jsonl"
        subprocess.run([sys.executable, "-m", "caeagent", "ask", "q",
                        "--provider", "fake", "--fake-script", str(script),
                        "--corpus", str(self.corpus), "--log", str(log)],
                       cwd=str(ROOT), timeout=120, capture_output=True,
                       text=True)
        lines = [json.loads(x) for x in
                 log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[-1]["outcome"], "turn_limit")
        self.assertEqual(len(lines) - 1, 10)

    def test_repeated_identical_edits_are_counted_in_the_log(self):
        same = edit("a.py", "result = 0", "result = 0")
        self.ask([turn("tool_use", [same]), turn("tool_use", [same]),
                  turn("tool_use", [same]),
                  turn("tool_use", [edit("a.py", "VALUE = 2", "VALUE = 2.0")]),
                  turn("tool_use", [run_test_call()]),
                  turn("end_turn", text="x")], test="test_a.Checks.test_total")
        self.assertEqual(self.outcome["edit_calls"], 4)
        self.assertEqual(self.outcome["repeated_edits"], 2)
        self.assertEqual(self.outcome["test_runs"], 1)
        flags = [c["edit"]["repeated"] for c in self.calls()
                 if c["name"] == "edit_file"]
        self.assertEqual(flags, [False, True, True, False])


class CodeRunnerBase(Env):
    def setUp(self):
        super().setUp()
        self.tasks.write_text(TASKS, encoding="utf-8")
        self.orig = self.tmp / "orig"
        self.proj, self.tests, self.data = build_fixture(self.orig)
        self.before = snapshot(self.orig)

    def run_code(self, tools="none", run_id="code-a", extra=(), **kw):
        return self.runner("--type", "code", "--base-project", str(self.proj),
                           "--tests-dir", str(self.tests), "--data-dir",
                           str(self.data), "--test-timeout", "60", *extra,
                           tools=tools, run_id=run_id, **kw)

    def cell(self, task, tool="none", thinking="off", repeat=1,
             run_id="code-a"):
        path = self.run_dir(run_id) / ("%s__%s__think-%s__r%d.jsonl"
                                       % (task, tool, thinking, repeat))
        self.assertTrue(path.is_file(), "no log " + path.name)
        return self.read(path)

    def outcome(self, task, **kw):
        return self.cell(task, **kw)[-1]

    def calls_of(self, lines):
        return [c for ln in lines if "turn" in ln for c in ln["tool_calls"]]

    FIX_D = [turn("tool_use", [tcall("read_file", path="a.py")]),
             turn("tool_use", [edit("a.py", "VALUE = 1", "VALUE = 2")]),
             turn("tool_use", [run_test_call()]),
             turn("end_turn", text="Fixed.")]


class RunnerCode(CodeRunnerBase):

    def test_defect_run_passes_on_a_fresh_copy_and_originals_stay_unchanged(self):
        self.write_script("code-d", self.FIX_D)
        proc = self.runner("--type", "code", "--base-project", str(self.proj),
                           "--tests-dir", str(self.tests), "--data-dir",
                           str(self.data), "--test-timeout", "60",
                           "--tasks", "code-d", tools="none", repeats="2",
                           run_id="code-a")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Repeat 2 edits the same text again: it only works on a fresh copy.
        for repeat in (1, 2):
            self.assertEqual(self.outcome("code-d", repeat=repeat)["outcome"],
                             "pass", repeat)
        self.assertEqual(snapshot(self.orig), self.before)

    def test_defect_setup_is_applied_before_the_agent_starts(self):
        self.write_script("code-d", self.FIX_D)
        self.run_code(extra=("--tasks", "code-d"))
        first = self.calls_of(self.cell("code-d"))[0]
        self.assertIn("VALUE = 1", first["result"])
        self.assertNotIn("VALUE = 2", first["result"])
        # ... and the original project still has the clean value.
        self.assertIn("VALUE = 2", (self.proj / "a.py").read_text(encoding="utf-8"))

    def test_data_reaches_the_test_runs_through_the_environment(self):
        self.write_script("code-data", [turn("tool_use", [run_test_call()]),
                                        turn("end_turn", text="x")])
        self.run_code(extra=("--tasks", "code-data"))
        self.assertEqual(self.outcome("code-data")["outcome"], "pass")

    def test_the_model_s_claim_does_not_decide_the_score(self):
        self.write_script("code-d", [
            turn("tool_use", [run_test_call()])]
            + [turn("end_turn", text="All tests pass, the defect is fixed.")] * 20)
        self.run_code(extra=("--tasks", "code-d"))
        out = self.outcome("code-d")
        # The model stops after a failing run: the loop nudges until the limit.
        self.assertIn(out["outcome"], ("fail", "turn_limit"))
        self.assertNotEqual(out["outcome"], "pass")

    def test_model_that_never_ran_the_test_but_fixed_it_is_scored_by_the_runner(self):
        self.write_script("code-d", [
            turn("tool_use", [edit("a.py", "VALUE = 1", "VALUE = 2")]),
            turn("end_turn", text="done"),
            turn("end_turn", text="done"),
            turn("tool_use", [run_test_call()]),
            turn("end_turn", text="done")])
        self.run_code(extra=("--tasks", "code-d"))
        self.assertEqual(self.outcome("code-d")["outcome"], "pass")

    def test_loop_limit_run_is_scored_by_the_project_not_by_the_loop(self):
        # The model fixes the defect but never stops: the project passes.
        self.write_script("code-d", [turn("tool_use", [edit("a.py", "VALUE = 1",
                                                            "VALUE = 2")])]
                          + [turn("end_turn", text="done")] * 20)
        self.run_code(extra=("--tasks", "code-d"))
        out = self.outcome("code-d")
        self.assertEqual(out["outcome"], "pass")

    def test_fail_when_the_defect_is_not_fixed(self):
        self.write_script("code-d", [turn("end_turn", text="done")] * 20)
        self.run_code(extra=("--tasks", "code-d"))
        self.assertEqual(self.outcome("code-d")["outcome"], "fail")

    def test_defect_needs_the_baseline_suite_to_pass_too(self):
        # The named test (VALUE) passes, but a second behaviour (total) is broken
        # on the way: the baseline suite fails, so the run does not pass.
        self.write_script("code-d", [
            turn("tool_use", [edit("a.py", "VALUE = 1", "VALUE = 2")]),
            turn("tool_use", [edit("a.py", "result += item", "result -= item")]),
            turn("tool_use", [run_test_call()]),
            turn("end_turn", text="done")])
        self.run_code(extra=("--tasks", "code-d"))
        out = self.outcome("code-d")
        self.assertEqual(out["outcome"], "fail", out)
        self.assertEqual(out["final_test"], "pass")        # the named test itself passed
        self.assertEqual(out["baseline"], "fail")          # the baseline suite did not

    def test_feature_needs_the_baseline_suite_to_pass_too(self):
        # double() exists and is right, but VALUE (checked by the baseline) is broken.
        append = ("\n\ndef double(x):\n    return 2 * x\n")
        self.write_script("feature-f", [
            turn("tool_use", [edit("a.py", "return result",
                                   "return result" + append)]),
            turn("tool_use", [edit("a.py", "VALUE = 2", "VALUE = 3")]),
            turn("tool_use", [run_test_call()]),
            turn("end_turn", text="done")])
        self.run_code(extra=("--tasks", "feature-f"))
        self.assertEqual(self.outcome("feature-f")["outcome"], "fail")

    def test_feature_passes_when_named_test_and_baseline_pass(self):
        self.write_script("feature-f", [
            turn("tool_use", [edit("a.py", "return result",
                                   "return result\n\n\ndef double(x):\n"
                                   "    return 2 * x")]),
            turn("tool_use", [run_test_call()]),
            turn("end_turn", text="done")])
        self.run_code(extra=("--tasks", "feature-f"))
        out = self.outcome("feature-f")
        self.assertEqual(out["outcome"], "pass", out)
        self.assertTrue(out["project_imports"])

    def test_run_log_has_no_absolute_local_path_in_test_tails(self):
        self.write_script("feature-slow", [turn("end_turn", text="x")] * 20)
        self.run_code(extra=("--tasks", "feature-slow"))
        out = self.outcome("feature-slow")
        self.assertEqual(out["outcome"], "too_slow")
        self.assertNotRegex(json.dumps(out), r"[A-Za-z]:[\\/]")
        self.assertNotIn("Users", json.dumps(out))
        self.assertRegex(out["final_test_tail"], r'feature_f\.py", line \d+')

    def test_too_slow_broken_and_timeout_are_their_own_outcomes(self):
        for task in ("feature-slow", "feature-broken", "feature-hang"):
            self.write_script(task, [turn("end_turn", text="done")] * 20)
        # The hung test ends at the test limit, well before the run limit.
        self.run_code(extra=("--tasks", "feature-slow,feature-broken,feature-hang",
                             "--test-timeout", "30"), timeout="600")
        self.assertEqual(self.outcome("feature-slow")["outcome"], "too_slow")
        self.assertEqual(self.outcome("feature-broken")["outcome"], "broken")
        self.assertEqual(self.outcome("feature-hang")["outcome"], "timeout")

    def test_project_that_does_not_import_at_the_end_is_recorded(self):
        self.write_script("code-d", [
            turn("tool_use", [edit("a.py", "VALUE = 1", "VALUE = = 2")])]
            + [turn("end_turn", text="done")] * 20)
        self.run_code(extra=("--tasks", "code-d"))
        out = self.outcome("code-d")
        self.assertFalse(out["project_imports"])
        self.assertNotEqual(out["outcome"], "pass")

    def test_header_and_turn_lines_of_a_code_run(self):
        self.write_script("code-d", self.FIX_D)
        self.run_code(extra=("--tasks", "code-d"))
        lines = self.cell("code-d")
        h = lines[0]["header"]
        self.assertEqual(h["task_type"], "code")
        self.assertEqual(h["task_kind"], "defect")
        self.assertIsInstance(h["project_origin"], str)
        self.assertIn("base_project", h["project_origin"])
        # argv records what the caller typed; no other field may hold the
        # temp path. The folder name is matched: it is the same with either
        # slash, escaped or not, and in short or long parent forms.
        rest = {k: v for k, v in h.items() if k != "argv"}
        self.assertNotIn(self.tmp.name.lower(), json.dumps(rest).lower())
        calls = self.calls_of(lines)
        self.assertEqual(len([c for c in calls if c["name"] == "edit_file"]), 1)
        self.assertEqual([c["test"]["status"] for c in calls
                          if c["name"] == "run_test"], ["pass"])
        out = lines[-1]
        self.assertEqual((out["edit_calls"], out["test_runs"]), (1, 1))

    def test_tools_offered_with_none_and_with_vector(self):
        self.write_script("code-d", [turn("end_turn", text="x")] * 20)
        self.run_code(tools="none,vector", extra=("--tasks", "code-d"))
        none_turn = [ln for ln in self.cell("code-d", tool="none")
                     if "turn" in ln][0]
        vec_turn = [ln for ln in self.cell("code-d", tool="vector")
                    if "turn" in ln][0]
        self.assertCountEqual(none_turn["tools"],
                              ["read_file", "edit_file", "run_test"])
        self.assertCountEqual(vec_turn["tools"],
                              ["search_docs", "read_file", "edit_file",
                               "run_test"])

    def test_code_run_uses_the_code_prompt(self):
        self.write_script("code-d", self.FIX_D)
        self.run_code(extra=("--tasks", "code-d"))
        h = self.cell("code-d")[0]["header"]
        self.assertTrue(h["system_prompt"].endswith("system_code.txt"), h["system_prompt"])

    def test_oracle_is_refused_for_code_tasks(self):
        proc = self.run_code(tools="oracle", extra=("--tasks", "code-d"))
        self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_refused_without_an_approved_entry(self):
        proc = self.run_code(prereg="R-02", extra=("--tasks", "code-d"))
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(self.run_dir("code-a").exists())

    def test_finished_cell_is_not_overwritten_on_resume(self):
        self.write_script("code-d", self.FIX_D)
        self.run_code(extra=("--tasks", "code-d"))
        path = self.run_dir("code-a") / "code-d__none__think-off__r1.jsonl"
        before = path.read_bytes()
        proc = self.run_code(extra=("--tasks", "code-d", "--resume"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(path.read_bytes(), before)

    def test_search_type_runs_are_unchanged_by_the_code_options(self):
        # The default type stays search and needs no project options.
        proc = self.runner(tools="none", run_id="search-a")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        h = self.read(next(iter(self.logs("search-a"))))[0]["header"]
        self.assertNotEqual(h.get("task_type"), "code")


class ReportCode(CodeRunnerBase):
    def setUp(self):
        super().setUp()
        self.write_script("code-d", self.FIX_D)                     # pass
        self.write_script("feature-f", [turn("end_turn", text="x")] * 20)  # fail
        same = edit("a.py", "return result", "return result")
        self.write_script("feature-slow", [turn("tool_use", [same]),
                                           turn("tool_use", [same]),
                                           turn("tool_use", [run_test_call()])]
                          + [turn("end_turn", text="x")] * 20)    # too_slow
        self.run_code(extra=("--tasks", "code-d,feature-f,feature-slow"))

    def test_json_has_the_code_columns(self):
        rep = self.report_json(self.run_dir("code-a"))
        cell = rep["total"]["none/off"]
        self.assertEqual(cell["n"], 3)
        self.assertEqual(cell["correct"], 1)
        self.assertEqual(cell["by_type"]["defect"], {"n": 1, "correct": 1})
        self.assertEqual(cell["by_type"]["feature"], {"n": 2, "correct": 0})
        self.assertEqual(cell["outcomes"]["pass"], 1)
        self.assertEqual(cell["outcomes"]["fail"], 1)
        self.assertEqual(cell["outcomes"]["too_slow"], 1)
        # defect: 1 edit; feature-f: 0; feature-slow: 2 edit calls, 1 applied (no-op edit)
        self.assertAlmostEqual(cell["mean_repeated_edits"], 1 / 3)
        self.assertAlmostEqual(cell["mean_test_runs"], 2 / 3)
        self.assertIn("mean_edits", cell)
        self.assertEqual(cell["project_broken"], 0)
        for key in ("mean_input_tokens", "mean_output_tokens",
                    "mean_tool_calls", "mean_time_s", "wilson"):
            self.assertIn(key, cell)
        self.assertIn("code-d", rep["per_task"])

    def test_text_report_names_the_new_columns(self):
        proc = self.report(self.run_dir("code-a"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for word in ("defect", "feature", "pass", "too_slow", "edits",
                     "repeated", "test runs", "broken"):
            self.assertIn(word, proc.stdout)

    def test_project_broken_is_counted(self):
        self.write_script("code-d", [
            turn("tool_use", [edit("a.py", "VALUE = 1", "VALUE = = 2")])]
            + [turn("end_turn", text="x")] * 20)
        self.run_code(run_id="code-b", extra=("--tasks", "code-d"))
        cell = self.report_json(self.run_dir("code-b"))["total"]["none/off"]
        self.assertEqual(cell["project_broken"], 1)


class ReportTaskTestPassedExistingFailed(CodeRunnerBase):
    TITLE = "Task test passed, existing tests failed"

    def setUp(self):
        super().setUp()
        self.write_script("code-d", self.FIX_D)
        self.run_code(extra=("--tasks", "code-d"))
        src = self.run_dir("code-a") / "code-d__none__think-off__r1.jsonl"
        self.lines = self.read(src)
        src.unlink()

    def log(self, repeat, kind, outcome, thinking="off", **facts):
        """A copy of the real run log with another header and outcome line."""
        lines = json.loads(json.dumps(self.lines))
        lines[0]["header"].update(repeat=repeat, task_kind=kind,
                                  thinking=thinking)
        for key in ("final_test", "baseline", "final_test_tail"):
            lines[-1].pop(key, None)
        lines[-1].update(outcome=outcome, **facts)
        path = self.run_dir("code-a") / (
            "code-d__none__think-%s__r%d.jsonl" % (thinking, repeat))
        path.write_text("".join(json.dumps(x) + "\n" for x in lines),
                        encoding="utf-8")

    def section(self):
        proc = self.report(self.run_dir("code-a"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("## " + self.TITLE, proc.stdout)
        part = proc.stdout.split("## " + self.TITLE)[1].split("\n## ")[0]
        return [ln for ln in part.splitlines() if ln.startswith("|")][2:]

    def test_counted_by_cell_and_task_kind(self):
        failed = dict(final_test="pass", baseline="fail")
        self.log(1, "defect", "fail", **failed)
        self.log(2, "feature", "fail", **failed)
        self.log(3, "feature", "timeout", final_test="pass",
                 baseline="timeout")
        self.log(4, "feature", "pass", final_test="pass", baseline="pass")
        self.log(5, "feature", "fail", final_test="fail")
        self.log(6, "defect", "timeout")
        self.log(7, "defect", "max_tokens")
        self.log(1, "defect", "fail", thinking="on", **failed)
        self.assertEqual(self.section(), ["| none/on | 1 | 1 | 0 | 1 |",
                                          "| none/off | 7 | 1 | 2 | 3 |",
                                          "| all | 8 | 2 | 2 | 4 |"])

    def test_a_cell_with_none_shows_zero(self):
        self.log(1, "defect", "max_tokens")
        self.assertEqual(self.section(), ["| none/off | 1 | 0 | 0 | 0 |",
                                          "| all | 1 | 0 | 0 | 0 |"])

    def test_search_report_has_no_such_section(self):
        proc = self.runner(tools="none", run_id="search-a")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = self.report(self.run_dir("search-a"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn(self.TITLE, proc.stdout)


if __name__ == "__main__":
    unittest.main()
