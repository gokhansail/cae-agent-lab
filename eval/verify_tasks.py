#!/usr/bin/env python3
"""Prove that the code tasks of an eval task file work (run under VTK).

It runs the named behaviour test of each code task
on a throw-away copy of the project and never scores model answers. The static
checks stay in check_tasks.py (run it first); this script only needs the project
to be runnable.

Per code task, on a fresh temporary copy of the base project and the tests:
  defect task   (has 'setup')    the named test PASSES on the clean project and
                                 FAILS after the setup is applied.
  feature task  (has 'solution') the named test FAILS on the clean project and
                                 PASSES after the solution is applied, and the
                                 whole discovered baseline suite still passes.
Only the task's named test is run, in a subprocess with a timeout. A test run
that broke (the test module cannot be imported, no test was run) is told apart
from an ordinary failure; a timeout is always a problem.

Usage:
    uv run --no-project --python 3.12 --with vtk==9.7.1 python eval/verify_tasks.py TASKS.toml
        [--base-project DIR] [--tests-dir DIR] [--data-dir DIR] [--timeout SECONDS] [--vtk-module NAME]

The copy keeps the base project and the tests as sibling folders under their
own names, so a test module that inserts "../<base project>" into sys.path works.
The original files are never modified.

The data folder (--data-dir, default eval/data next to this script; fill it with
eval/fetch_data.py) is not copied. Its absolute path is passed to every test run
in the environment variable BRACKET_DATA_DIR, so the copies read the original data.
If the default folder is missing the run is "NOT RUN:" (exit 2).

Exit code: 0 when every code task was proved, 1 when problems were found, 2 when
the file cannot be read or the run cannot start (for example VTK cannot be
imported: "NOT RUN:", never reported as passed). "PROBLEM:" starts one problem,
"PROVED:" one proved task.
"""
import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python older than 3.11
    tomllib = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tasks  # noqa: E402  (same folder; reuses the reference pattern and text helper)

HERE = Path(__file__).resolve().parent
DEFAULT_TIMEOUT = 180
PASS, FAIL, BROKEN, TIMEOUT = "pass", "fail", "broken", "timeout"
RAN_PATTERN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)


def run_unittest(args, cwd, timeout, data_dir):
    """Run python -m unittest with args. Returns (PASS|FAIL|BROKEN|TIMEOUT, output)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", BRACKET_DATA_DIR=str(data_dir))
    try:
        done = subprocess.run([sys.executable, "-m", "unittest", *args], cwd=cwd, env=env,
                              capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return TIMEOUT, ""
    text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    ran = RAN_PATTERN.search(text)
    if "unittest.loader._FailedTest" in text or not ran or int(ran.group(1)) == 0:
        return BROKEN, text  # the test could not be loaded or no test ran
    return (PASS if done.returncode == 0 else FAIL), text


def tail(text, lines=6):
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(line.strip() for line in kept)


def edit_of(task, key):
    value = task.get(key)
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        return value[0]
    return None


def apply_edit(project_dir, block):
    """Apply one edit to the copied project. Returns an error text or None."""
    target = project_dir / str(block.get("file", ""))
    old, new = block.get("old"), block.get("new")
    if not (isinstance(old, str) and isinstance(new, str)) or not target.is_file():
        return "the edit block is incomplete or its file is missing (run check_tasks.py first)"
    text = target.read_text(encoding="utf-8")
    if old == "" or text.count(old) != 1:
        return "the 'old' text does not appear exactly once in its file (run check_tasks.py first)"
    target.write_text(text.replace(old, new), encoding="utf-8")
    return None


def verify_task(task, base_dir, tests_dir, data_dir, timeout):
    """Returns (proved_text, problem_text); exactly one of them is set."""
    label = task["id"]
    ref = task.get("test")
    if not isinstance(ref, str) or not check_tasks.TEST_PATTERN.match(ref):
        return None, f"{label}: 'test' must look like module.Class.method"
    setup, solution = edit_of(task, "setup"), edit_of(task, "solution")
    if (setup is None) == (solution is None):
        return None, f"{label}: a code task needs exactly one of 'setup' or 'solution'"
    kind, block = ("defect", setup) if setup else ("feature", solution)

    with tempfile.TemporaryDirectory(prefix="verify_tasks_") as tmp:
        root = Path(tmp)
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(base_dir, root / base_dir.name, ignore=ignore)
        shutil.copytree(tests_dir, root / tests_dir.name, ignore=ignore)
        project, tests = root / base_dir.name, root / tests_dir.name

        def run_named(stage):
            status, text = run_unittest([ref], tests, timeout, data_dir)
            if status == TIMEOUT:
                return None, f"{label}: timeout after {timeout} s {stage}"
            if status == BROKEN:
                return None, f"{label}: the test run broke {stage} (not an ordinary failure): {tail(text)}"
            return status, None

        status, problem = run_named("on the clean project")
        if problem:
            return None, problem
        if kind == "defect" and status != PASS:
            return None, f"{label}: the named test does not pass on the clean project"
        if kind == "feature" and status != FAIL:
            return None, f"{label}: the named test already passes on the clean project"

        error = apply_edit(project, block)
        if error:
            return None, f"{label}: cannot apply the {'setup' if setup else 'solution'}: {error}"
        stage = "after the setup" if setup else "after the solution"
        status, problem = run_named(stage)
        if problem:
            return None, problem
        if kind == "defect":
            if status != FAIL:
                return None, f"{label}: the named test still passes after the setup"
            return f"{label}: defect: test passes on the clean project and fails after the setup", None
        if status != PASS:
            return None, f"{label}: the named test does not pass after the solution"
        status, text = run_unittest(["discover", "-s", tests.name], root, timeout, data_dir)
        if status == TIMEOUT:
            return None, f"{label}: timeout after {timeout} s in the baseline suite with the solution applied"
        if status != PASS:
            return None, f"{label}: the baseline suite does not pass with the solution applied: {tail(text)}"
        return (f"{label}: feature: test fails on the clean project and passes after the solution; "
                f"baseline suite passes with the solution"), None


def run(args, out):
    if tomllib is None:
        print("NOT RUN: Python 3.11 or newer is needed (tomllib); the project targets 3.12", file=out)
        return 2
    try:
        importlib.import_module(args.vtk_module)
    except ImportError:
        print(f"NOT RUN: '{args.vtk_module}' cannot be imported. Nothing was verified; "
              f"run under VTK (see the usage in the script header).", file=out)
        return 2
    path = Path(args.tasks)
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        print(f"PROBLEM: cannot read {path}: {error}", file=out)
        return 2
    tasks = data.get("task", [])
    if not isinstance(tasks, list) or not all(isinstance(t, dict) for t in tasks):
        print("PROBLEM: 'task' must be an array of tables ([[task]])", file=out)
        return 2
    base_dir, tests_dir = Path(args.base_project).resolve(), Path(args.tests_dir).resolve()
    for folder in (base_dir, tests_dir):
        if not folder.is_dir():
            print(f"PROBLEM: directory '{folder}' does not exist", file=out)
            return 2

    data_dir = Path(args.data_dir or HERE / "data").resolve()
    if not data_dir.is_dir():
        if args.data_dir:
            print(f"PROBLEM: directory '{data_dir}' does not exist", file=out)
        else:
            print(f"NOT RUN: the data folder '{data_dir}' is missing. Nothing was verified; "
                  f"run eval/fetch_data.py first.", file=out)
        return 2

    problems, proved = [], 0
    code_tasks = [t for t in tasks if t.get("type") == "code"]
    for task in code_tasks:
        if not check_tasks.is_nonempty_str(task.get("id")):
            problems.append("a code task has no id")
            continue
        good, bad = verify_task(task, base_dir, tests_dir, data_dir, args.timeout)
        if good:
            proved += 1
            print(f"PROVED: {good}", file=out)
        else:
            problems.append(bad)
    print(f"file: {path} ({len(tasks)} tasks, {len(code_tasks)} code tasks verified, "
          f"{len(tasks) - len(code_tasks)} other skipped)", file=out)
    for line in problems:
        print(f"PROBLEM: {line}", file=out)
    if problems:
        print(f"RESULT: {len(problems)} problem(s), {proved} code task(s) proved", file=out)
        return 1
    print(f"RESULT: no problems found, {proved} code task(s) proved", file=out)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify the code tasks of an eval task file.")
    parser.add_argument("tasks", help="path to the task file (TOML)")
    parser.add_argument("--base-project", default=str(HERE / "base_project"))
    parser.add_argument("--tests-dir", default=str(HERE / "behaviour_tests"))
    parser.add_argument("--data-dir", default=None,
                        help="folder with the downloaded data (default eval/data next to this script)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help="seconds allowed for each test run (default %(default)s)")
    parser.add_argument("--vtk-module", default="vtk",
                        help="module whose import proves the run environment (default %(default)s; "
                             "the unit tests of this script name a standard-library module instead)")
    return run(parser.parse_args(argv), sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
