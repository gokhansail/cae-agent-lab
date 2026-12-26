#!/usr/bin/env python3
"""Check an eval task file (format, counts, duplicates, setup and solution blocks, answer keys).

It checks the task file and never scores model
answers. Standard library only, no VTK, no network. Needs Python 3.11+ (tomllib).

Usage:
    python eval/check_tasks.py TASKS.toml [--partial] [--corpus DIR]

Exit code: 0 when no problem was found, 1 when problems were found, 2 when the
file or the corpus directory cannot be read. A line starting with "PROBLEM:" is
one problem. A line starting with "NOT RUN:" names a check that did not run;
such a check is never reported as passed.
"""
import argparse
import ast
import difflib
import re
import sys
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python older than 3.11
    tomllib = None

HERE = Path(__file__).resolve().parent
TYPES = ("search", "code")
DIFFICULTIES = ("easy", "medium", "hard")
TARGET_PER_TYPE = 15  # tasks of each type in a final task file
DUPLICATE_THRESHOLD = 0.85  # difflib ratio on lowercased, whitespace-collapsed prompts
CLASS_PATTERN = re.compile(r"^vtk[A-Za-z0-9_]+$")
TEST_PATTERN = re.compile(r"^([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)$")

COMMON_KEYS = {"id", "type", "prompt", "difficulty", "expected_classes", "example"}
CODE_KEYS = {"setup", "solution", "test"}
EDIT_KEYS = {"file", "old", "new"}


def normalise(text):
    return " ".join(text.lower().split())


def is_nonempty_str(value):
    return isinstance(value, str) and value.strip() != ""


def check_fields(task, label, problems):
    """Required fields and allowed values. Returns True when the task is usable."""
    ok = True
    if not is_nonempty_str(task.get("id")):
        problems.append(f"{label}: 'id' is missing or empty")
        ok = False
    if task.get("type") not in TYPES:
        problems.append(f"{label}: 'type' must be one of {', '.join(TYPES)}")
        ok = False
    if not is_nonempty_str(task.get("prompt")):
        problems.append(f"{label}: 'prompt' is missing or empty")
        ok = False
    if task.get("difficulty") not in DIFFICULTIES:
        problems.append(f"{label}: 'difficulty' must be one of {', '.join(DIFFICULTIES)}")
        ok = False
    classes = task.get("expected_classes")
    if not isinstance(classes, list) or not classes:
        problems.append(f"{label}: 'expected_classes' must be a non-empty list")
        ok = False
    else:
        for name in classes:
            if not isinstance(name, str) or not CLASS_PATTERN.match(name):
                problems.append(f"{label}: expected class {name!r} is not a VTK class name (vtkXxx)")
                ok = False
        if len(set(map(str, classes))) != len(classes):
            problems.append(f"{label}: 'expected_classes' has repeated entries")
            ok = False
    if "example" in task and not isinstance(task["example"], bool):
        problems.append(f"{label}: 'example' must be true or false")
        ok = False
    allowed = COMMON_KEYS | (CODE_KEYS if task.get("type") == "code" else set())
    for key in sorted(set(task) - allowed):
        problems.append(f"{label}: field '{key}' is not allowed here")
        ok = False
    return ok


def project_text(base_dir):
    return {p.relative_to(base_dir).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(base_dir.rglob("*.py"))}


def check_edit(task, label, base_dir, problems, key):
    """Rules of an edit block ('setup' or 'solution'). Returns True when the block is present."""
    value = task.get(key, [])
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(s, dict) for s in value):
        problems.append(f"{label}: '{key}' must be one table")
        return True
    if len(value) > 1:
        problems.append(f"{label}: {len(value)} {key} blocks, at most 1 allowed")
        return True
    if not value:
        return False
    block = value[0]
    for field in sorted(set(block) - EDIT_KEYS):
        problems.append(f"{label}: {key} field '{field}' is not allowed")
    for field in sorted(EDIT_KEYS):
        if not isinstance(block.get(field), str):
            problems.append(f"{label}: {key} needs a text field '{field}'")
            return True
    old, new, name = block["old"], block["new"], block["file"]
    if old == "":
        problems.append(f"{label}: {key} 'old' text is empty")
        return True
    if old == new:
        problems.append(f"{label}: {key} 'old' and 'new' are identical")
    files = project_text(base_dir)
    if name not in files:
        problems.append(f"{label}: {key} file '{name}' is not in the base project")
        return True
    total = sum(text.count(old) for text in files.values())
    in_file = files[name].count(old)
    if total != 1 or in_file != 1:
        problems.append(f"{label}: {key} 'old' text appears {total} times in the base project "
                        f"({in_file} in '{name}'), it must appear exactly once")
    return True


def check_code_edits(task, label, base_dir, problems):
    """A code task has exactly one of 'setup' (defect task) or 'solution' (feature task)."""
    has_setup = check_edit(task, label, base_dir, problems, "setup")
    has_solution = check_edit(task, label, base_dir, problems, "solution")
    if has_setup and has_solution:
        problems.append(f"{label}: a code task has either 'setup' or 'solution', not both")
    elif not has_setup and not has_solution:
        problems.append(f"{label}: a code task needs one of 'setup' (defect) or 'solution' (feature)")


def check_test_ref(task, label, tests_dir, problems):
    ref = task.get("test")
    if not isinstance(ref, str) or not TEST_PATTERN.match(ref):
        problems.append(f"{label}: 'test' must look like module.Class.method")
        return
    module, cls, method = ref.split(".")
    path = tests_dir / f"{module}.py"
    if not path.is_file():
        problems.append(f"{label}: test module '{module}.py' does not exist")
        return
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        problems.append(f"{label}: test module '{module}.py' cannot be parsed")
        return
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            if any(isinstance(n, ast.FunctionDef) and n.name == method for n in node.body):
                return
            problems.append(f"{label}: test class '{cls}' has no method '{method}'")
            return
    problems.append(f"{label}: test class '{cls}' not found in '{module}.py'")


def corpus_names(corpus_dir):
    """Names of corpus files without extension; a 'class' prefix (doc pages) is accepted."""
    names = set()
    for path in corpus_dir.rglob("*"):
        if path.is_file():
            stem = path.name.split(".")[0]
            names.add(stem)
            if stem.startswith("class"):
                names.add(stem[len("class"):])
    return names


def check_duplicates(tasks, problems):
    items = [(t["id"], normalise(t["prompt"])) for t in tasks
             if is_nonempty_str(t.get("id")) and is_nonempty_str(t.get("prompt"))]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            ratio = difflib.SequenceMatcher(None, items[i][1], items[j][1]).ratio()
            if ratio >= DUPLICATE_THRESHOLD:
                problems.append(f"{items[i][0]} and {items[j][0]}: prompts are near-duplicates "
                                f"(similarity {ratio:.2f}, threshold {DUPLICATE_THRESHOLD})")


def run(args, out):
    problems = []
    path = Path(args.tasks)
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        print(f"PROBLEM: cannot read {path}: {error}", file=out)
        return 2

    for key in sorted(set(data) - {"task"}):
        problems.append(f"top level: table or field '{key}' is not allowed (use [[task]])")
    tasks = data.get("task", [])
    if not isinstance(tasks, list) or not all(isinstance(t, dict) for t in tasks):
        print("PROBLEM: 'task' must be an array of tables ([[task]])", file=out)
        return 1

    base_dir = Path(args.base_project)
    tests_dir = Path(args.tests_dir)
    seen = set()
    for index, task in enumerate(tasks, start=1):
        label = task["id"] if is_nonempty_str(task.get("id")) else f"task #{index}"
        usable = check_fields(task, label, problems)
        if is_nonempty_str(task.get("id")):
            if task["id"] in seen:
                problems.append(f"{label}: id is used more than once")
            seen.add(task["id"])
        if not usable:
            continue
        if task["type"] == "code":
            check_code_edits(task, label, base_dir, problems)
            if "test" not in task:
                problems.append(f"{label}: a code task needs a 'test' (behaviour test that decides the pass)")
            else:
                check_test_ref(task, label, tests_dir, problems)

    valid = [t for t in tasks if t.get("type") in TYPES and isinstance(t.get("expected_classes"), list)
             and is_nonempty_str(t.get("id"))]
    real = [t for t in valid if t.get("example") is not True and t.get("difficulty") in DIFFICULTIES]
    examples = [t for t in valid if t.get("example") is True]
    print(f"file: {path} ({len(tasks)} tasks, {len(examples)} marked example)", file=out)

    if examples and not args.partial:
        for t in examples:
            problems.append(f"{t['id']}: example task in a final file (only allowed with --partial)")

    for kind in TYPES:
        count = sum(1 for t in real if t["type"] == kind)
        line = f"count {kind}: {count} of {TARGET_PER_TYPE}"
        if args.partial:
            print(f"REPORT: {line} (--partial, count not enforced)", file=out)
            if count > TARGET_PER_TYPE:
                problems.append(f"{kind}: {count} tasks, more than {TARGET_PER_TYPE}")
        else:
            print(f"REPORT: {line}", file=out)
            if count != TARGET_PER_TYPE:
                problems.append(f"{kind}: {count} tasks, exactly {TARGET_PER_TYPE} required")

    for kind in TYPES:
        spread = {d: sum(1 for t in real if t["type"] == kind and t["difficulty"] == d)
                  for d in DIFFICULTIES}
        text = ", ".join(f"{d} {n}" for d, n in spread.items())
        print(f"REPORT: difficulty {kind} (examples excluded): {text}", file=out)

    check_duplicates(tasks, problems)
    print(f"REPORT: duplicate check ran, threshold {DUPLICATE_THRESHOLD} (difflib ratio on prompts)", file=out)

    corpus_ran = False
    if args.corpus:
        corpus_dir = Path(args.corpus)
        if not corpus_dir.is_dir():
            print(f"PROBLEM: corpus directory '{corpus_dir}' does not exist", file=out)
            return 2
        names = corpus_names(corpus_dir)
        if not names:
            print(f"PROBLEM: corpus directory '{corpus_dir}' has no files", file=out)
            return 2
        corpus_ran = True
        for t in valid:
            for name in t["expected_classes"]:
                if isinstance(name, str) and name not in names:
                    problems.append(f"{t['id']}: expected class {name} not found in the corpus")
        print(f"REPORT: answer-key check ran against {corpus_dir} ({len(names)} names)", file=out)
    else:
        print("NOT RUN: answer-key check (no --corpus given). Expected classes are NOT verified.", file=out)

    for line in problems:
        print(f"PROBLEM: {line}", file=out)
    if problems:
        print(f"RESULT: {len(problems)} problem(s)", file=out)
        return 1
    note = "" if corpus_ran else " (answer-key check did not run)"
    print(f"RESULT: no problems found{note}", file=out)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check an eval task file.")
    parser.add_argument("tasks", help="path to the task file (TOML)")
    parser.add_argument("--partial", action="store_true",
                        help="report the task counts instead of enforcing 15 + 15")
    parser.add_argument("--corpus", help="directory of the pinned corpus, for the answer-key check")
    parser.add_argument("--base-project", default=str(HERE / "base_project"))
    parser.add_argument("--tests-dir", default=str(HERE / "behaviour_tests"))
    args = parser.parse_args(argv)
    if tomllib is None:
        print("PROBLEM: Python 3.11 or newer is needed (tomllib); the project targets 3.12",
              file=sys.stderr)
        return 2
    return run(args, sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
