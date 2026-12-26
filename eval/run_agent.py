"""Measurement runner: runs `caeagent ask` over the eval tasks, one process
per run, and writes one raw log per cell.

Cells: task x tool (none, keyword, vector, ...) x thinking (on, off) x repeat.
The seed of a run is its repeat number.

A run is refused unless the pre-registration file holds an approved entry with
the id given by --prereg. The default file is docs/PREREGISTRATION.md;
--prereg-file PATH names another one. An entry
starts at a level-2 heading that begins with the id (the id not followed by a
letter, digit, _ or -), runs to the next level-2 heading and holds a status
line with an approval date, exactly in this form:

    ## R-01 - what is measured, and the threshold

    - **Status:** approved 2026-01-31

In the file, the heading and the status line start at the first column.

    python eval/run_agent.py --prereg R-01 --prereg-file FILE --run-id r01
        --tools none,keyword,vector

Tool `oracle` offers no tools: the question is the task prompt
followed by the class card of the first expected class. `--provider cloud`
runs the Anthropic model with adaptive thinking and one effort level (no
temperature, no seed). Cost is computed from the logged tokens; `--max-usd`
stops the run once the summed cost reaches it (exit code 3), and `--pilot`
runs one run per tool on one task and prints an estimate for the full set.

Code tasks (`--type code`): every run works on a fresh temporary copy
of the base project and the behaviour tests (sibling folders, as in
eval/verify_tasks.py); the defect setup is applied before the agent starts;
the bracket data is read through BRACKET_DATA_DIR. After the loop the runner
runs the task's named test itself (every code task also needs the whole
baseline suite to pass), so the model's claim never decides the score.
Outcomes: pass, fail, too_slow, broken, timeout, and the other kinds.
The original project and tests are never modified.

`--sandbox docker` runs every test of a code task in a container, also
the tests of the agent; the header says which sandbox was used. When docker is
not usable the runner stops with exit code 4: the cell gets no log and
--resume runs it again. A run folder keeps one sandbox and one image.

Logs go to <runs-dir>/<run-id>/<task>__<tool>__think-<on|off>__r<N>.jsonl
(default runs dir eval/data/runs, not committed). Line 1 is the header, then
the caeagent turn lines, then the outcome line. An existing run directory is
refused unless --resume, which skips cells whose log has an outcome line.

`--agent graph` runs `caeagent graph` instead of `caeagent ask`; the
log then holds one node line per graph node instead of turn lines, and the
header carries "agent": "graph". The outcome kinds are those of the loop plus
repeated_edit (the third identical edit of a round); a code task that ends so
is scored by the runner's own test, like one that ends at the turn limit.

This file also holds the scoring and outcome rules that eval/report_runs.py
counts with, so the report recounts from the raw logs.
"""

import argparse
import datetime
import json
import os
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caeagent import embedders, providers, tools as agent_tools  # noqa: E402
from caeagent import docsearch, projecttest, vectorstore  # noqa: E402
from caeagent.projecttools import CODE_TURN_LIMIT  # noqa: E402
from caeagent.doxypage import parse_class_page  # noqa: E402
from retrieval import vtk_version  # noqa: E402
import verify_tasks  # noqa: E402  (apply_edit and edit_of: one way to set up a defect)

DEFAULT_TASKS = REPO / "eval" / "tasks.toml"
DEFAULT_CORPUS = REPO / "eval" / "data" / "corpus"
DEFAULT_RUNS = REPO / "eval" / "data" / "runs"
DEFAULT_PREREG = REPO / "docs" / "PREREGISTRATION.md"
PROMPT_TOOLS = REPO / "eval" / "prompts" / "system_tools.txt"
PROMPT_NONE = REPO / "eval" / "prompts" / "system_none.txt"
PROMPT_ORACLE = REPO / "eval" / "prompts" / "system_oracle.txt"
PROMPT_CODE = REPO / "eval" / "prompts" / "system_code.txt"
DEFAULT_BASE_PROJECT = REPO / "eval" / "base_project"
DEFAULT_TESTS = REPO / "eval" / "behaviour_tests"
DEFAULT_DATA = REPO / "eval" / "data"
DEFAULT_TEST_TIMEOUT = 180.0
DEFAULT_TIMEOUT = {"search": 600.0, "code": 1800.0}
TOOLS = ("none", "keyword", "bm25", "vector", "oracle")
CLASS_PAGE_DIR = "vtk-class-reference"

# USD per million input / output tokens, for prompts up to 100K tokens.
# Source: Anthropic's published API pricing, as of 2026-11-03.
PRICES_USD_PER_MILLION = {"claude-haiku-5-5": (0.10, 0.50)}
DEFAULT_MAX_USD = 1.0
EXIT_COST_CAP = 3
CAP_EPSILON = 1e-9  # float noise in the sum of many small costs

# Outcome kinds the report counts. too_slow belongs to the code-task
# time limits and does not occur on search tasks.
OUTCOMES = ("answer", "pass", "fail", "max_tokens", "context_full",
            "timeout", "too_slow", "broken", "error", "refusal",
            "turn_limit", "repeated_edit")
# A digit may follow "vtk" when a capital comes next (vtk3DLinearGridPlaneCutter);
# lowercase words such as vtkmodules or vtk9 are not class names.
# The pattern is defined once, in caeagent/docsearch.py.
CLASS_RE = docsearch.CLASS_NAME_RE


# --- rules shared with the report ------------------------------------------

def is_outcome_line(line):
    return "outcome" in line and "turn" not in line and "header" not in line


def finished(lines):
    return bool(lines) and is_outcome_line(lines[-1])


def model_lines(lines):
    """The lines that hold tokens and tool calls: the turn lines of a loop
    log or the node lines of a graph log."""
    return [ln for ln in lines if "turn" in ln or "node" in ln]


def classify(lines):
    """The outcome kind of a finished run: timeout and error as written,
    context_full when any turn's input plus output tokens reach the context
    size, else the outcome line's own kind. A graph node line with tool calls
    can sum several model calls, so it is not held against the context size."""
    outcome = lines[-1]["outcome"]
    if outcome in ("timeout", "error"):
        return outcome
    header = lines[0].get("header", {}) if lines else {}
    if header.get("provider") == "cloud":
        return outcome  # the context limit belongs to the local model
    for line in model_lines(lines):
        one_call = "turn" in line or not line.get("tool_calls")
        if one_call and (line.get("input_tokens", 0)
                         + line.get("output_tokens", 0)
                         >= providers.LOCAL_NUM_CTX):
            return "context_full"
    return outcome


def is_code_header(header):
    return header.get("task_type") == "code"


def is_pass(outcome):
    """Code-task score: the runner's own test run passed (and the baseline
    suite too, for defect and feature tasks alike). The model's answer text is not read."""
    return outcome == "pass"


def first_class(text):
    m = CLASS_RE.search(text or "")
    return m.group(0) if m else None


def is_correct(outcome, answer, expected):
    """Search-task score: the first VTK class named in the final
    answer is an expected class."""
    return outcome == "answer" and first_class(answer) in set(expected)


def is_grounded(lines, expected):
    """An expected class appears in the text of a search_docs result."""
    for line in lines:
        for c in line.get("tool_calls") or ():
            if c.get("name") != "search_docs":
                continue
            for name in expected:
                if re.search(r"(?<![A-Za-z0-9_])" + re.escape(name)
                             + r"(?![A-Za-z0-9_])", c.get("result") or ""):
                    return True
    return False


def run_cost(model, lines):
    """Cost in USD of one run from its logged tokens, or None when the model
    has no price."""
    price = PRICES_USD_PER_MILLION.get(model)
    if price is None:
        return None
    calls = model_lines(lines)
    tokens_in = sum(ln.get("input_tokens", 0) for ln in calls)
    tokens_out = sum(ln.get("output_tokens", 0) for ln in calls)
    return (tokens_in * price[0] + tokens_out * price[1]) / 1e6


def logged_cost(run_dir):
    """Summed cost of the logs in a run directory (priced models only)."""
    total = 0.0
    for path in sorted(Path(run_dir).glob("*.jsonl")):
        lines = read_lines(path)
        if lines and "header" in lines[0]:
            total += run_cost(lines[0]["header"].get("model"), lines) or 0.0
    return total


# --- pre-registration -------------------------------------------------------

def check_prereg(path, rid):
    """Returns an error text, or None when the entry exists and is approved."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        return "cannot read the pre-registration file: %s" % e
    section = None
    for part in re.split(r"(?m)^## ", text)[1:]:
        if re.match(re.escape(rid) + r"(?![\w-])", part):
            section = part
            break
    if section is None:
        return "no pre-registration entry %s in %s" % (rid, path)
    if not re.search(r"(?m)^- \*\*Status:\*\* approved \d{4}-\d{2}-\d{2}\s*$",
                     section):
        return "pre-registration entry %s is not approved" % rid
    return None


# --- environment facts for the header --------------------------------------

def git_state():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                                capture_output=True, text=True,
                                timeout=30).stdout.strip() or None
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(REPO),
            capture_output=True, text=True, timeout=30).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit, dirty


def ollama(path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        embedders.OLLAMA_URL + path, data=data,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_facts(model):
    """(model digest, Ollama version) from the server."""
    version = ollama("/api/version", timeout=30).get("version")
    digest = None
    for m in ollama("/api/tags", timeout=30).get("models", []):
        if m.get("name") in (model, model + ":latest"):
            digest = m.get("digest")
    if digest is None:
        raise RuntimeError("model %s is not on the Ollama server" % model)
    return digest, version


# --- warm-up ----------------------------------------------------------------

def warm_up(args, run_dir):
    """One call per model before the first measured run; its time and the
    Ollama load_duration go to a run-level file."""
    info = {"model": args.model, "provider": args.provider,
            "time_s": None, "load_duration_ns": None, "embedder": None}
    started = time.perf_counter()
    if args.provider == "local":
        reply = ollama("/api/chat", {
            "model": args.model, "stream": False, "think": False,
            "messages": [{"role": "user", "content": "Say OK."}],
            "options": {"num_ctx": providers.LOCAL_NUM_CTX,
                        "num_predict": 8}})
        info["time_s"] = round(time.perf_counter() - started, 3)
        info["load_duration_ns"] = reply.get("load_duration")
    else:  # the cloud model needs no warm-up call
        info["time_s"] = round(time.perf_counter() - started, 3)
    if args.provider != "fake" and "vector" in args.tool_list:
        t = time.perf_counter()  # the embedding model loads too
        try:
            vectorstore.search_paths(str(args.corpus), "vector", "warm-up", 1)
            info["embedder"] = {"time_s": round(time.perf_counter() - t, 3)}
        except Exception as e:  # recorded; the runs show the failure
            info["embedder"] = {"error": type(e).__name__ + ": " + str(e)}
    name = "warmup.json"
    n = 1
    while (run_dir / name).exists():  # a resumed run warms up again
        n += 1
        name = "warmup-%d.json" % n
    (run_dir / name).write_text(json.dumps(info, indent=2) + "\n",
                                encoding="utf-8")


# --- one run ----------------------------------------------------------------

def cell_name(task, tool, thinking, repeat):
    return "%s__%s__think-%s__r%d.jsonl" % (task, tool, thinking, repeat)


def read_lines(path):
    out = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for ln in text.splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass  # a line cut off by a kill
    return out


def fake_script_for(args, task_id):
    p = Path(args.fake_script) if args.fake_script else None
    if p is None or not p.is_dir():
        return p
    own = p / (task_id + ".json")
    return own if own.is_file() else p / "default.json"


def prompt_file(args, tool, task=None):
    if task is not None and task.get("type") == "code":
        return Path(args.prompt_code)
    if tool == "none":
        return Path(args.prompt_none)
    if tool == "oracle":
        return Path(args.prompt_oracle)
    return Path(args.prompt_tools)


def oracle_card(corpus, class_name):
    """The class card (the text read_file returns for a class page) of one
    class, or (None, reason)."""
    path = Path(corpus) / CLASS_PAGE_DIR / ("class%s.html" % class_name)
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, "no class page %s" % path.name
    page = parse_class_page(raw)
    if page is None:
        return None, "%s is not a class page" % path.name
    return page.card(agent_tools.READ_CAP_CHARS), None


def oracle_messages(tasks, corpus):
    """{task id: question} for tool oracle, and a list of problems."""
    messages, problems = {}, []
    for t in tasks:
        expected = t.get("expected_classes") or []
        if not expected:
            problems.append("task %s has no expected class" % t["id"])
            continue
        card, why = oracle_card(corpus, expected[0])
        if card is None:
            problems.append("task %s, class %s: %s" % (t["id"], expected[0],
                                                       why))
            continue
        messages[t["id"]] = t["prompt"] + "\n\n" + card
    return messages, problems


def repo_relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return path.name


def task_kind(task):
    """defect (has a setup edit) or feature (has a solution edit)."""
    return "defect" if verify_tasks.edit_of(task, "setup") else "feature"


def score_code_run(task, kind, root, project, tests, data_dir, test_timeout,
                   sandbox=None):
    """Run the scored tests on the finished copy. Returns (outcome kind,
    facts for the outcome line)."""
    status, text = projecttest.run_named_test(
        task["test"], tests, test_timeout, data_dir, sandbox)
    facts = {"final_test": status}
    if status == projecttest.PASS:
        kind_out = "pass"
    else:
        kind_out = status  # fail, too_slow, broken or timeout
        facts["final_test_tail"] = projecttest.short_output(
            projecttest.mask_paths(text, [root]), 8, 800)
    if kind_out == "pass":
        # Every code task also needs the whole baseline suite to pass (a
        # partial fix of a defect must not break or skip other behaviour).
        b_status, b_text = projecttest.run_unittest(
            ["discover", "-s", tests.name], root, test_timeout, data_dir,
            sandbox)
        facts["baseline"] = b_status
        if b_status != projecttest.PASS:
            kind_out = b_status
            facts["final_test_tail"] = projecttest.short_output(
                projecttest.mask_paths(b_text, [root]), 8, 800)
    return kind_out, facts


def run_one(args, task, tool, thinking, repeat, header_base, final):
    part = final.with_suffix(".part")
    if part.exists():
        part.unlink()
    code = task.get("type") == "code"
    question = (args.oracle_questions[task["id"]] if tool == "oracle"
                else task["prompt"])
    cloud = args.provider == "cloud"
    tmp = tempfile.TemporaryDirectory(prefix="run_agent_code_") if code \
        else None
    box = None
    try:
        cmd = [sys.executable, "-m", "caeagent",
               "graph" if args.agent == "graph" else "ask", question,
               "--provider", args.provider, "--model", args.model,
               "--thinking", thinking, "--corpus", str(args.corpus),
               "--search", "none" if tool == "oracle" else tool,
               "--log", str(part),
               "--system-prompt", str(prompt_file(args, tool, task))]
        if code:
            root = Path(tmp.name)
            base, tests_src = Path(args.base_project), Path(args.tests_dir)
            ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
            shutil.copytree(base, root / base.name, ignore=ignore)
            shutil.copytree(tests_src, root / tests_src.name, ignore=ignore)
            project, tests = root / base.name, root / tests_src.name
            kind = task_kind(task)
            block = verify_tasks.edit_of(task, "setup")
            if block is not None:  # the defect goes in before the agent starts
                problem = verify_tasks.apply_edit(project, block)
                if problem:
                    raise RuntimeError("task %s: setup failed: %s"
                                       % (task["id"], problem))
            cmd += ["--project", str(project), "--tests-dir", str(tests),
                    "--test", task["test"], "--data-dir", str(args.data_dir),
                    "--test-timeout", str(args.test_timeout)]
            if args.sandbox == "docker":
                box = projecttest.DockerSandbox(project, tests, args.data_dir,
                                                args.sandbox_image)
                cmd += ["--sandbox", "docker",
                        "--sandbox-image", args.sandbox_image]
        if cloud:  # no seed and no temperature are sent to the cloud model
            cmd += ["--effort", args.effort]
        else:
            cmd += ["--seed", str(repeat)]
            if args.temperature is not None:
                cmd += ["--temperature", str(args.temperature)]
        script = fake_script_for(args, task["id"])
        if args.provider == "fake" and script is not None:
            cmd += ["--fake-script", str(script)]
        started = time.perf_counter()
        timed_out, exit_code, stderr = False, None, ""
        try:
            proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True,
                                  text=True, timeout=args.timeout)
            exit_code, stderr = proc.returncode, proc.stderr
        except subprocess.TimeoutExpired:
            timed_out = True
        elapsed = round(time.perf_counter() - started, 3)

        lines = read_lines(part)
        if exit_code == projecttest.EXIT_SANDBOX:  # the cell stays unfinished
            raise projecttest.SandboxError(
                lines[-1].get("message") if lines else stderr.strip()[-300:])
        extra = vector_facts() if tool == "vector" else {}
        header = dict(header_base, **extra, tool=tool, thinking=thinking,
                      repeat=repeat, seed=None if cloud else repeat,
                      task=task["id"], user_message=question,
                      system_prompt=repo_relative(
                          prompt_file(args, tool, task)),
                      system_prompt_sha256=hashlib.sha256(
                          prompt_file(args, tool, task).read_bytes()
                      ).hexdigest())
        if args.agent == "graph":
            header["agent"] = "graph"
        if code:
            header.update(
                task_type="code", task_kind=kind, test=task["test"],
                project_origin=repo_relative(args.base_project),
                tests_origin=repo_relative(args.tests_dir),
                turn_limit=CODE_TURN_LIMIT,
                test_timeout_s=args.test_timeout,
                sandbox=args.sandbox)
            if args.sandbox == "docker":
                header["sandbox_image"] = args.sandbox_image
        if timed_out:
            lines = [ln for ln in lines if not is_outcome_line(ln)]
            outcome = {"outcome": "timeout",
                       "message": "no result after %s s" % args.timeout}
        elif lines and is_outcome_line(lines[-1]):
            outcome = lines.pop()
        else:
            outcome = {"outcome": "error",
                       "message": "caeagent ended (exit %s) without an "
                                  "outcome line: %s"
                                  % (exit_code, stderr.strip()[-300:])}
        if code and not timed_out:
            # The runner scores the project, not the model's claim.
            loop_outcome = outcome["outcome"]
            outcome["loop_outcome"] = loop_outcome
            if loop_outcome in ("answer", "turn_limit", "repeated_edit"):
                scored, facts = score_code_run(
                    task, kind, root, project, tests, args.data_dir,
                    args.test_timeout, box)
                outcome["outcome"] = scored
                outcome.update(facts)
            imports, tail_text = projecttest.project_imports(
                project, args.test_timeout, args.data_dir, box)
            outcome["project_imports"] = imports
            if not imports:
                outcome["project_imports_tail"] = tail_text
        outcome["wall_s"] = elapsed
        lines = [{"header": header}] + lines + [outcome]
        part.write_text("".join(json.dumps(ln) + "\n" for ln in lines),
                        encoding="utf-8")
        os.replace(part, final)
        return classify(lines), elapsed, run_cost(args.model, lines)
    finally:
        if tmp is not None:
            tmp.cleanup()


# --- main -------------------------------------------------------------------

def csv(value):
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prereg", required=True,
                    help="pre-registration entry id, e.g. R-01")
    ap.add_argument("--prereg-file", default=str(DEFAULT_PREREG))
    ap.add_argument("--run-id")
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS))
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing run directory")
    ap.add_argument("--tasks-file", default=str(DEFAULT_TASKS))
    ap.add_argument("--agent", choices=["loop", "graph"], default="loop",
                    help="loop = caeagent ask (default); graph = caeagent "
                         "graph")
    ap.add_argument("--type", default="search", help="task type filter")
    ap.add_argument("--tasks", help="comma-separated task ids (overrides "
                    "--type)")
    ap.add_argument("--tools", default="none,keyword,vector",
                    help="comma-separated: " + ", ".join(TOOLS))
    ap.add_argument("--thinking", default=None,
                    help="on, off or on,off (default on,off; cloud: on)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=None,
                    help="wall-clock seconds per run (default 600 for "
                    "search tasks, 1800 for code tasks)")
    ap.add_argument("--test-timeout", type=float,
                    default=DEFAULT_TEST_TIMEOUT,
                    help="code tasks: seconds allowed for one test run "
                    "(default %(default)s)")
    ap.add_argument("--base-project", default=str(DEFAULT_BASE_PROJECT),
                    help="code tasks: the project folder that is copied")
    ap.add_argument("--tests-dir", default=str(DEFAULT_TESTS),
                    help="code tasks: the behaviour tests folder that is "
                    "copied")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA),
                    help="code tasks: the bracket data folder "
                    "(BRACKET_DATA_DIR of the test runs)")
    ap.add_argument("--sandbox", choices=list(projecttest.SANDBOXES),
                    default="host", help="code tasks: run the tests on the "
                    "host (default) or in a docker container without network")
    ap.add_argument("--prompt-code", default=str(PROMPT_CODE),
                    help="system prompt for code tasks")
    ap.add_argument("--provider", choices=["local", "fake", "cloud"],
                    default="local")
    ap.add_argument("--model")
    ap.add_argument("--effort", default="medium",
                    help="reasoning effort of the cloud model")
    ap.add_argument("--temperature", type=float, default=None,
                    help="local model only")
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD,
                    help="stop once the summed cost of the logs reaches "
                    "this (default %.1f)" % DEFAULT_MAX_USD)
    ap.add_argument("--pilot", action="store_true",
                    help="run the first task once per tool into "
                    "<run-id>-pilot and print a cost estimate for the full "
                    "set")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--prompt-tools", default=str(PROMPT_TOOLS),
                    help="system prompt for the conditions with tools")
    ap.add_argument("--prompt-none", default=str(PROMPT_NONE),
                    help="system prompt for the condition without tools")
    ap.add_argument("--prompt-oracle", default=str(PROMPT_ORACLE),
                    help="system prompt for the oracle condition")
    ap.add_argument("--fake-script", help="script file, or a folder of "
                    "<task id>.json (default.json as fallback)")
    return ap


def check_code_setup(args, tasks):
    """Error text when the code tasks cannot be run as given, or None."""
    if "oracle" in args.tool_list:
        return ("tool oracle is for search tasks only; code tasks run with "
                "none, keyword, bm25 or vector")
    folders = [("--base-project", args.base_project),
               ("--tests-dir", args.tests_dir)]
    if args.provider != "fake":  # real runs need the bracket data
        folders.append(("--data-dir", args.data_dir))
    for name, folder in folders:
        if not Path(folder).is_dir():
            return "%s folder not found: %s" % (name, folder)
    for t in tasks:
        label = "task %s" % t["id"]
        if not isinstance(t.get("test"), str):
            return "%s has no 'test'" % label
        # check_tasks.py proves the task file; here only what the run needs:
        # a setup edit (defect task) must fit the project.
        setup = verify_tasks.edit_of(t, "setup")
        if setup is not None:
            target = Path(args.base_project) / str(setup.get("file", ""))
            old = setup.get("old")
            if (not isinstance(old, str) or not target.is_file()
                    or target.read_text(encoding="utf-8").count(old) != 1):
                return "%s: the setup text is not in its file exactly once"                     % label
    return None


def fail(message):
    print(message, file=sys.stderr)
    return 2


def sandbox_problem(args, run_dir):
    """Error text when a resumed code run folder holds runs of another
    sandbox or another image, or None."""
    for path in sorted(run_dir.glob("*.jsonl")):
        lines = read_lines(path)
        header = lines[0].get("header", {}) if lines else {}
        if not is_code_header(header):
            continue
        used = header.get("sandbox", "host")  # logs written before the option existed
        if used != args.sandbox:
            return ("%s holds runs with sandbox %s; --sandbox %s cannot "
                    "continue them (the choices are host and docker)"
                    % (run_dir, used, args.sandbox))
        if (args.sandbox == "docker"
                and header.get("sandbox_image") != args.sandbox_image):
            return ("%s holds runs with sandbox image %s; the docker image is "
                    "now %s: use another --run-id"
                    % (run_dir, header.get("sandbox_image"),
                       args.sandbox_image))
    return None


def check_cloud_options(args, thinkings):
    """Error text for options that do not fit the cloud model, or None."""
    if len(thinkings) != 1:
        return ("the cloud model runs one thinking setting: give "
                "--thinking on or --thinking off")
    if args.temperature is not None:
        return "no temperature is sent to the cloud model: drop --temperature"
    if args.model not in PRICES_USD_PER_MILLION:
        return ("no price for the cloud model %s: add it to "
                "PRICES_USD_PER_MILLION in eval/run_agent.py" % args.model)
    if not (os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return "no Anthropic API key: set ANTHROPIC_API_KEY"
    return None


def execute(args, todo, run_dir, header_base):
    """Run the cells; stop with EXIT_COST_CAP once the logged cost reaches
    the cap. Returns an exit code."""
    spent = logged_cost(run_dir)
    for i, (t, tool, thinking, repeat, final) in enumerate(todo, 1):
        if spent >= args.max_usd - CAP_EPSILON:
            print("cost cap reached: %.4f USD logged in %s, cap %.2f USD; "
                  "%d cells not run (--resume continues with a higher "
                  "--max-usd)" % (spent, run_dir, args.max_usd,
                                  len(todo) - i + 1), file=sys.stderr)
            return EXIT_COST_CAP
        outcome, secs, cost = run_one(args, t, tool, thinking, repeat,
                                      header_base, final)
        spent += cost or 0.0
        print("[%d/%d] %s %s think-%s r%d: %s (%.1f s)"
              % (i, len(todo), t["id"], tool, thinking, repeat, outcome,
                 secs), flush=True)
    if args.model in PRICES_USD_PER_MILLION:
        print("logged cost of %s: %.4f USD (cap %.2f USD)"
              % (run_dir, spent, args.max_usd))
    return 0


def print_estimate(args, run_dir, pilot_cells, runs_per_tool):
    """Estimate for the full set from the pilot logs; prints it and writes
    estimate.json. Returns the total in USD, or None without a price."""
    per_tool = {}
    for _task, tool, _thinking, _repeat, final in pilot_cells:
        lines = read_lines(final)
        cost = run_cost(args.model, lines) if lines else None
        if cost is None:
            continue
        per_tool[tool] = {"cost_per_run_usd": cost, "runs": runs_per_tool,
                          "estimate_usd": cost * runs_per_tool}
    print("pilot: task %s, 1 run per tool; the full set has %d runs per tool"
          % (pilot_cells[0][0]["id"], runs_per_tool))
    if not per_tool:
        print("no price for model %s: no estimate" % args.model)
        return None
    total = sum(v["estimate_usd"] for v in per_tool.values())
    for tool, v in per_tool.items():
        print("  %s: %.4f USD per run x %d runs = %.4f USD"
              % (tool, v["cost_per_run_usd"], v["runs"], v["estimate_usd"]))
    print("estimate: %.4f USD" % total)
    if total > args.max_usd:
        print("WARNING: the estimate exceeds the cap of %.2f USD "
              "(--max-usd): the run would stop at the cap" % args.max_usd)
    (run_dir / "estimate.json").write_text(json.dumps({
        "model": args.model, "total_usd": total, "per_tool": per_tool,
        "max_usd": args.max_usd}, indent=2) + "\n", encoding="utf-8")
    return total


def corpus_facts(corpus):
    """Corpus identity for the run-log header: the corpus signature
    (docsearch.signature) and the pinned examples commit of the manifest."""
    root = Path(corpus).resolve()
    commit = None
    try:
        manifest = json.loads((root / "manifest.json")
                              .read_text(encoding="utf-8"))
        commit = manifest["vtk-examples-python"]["commit"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"corpus_signature": docsearch.signature(
        root, docsearch._corpus_files(root)), "examples_commit": commit}


def vector_facts(variant=vectorstore.AGENT_VARIANT):
    """Header facts of the vector store the agent searches: the identity of
    the embedding model and of the store, read from the store metadata
    (no model call). Both are None when there is no store."""
    path = (vectorstore.store_dir(vectorstore.agent_embedder(), variant)
            / vectorstore.META_FILE)
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"embedding_model": None, "vector_store": None}
    keep = ("embedder", "store", "signature", "params", "vectors")
    store = {k: meta.get(k) for k in keep}
    store["variant"] = variant
    return {"embedding_model": meta.get("embedder_id"),
            "vector_store": store}


def main(argv=None):
    args = build_parser().parse_args(argv)
    problem = check_prereg(args.prereg_file, args.prereg)
    if problem:
        return fail(problem)
    args.model = args.model or providers.DEFAULT_MODELS[args.provider]
    args.tool_list = csv(args.tools)
    thinkings = csv(args.thinking if args.thinking is not None
                    else ("on" if args.provider == "cloud" else "on,off"))
    if (not args.tool_list or not set(args.tool_list) <= set(TOOLS)
            or not thinkings or not set(thinkings) <= {"on", "off"}
            or args.repeats < 1):
        return fail("bad --tools, --thinking or --repeats")
    if args.provider == "cloud":
        problem = check_cloud_options(args, thinkings)
        if problem:
            return fail(problem)
    try:
        with open(args.tasks_file, "rb") as f:
            tasks = tomllib.load(f)["task"]
    except (OSError, tomllib.TOMLDecodeError, KeyError) as e:
        return fail("cannot read the task file: %s" % e)
    if args.tasks:
        wanted = csv(args.tasks)
        unknown = set(wanted) - {t["id"] for t in tasks}
        if unknown:
            return fail("unknown task ids: " + ", ".join(sorted(unknown)))
        tasks = [t for t in tasks if t["id"] in wanted]
        tasks.sort(key=lambda t: wanted.index(t["id"]))
    else:
        tasks = [t for t in tasks if t.get("type") == args.type]
    if not tasks:
        return fail("no tasks selected")
    kinds = {t.get("type") for t in tasks}
    if len(kinds) > 1:
        return fail("the selected tasks have more than one type (%s): run "
                    "one type at a time" % ", ".join(sorted(map(str, kinds))))
    code = kinds == {"code"}
    if args.timeout is None:
        args.timeout = DEFAULT_TIMEOUT["code" if code else "search"]
    if code:
        problem = check_code_setup(args, tasks)
        if problem:
            return fail(problem)
    for task in tasks[:1]:
        for tool in sorted(set(args.tool_list)):
            f = prompt_file(args, tool, task)
            if not f.is_file():
                return fail("system prompt file not found: %s" % f)
    if not Path(args.corpus).is_dir():
        return fail("corpus folder not found: %s" % args.corpus)
    args.oracle_questions = {}
    if "oracle" in args.tool_list:
        args.oracle_questions, problems = oracle_messages(tasks, args.corpus)
        if problems:
            return fail("tool oracle cannot be set up:\n  "
                        + "\n  ".join(problems))

    run_id = args.run_id or "%s-%s" % (
        args.prereg, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    runs_per_tool = len(tasks) * len(thinkings) * args.repeats
    if args.pilot:
        run_id += "-pilot"
    run_dir = Path(args.runs_dir) / run_id
    if run_dir.exists() and not args.resume:
        return fail("run directory %s exists; use --resume to continue it, "
                    "or another --run-id" % run_dir)
    args.sandbox_image = None
    if code:
        if args.sandbox == "docker":
            try:  # one image id for the whole run
                args.sandbox_image = projecttest.image_id()
            except projecttest.SandboxError as e:
                print(e, file=sys.stderr)
                return projecttest.EXIT_SANDBOX
        problem = sandbox_problem(args, run_dir)
        if problem:
            return fail(problem)

    digest = version = None
    if args.provider == "local":
        try:
            digest, version = ollama_facts(args.model)
        except Exception as e:
            return fail("Ollama is not usable: %s: %s"
                        % (type(e).__name__, e))
    commit, dirty = git_state()
    header_base = {"run_id": run_id, "prereg": args.prereg,
                   "git_commit": commit, "git_dirty": dirty,
                   "provider": args.provider,
                   "model": args.model, "model_digest": digest,
                   "ollama_version": version,
                   "vtk_version": vtk_version(args.corpus),
                   "temperature": args.temperature,
                   "argv": (list(sys.argv) if argv is None
                            else ["run_agent.py", *argv]),
                   **corpus_facts(args.corpus)}
    price = PRICES_USD_PER_MILLION.get(args.model)
    if price:
        header_base["price_usd_per_million"] = list(price)
    if args.provider == "cloud":
        header_base["effort"] = args.effort
        header_base["thinking_type"] = ("adaptive" if thinkings == ["on"]
                                        else "disabled")

    if args.pilot:  # one run per tool: first task, first thinking, repeat 1
        cells = [(tasks[0], tool, thinkings[0], 1) for tool in args.tool_list]
    else:
        cells = [(t, tool, thinking, repeat)
                 for repeat in range(1, args.repeats + 1)
                 for thinking in thinkings for t in tasks
                 for tool in args.tool_list]
    run_dir.mkdir(parents=True, exist_ok=True)
    todo, all_cells = [], []
    for t, tool, thinking, repeat in cells:
        final = run_dir / cell_name(t["id"], tool, thinking, repeat)
        all_cells.append((t, tool, thinking, repeat, final))
        if final.is_file() and finished(read_lines(final)):
            continue  # a finished log is never overwritten
        todo.append((t, tool, thinking, repeat, final))
    print("%d cells, %d to run" % (len(cells), len(todo)))
    if todo:
        try:
            warm_up(args, run_dir)
        except Exception as e:
            return fail("warm-up failed: %s: %s" % (type(e).__name__, e))
    try:
        code = execute(args, todo, run_dir, header_base)
    except projecttest.SandboxError as e:
        print("stopped: %s\nThe cell is not finished; --resume runs it again "
              "once docker works." % e, file=sys.stderr)
        return projecttest.EXIT_SANDBOX
    if args.pilot and code == 0:
        print_estimate(args, run_dir, all_cells, runs_per_tool)
    print("done: " + str(run_dir))
    return code


if __name__ == "__main__":
    sys.exit(main())
