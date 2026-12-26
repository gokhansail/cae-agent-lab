"""Tests for the measurement runner and report.

They check outside behaviour only: the commands
`python eval/run_agent.py` and `python eval/report_runs.py`, their exit codes,
the run-log files they write and the report they print. The runner is run
with the fake provider and a keyword search over a small fixture corpus; no
network, no Ollama.

What the tests rely on:

Runner options: --prereg R-01, --prereg-file F, --tasks-file F, --provider
fake, --fake-script FILE-OR-DIR (a directory holds <task id>.json, or
default.json), --corpus DIR, --runs-dir DIR, --run-id ID, --tools a,b,
--thinking on,off, --repeats N, --timeout SECONDS (a float), --type search,
--tasks id,id, --resume. One log per cell, named
<task>__<tool>__think-<on|off>__r<repeat>.jsonl, in <runs-dir>/<run-id>/.

Log: line 1 is {"header": {run_id, prereg, git_commit, git_dirty, model,
model_digest, ollama_version, vtk_version, tool, thinking, repeat, seed,
temperature, task}}; then the caeagent turn lines; the last line is the
outcome line (no "turn" key). The runner may add "wall_s" to it. Tool
"none" runs with `--search none`. The run directory also holds warmup.json
with {"model", "time_s", "load_duration_ns"}.

Report: `report_runs.py RUN_DIR --tasks-file F [--json]`. JSON shape:
{"total": {"<tool>/<thinking>": cell}, "per_task": {task: {"<tool>/<thinking>":
cell}}, "sign_tests": [{"thinking", "a", "b", "wins_a", "wins_b", "p",
"shown"}], "unfinished": int}; cell = {"n", "correct", "wilson": [lo, hi],
"grounded", "outcomes": {kind: count}, "mean_input_tokens",
"mean_output_tokens", "mean_tool_calls", "mean_time_s"}.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "eval" / "run_agent.py"
REPORT = ROOT / "eval" / "report_runs.py"
FIXTURE_CORPUS = Path(__file__).resolve().parent / "fixtures" / "caeagent" \
    / "corpus"

TASKS = """
[[task]]
id = "search-a"
type = "search"
prompt = "Which class makes a sphere?"
difficulty = "easy"
expected_classes = ["vtkSphereSource"]

[[task]]
id = "search-b"
type = "search"
prompt = "Which class makes a cone?"
difficulty = "easy"
expected_classes = ["vtkConeSource", "vtkCylinderSource"]

[[task]]
id = "code-x"
type = "code"
prompt = "Fix the thing."
difficulty = "easy"
expected_classes = ["vtkIntArray"]
test = "x"
"""

PREREG = """# Pre-registrations

## R-01 — Approved entry
- **Status:** approved 2026-11-11
- **Question:** q

## R-02 — Draft entry
- **Status:** draft
"""


def turn(stop_reason, calls=None, text="", tin=100, tout=10):
    return {"tool_calls": calls or [], "text": text,
            "stop_reason": stop_reason, "input_tokens": tin,
            "output_tokens": tout}


def search_call(query="sphere"):
    return {"name": "search_docs", "arguments": {"query": query}}


def script(turns):
    return json.dumps({"turns": turns})


class Env(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.tmp = Path(self._t.name)
        self.tasks = self.tmp / "tasks.toml"
        self.tasks.write_text(TASKS, encoding="utf-8")
        self.prereg = self.tmp / "PREREG.md"
        self.prereg.write_text(PREREG, encoding="utf-8")
        self.corpus = self.tmp / "corpus"
        shutil.copytree(FIXTURE_CORPUS, self.corpus)
        (self.corpus / "manifest.json").write_text(json.dumps({
            "vtk-class-reference": {
                "source": "https://example.invalid/vtkDocHtml-9.7.1.tar.gz"}
        }), encoding="utf-8")
        self.scripts = self.tmp / "scripts"
        self.scripts.mkdir()
        self.write_script("default", [turn("end_turn", text="vtkSphereSource")])
        self.runs = self.tmp / "runs"
        self.env = dict(os.environ)
        self.env["CAEAGENT_INDEX_DIR"] = str(self.tmp / "index")

    def write_script(self, name, turns):
        (self.scripts / (name + ".json")).write_text(script(turns),
                                                     encoding="utf-8")

    def runner(self, *extra, run_id="run-a", prereg="R-01", tools="none,keyword",
               thinking="off", repeats="1", timeout="120", prereg_file=None):
        cmd = [sys.executable, str(RUNNER), "--prereg", prereg,
               "--prereg-file", str(prereg_file or self.prereg),
               "--tasks-file", str(self.tasks), "--provider", "fake",
               "--fake-script", str(self.scripts), "--corpus",
               str(self.corpus), "--runs-dir", str(self.runs),
               "--run-id", run_id, "--tools", tools, "--thinking", thinking,
               "--repeats", repeats, "--timeout", timeout, *extra]
        self.proc = subprocess.run(cmd, cwd=str(ROOT), env=self.env,
                                   capture_output=True, text=True,
                                   timeout=600)
        return self.proc

    def run_dir(self, run_id="run-a"):
        return self.runs / run_id

    def logs(self, run_id="run-a"):
        return sorted(self.run_dir(run_id).glob("*.jsonl"))

    @staticmethod
    def read(path):
        return [json.loads(ln) for ln in
                Path(path).read_text(encoding="utf-8").splitlines()
                if ln.strip()]

    def report(self, run_dir=None, *extra):
        cmd = [sys.executable, str(REPORT), str(run_dir or self.run_dir()),
               "--tasks-file", str(self.tasks), *extra]
        self.rproc = subprocess.run(cmd, cwd=str(ROOT), env=self.env,
                                    capture_output=True, text=True,
                                    timeout=120)
        return self.rproc

    def report_json(self, run_dir=None):
        proc = self.report(run_dir, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)


class PreregistrationTests(Env):
    def test_refused_when_entry_is_missing(self):
        proc = self.runner(prereg="R-09")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("R-09", proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_refused_when_entry_is_draft(self):
        proc = self.runner(prereg="R-02")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("approved", proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_refused_when_prereg_file_is_missing(self):
        proc = self.runner(prereg_file=self.tmp / "nope.md")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_approved_entry_runs(self):
        proc = self.runner(tools="none", **{})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self.logs())


class SmokeRun(Env):
    """Runs of 2 search tasks x tools x thinking x repeats. The code task is
    left out by the default filter (--type search)."""

    def setUp(self):
        super().setUp()
        self.write_script("search-a", [
            turn("tool_use", [search_call("sphere")], tin=300, tout=20),
            turn("end_turn", text="Use vtkSphereSource.", tin=400, tout=30)])
        self.write_script("search-b", [
            turn("end_turn", text="vtkSphereSource, not a cone.")])

    def test_one_log_per_cell_and_only_search_tasks(self):
        proc = self.runner(thinking="off,on")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        names = [p.name for p in self.logs()]
        self.assertEqual(len(names), 8, names)
        self.assertEqual(len(set(names)), 8)
        self.assertFalse([n for n in names if "code-x" in n])
        self.assertIn("search-a__keyword__think-on__r1.jsonl", names)

    def test_header_fields(self):
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                             capture_output=True, text=True).stdout.strip()
        self.runner(thinking="off,on", repeats="2", tools="keyword")
        for path in self.logs():
            first = self.read(path)[0]
            self.assertEqual(list(first), ["header"])
            h = first["header"]
            self.assertEqual(h["run_id"], "run-a")
            self.assertEqual(h["prereg"], "R-01")
            self.assertEqual(h["git_commit"], git)
            self.assertIsInstance(h["git_dirty"], bool)
            self.assertEqual(h["model"], "fake")
            self.assertIsNone(h["model_digest"])
            self.assertIsNone(h["ollama_version"])
            self.assertEqual(h["vtk_version"], "9.7.1")
            self.assertEqual(h["tool"], "keyword")
            self.assertIn(h["thinking"], ("on", "off"))
            self.assertIn(h["repeat"], (1, 2))
            self.assertEqual(h["seed"], h["repeat"])
            self.assertIsNone(h["temperature"])
            self.assertIn(h["task"], ("search-a", "search-b"))
            self.assertTrue(path.name.startswith(h["task"] + "__keyword__"))

    def test_header_holds_the_command_line_and_the_corpus_identity(self):
        (self.corpus / "manifest.json").write_text(json.dumps({
            "vtk-class-reference": {
                "source": "https://example.invalid/vtkDocHtml-9.7.1.tar.gz"},
            "vtk-examples-python": {"commit": "d4fb4767dcd6"}
        }), encoding="utf-8")
        self.runner(tools="none")
        h = self.read(self.logs()[0])[0]["header"]
        self.assertIn("--prereg", h["argv"])
        self.assertIn("R-01", h["argv"])
        self.assertIn("--run-id", h["argv"])
        self.assertRegex(h["corpus_signature"], r"^\d+:[0-9a-f]{64}$")
        self.assertEqual(h["examples_commit"], "d4fb4767dcd6")
        self.assertNotIn("vector_store", h)

    def test_header_examples_commit_is_null_without_a_manifest_entry(self):
        self.runner(tools="none")
        h = self.read(self.logs()[0])[0]["header"]
        self.assertIsNone(h["examples_commit"])

    def test_vector_run_header_holds_the_model_digest_and_store_identity(self):
        env = dict(self.env, CAEAGENT_EMBEDDER="hash",
                   CAEAGENT_VECTOR_DIR=str(self.tmp / "vectors"),
                   CAEAGENT_HASH_DIGEST="digest-of-the-hash-model")
        built = subprocess.run(
            [sys.executable, str(ROOT / "eval" / "build_vectors.py"),
             "--embedder", "hash", "--variant", "card", "--corpus",
             str(self.corpus), "--store", "json"], cwd=str(ROOT), env=env,
            capture_output=True, text=True, timeout=600)
        self.assertEqual(built.returncode, 0, built.stderr)
        self.env = env
        proc = self.runner(tools="vector")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        h = self.read(self.logs()[0])[0]["header"]
        self.assertEqual(h["embedding_model"]["digest"],
                         "digest-of-the-hash-model")
        store = h["vector_store"]
        self.assertEqual(store["signature"], h["corpus_signature"])
        self.assertEqual(store["variant"], "card")
        self.assertEqual(store["store"], "json")
        self.assertGreater(store["vectors"], 0)
        self.assertIn("unit_code", store["params"])

    def test_vector_run_without_a_store_logs_null(self):
        self.env = dict(self.env, CAEAGENT_EMBEDDER="hash",
                        CAEAGENT_VECTOR_DIR=str(self.tmp / "none-here"))
        self.runner(tools="vector")
        h = self.read(self.logs()[0])[0]["header"]
        self.assertIsNone(h["vector_store"])
        self.assertIsNone(h["embedding_model"])

    def test_turn_lines_log_the_model_id_the_api_returned(self):
        self.write_script("search-a", [
            {**turn("end_turn", text="vtkSphereSource"),
             "response_model": "fake-2026-12-01"}])
        self.runner(tools="none", thinking="off")
        lines = self.read(self.dir_log("search-a", "none"))
        turns = [ln for ln in lines if "turn" in ln]
        self.assertEqual(turns[0]["response_model"], "fake-2026-12-01")
        self.assertEqual(turns[0]["model"], "fake")
        # A turn without a returned id has no such key or a null value.
        other = self.read(self.dir_log("search-b", "none"))
        self.assertIsNone([ln for ln in other if "turn" in ln][0]
                          .get("response_model"))

    def dir_log(self, task, tool, think="off", repeat=1):
        return self.run_dir() / ("%s__%s__think-%s__r%d.jsonl"
                                 % (task, tool, think, repeat))

    def test_header_temperature_is_recorded_when_given(self):
        self.runner("--temperature", "0.3", tools="none")
        h = self.read(self.logs()[0])[0]["header"]
        self.assertEqual(h["temperature"], 0.3)
        turn_line = self.read(self.logs()[0])[1]
        self.assertEqual(turn_line["temperature"], 0.3)
        self.assertEqual(turn_line["seed"], h["seed"])

    def test_tool_none_gets_no_tools(self):
        self.runner(tools="none,keyword")
        none_log = self.read(self.run_dir() / "search-a__none__think-off__r1"
                             ".jsonl")
        kw_log = self.read(self.run_dir() / "search-a__keyword__think-off__r1"
                           ".jsonl")
        for line in none_log[1:-1]:
            self.assertEqual(line["tools"], [])
        self.assertEqual(sorted(kw_log[1]["tools"]),
                         ["read_file", "search_docs"])

    def test_last_line_is_the_outcome(self):
        self.runner(tools="keyword")
        lines = self.read(self.run_dir() / "search-a__keyword__think-off__r1"
                          ".jsonl")
        self.assertEqual(lines[-1]["outcome"], "answer")
        self.assertNotIn("turn", lines[-1])
        self.assertEqual(len([ln for ln in lines if "turn" in ln]), 2)

    def test_warmup_file(self):
        self.runner(tools="none")
        w = json.loads((self.run_dir() / "warmup.json")
                       .read_text(encoding="utf-8"))
        self.assertEqual(w["model"], "fake")
        self.assertIn("time_s", w)
        self.assertIsNone(w["load_duration_ns"])

    def test_end_to_end_report(self):
        self.runner(tools="none,keyword", thinking="off,on")
        data = self.report_json()
        cell = data["total"]["keyword/off"]
        self.assertEqual(cell["n"], 2)
        # search-a answers vtkSphereSource (expected); search-b answers it
        # too, which is not an expected class of search-b.
        self.assertEqual(cell["correct"], 1)
        self.assertEqual(cell["grounded"], 1)
        self.assertEqual(data["total"]["none/off"]["grounded"], 0)
        self.assertEqual(data["total"]["none/on"]["n"], 2)
        self.assertEqual(data["per_task"]["search-a"]["keyword/off"]
                         ["correct"], 1)
        self.assertEqual(data["per_task"]["search-b"]["keyword/off"]
                         ["correct"], 0)
        self.assertEqual(cell["mean_tool_calls"], 0.5)
        self.assertEqual(cell["mean_input_tokens"], (700 + 100) / 2)
        self.assertEqual(cell["mean_output_tokens"], (50 + 10) / 2)
        self.assertEqual(data["unfinished"], 0)

    def test_task_filter(self):
        self.runner("--tasks", "search-b", tools="none")
        self.assertEqual([p.name for p in self.logs()],
                         ["search-b__none__think-off__r1.jsonl"])

    def test_type_filter(self):
        proc = self.runner("--type", "code", tools="none")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([p.name for p in self.logs()],
                         ["code-x__none__think-off__r1.jsonl"])


class OverwriteAndResumeTests(Env):
    def test_existing_run_directory_is_refused(self):
        self.runner("--tasks", "search-a", tools="none")
        before = {p.name: p.read_bytes() for p in self.logs()}
        proc = self.runner("--tasks", "search-a", tools="none")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--resume", proc.stderr)
        after = {p.name: p.read_bytes() for p in self.logs()}
        self.assertEqual(before, after)

    def test_resume_runs_only_missing_and_unfinished_cells(self):
        self.runner("--tasks", "search-a", tools="none", repeats="3")
        logs = {p.name: p for p in self.logs()}
        self.assertEqual(len(logs), 3)
        log_done = logs["search-a__none__think-off__r1.jsonl"]
        log_cut = logs["search-a__none__think-off__r2.jsonl"]
        log_lost = logs["search-a__none__think-off__r3.jsonl"]
        # repeat 1 stays finished; repeat 2 is cut off (no outcome line); repeat 3 is lost.
        keep_bytes, keep_mtime = log_done.read_bytes(), log_done.stat().st_mtime_ns
        lines = log_cut.read_text(encoding="utf-8").splitlines()
        log_cut.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        log_lost.unlink()
        proc = self.runner("--tasks", "search-a", "--resume", tools="none",
                           repeats="3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(log_done.read_bytes(), keep_bytes)
        self.assertEqual(log_done.stat().st_mtime_ns, keep_mtime)
        self.assertIn("outcome", self.read(log_cut)[-1])
        self.assertIn("outcome", self.read(log_lost)[-1])
        self.assertEqual(len(self.logs()), 3)

    def test_resume_without_a_prior_run_is_fine(self):
        proc = self.runner("--tasks", "search-a", "--resume", tools="none")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.logs()), 1)

    def test_resume_still_needs_an_approved_entry(self):
        self.runner("--tasks", "search-a", tools="none")
        proc = self.runner("--tasks", "search-a", "--resume", tools="none",
                           prereg="R-02")
        self.assertEqual(proc.returncode, 2, proc.stderr)


class OutcomeTests(Env):
    def one(self, turns, *extra, timeout="120"):
        self.write_script("search-a", turns)
        proc = self.runner("--tasks", "search-a", *extra, tools="none",
                           timeout=timeout)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return self.read(self.logs()[0])

    def outcomes(self):
        cell = self.report_json()["total"]["none/off"]
        return {k: v for k, v in cell["outcomes"].items() if v}

    def test_answer(self):
        self.one([turn("end_turn", text="vtkSphereSource")])
        self.assertEqual(self.outcomes(), {"answer": 1})

    def test_max_tokens(self):
        self.one([turn("max_tokens", text="cut")])
        self.assertEqual(self.outcomes(), {"max_tokens": 1})

    def test_error(self):
        self.one([])  # the fake script has no turn: the provider fails
        self.assertEqual(self.outcomes(), {"error": 1})

    def test_timeout(self):
        # No process can start within a microsecond, however fast the machine.
        lines = self.one([turn("end_turn", text="vtkSphereSource")],
                         timeout="0.000001")
        self.assertEqual(lines[-1]["outcome"], "timeout")
        self.assertEqual(self.outcomes(), {"timeout": 1})

    def test_context_full_at_the_limit(self):
        self.one([turn("end_turn", text="vtkSphereSource", tin=8000,
                       tout=192)])
        self.assertEqual(self.outcomes(), {"context_full": 1})

    def test_just_below_the_limit_is_an_answer(self):
        self.one([turn("end_turn", text="vtkSphereSource", tin=8000,
                       tout=191)])
        self.assertEqual(self.outcomes(), {"answer": 1})

    def test_context_full_in_an_earlier_turn(self):
        self.one([turn("tool_use", [search_call()], tin=8192, tout=0),
                  turn("end_turn", text="vtkSphereSource", tin=100)])
        self.assertEqual(self.outcomes(), {"context_full": 1})

    def test_too_slow_is_reserved_and_zero(self):
        self.one([turn("end_turn", text="vtkSphereSource")])
        cell = self.report_json()["total"]["none/off"]
        self.assertEqual(cell["outcomes"]["too_slow"], 0)


# --- report on hand-written logs -------------------------------------------

def hand_log(path, task, tool, thinking, repeat, answer=None, results=(),
             tins=(100,), touts=(10,), outcome="answer", wall=None,
             read_results=()):
    """Write a finished run log by hand. `results` are search_docs result
    texts, `read_results` read_file result texts (turn 1)."""
    lines = [{"header": {"run_id": "h", "prereg": "R-01", "git_commit": "x",
                         "git_dirty": False, "model": "m",
                         "model_digest": None, "ollama_version": None,
                         "vtk_version": "9.7.1", "tool": tool,
                         "thinking": thinking, "repeat": repeat,
                         "seed": repeat, "temperature": None, "task": task}}]
    calls = [{"name": "search_docs", "arguments": {"query": "q"},
              "result": r} for r in results]
    calls += [{"name": "read_file", "arguments": {"path": "p"}, "result": r}
              for r in read_results]
    for i, (tin, tout) in enumerate(zip(tins, touts), 1):
        last = i == len(tins)
        lines.append({"turn": i,
                      "stop_reason": "end_turn" if last else "tool_use",
                      "input_tokens": tin, "output_tokens": tout,
                      "thinking": thinking, "model": "m", "search": tool,
                      "tools": [], "seed": repeat, "temperature": None,
                      "duration_s": 1.0,
                      "tool_calls": calls if i == 1 else [],
                      "text": answer or "" if last else ""})
    final = {"outcome": outcome}
    if outcome == "answer":
        final["answer"] = answer or ""
    if wall is not None:
        final["wall_s"] = wall
    lines.append(final)
    Path(path).write_text("\n".join(json.dumps(x) for x in lines) + "\n",
                          encoding="utf-8")


class ReportCase(Env):
    def setUp(self):
        super().setUp()
        self.rd = self.tmp / "hand"
        self.rd.mkdir()
        self.n = 0

    def add(self, task, tool, thinking, repeat, **kw):
        name = "%s__%s__think-%s__r%d.jsonl" % (task, tool, thinking, repeat)
        hand_log(self.rd / name, task, tool, thinking, repeat, **kw)

    def cell(self, key="keyword/off", task=None):
        data = self.report_json(self.rd)
        if task:
            return data["per_task"][task][key]
        return data["total"][key]


class ScoringTests(ReportCase):
    def correct(self, answer, task="search-b", outcome="answer"):
        self.add(task, "keyword", "off", 1, answer=answer, outcome=outcome)
        return self.cell(task=task)["correct"]

    def test_first_class_wins(self):
        self.assertEqual(self.correct("vtkConeSource then vtkSphereSource"), 1)

    def test_first_class_wrong_even_if_later_one_is_right(self):
        self.assertEqual(self.correct("Try vtkSphereSource or vtkConeSource"),
                         0)

    def test_alternative_expected_class_counts(self):
        self.assertEqual(self.correct("**vtkCylinderSource**."), 1)

    def test_no_class_is_wrong(self):
        self.assertEqual(self.correct("I do not know."), 0)

    def test_lowercase_or_partial_name_is_no_class(self):
        self.assertEqual(self.correct("use vtkconesource or vtk"), 0)

    def test_longer_class_name_is_not_the_expected_one(self):
        self.assertEqual(self.correct("vtkConeSourceExtended"), 0)

    def test_class_name_with_a_digit_after_vtk_is_read(self):
        self.add("search-b", "keyword", "off", 1,
                 answer="Use vtk3DLinearGridPlaneCutter.", outcome="answer")
        data = self.report_json(self.rd)
        self.assertEqual(
            data["per_task"]["search-b"]["keyword/off"]["correct"], 0)
        # The same name as the expected class counts as correct.
        self.tasks.write_text(self.tasks.read_text(encoding="utf-8").replace(
            'expected_classes = ["vtkConeSource", "vtkCylinderSource"]',
            'expected_classes = ["vtk3DLinearGridPlaneCutter"]'),
            encoding="utf-8")
        data = self.report_json(self.rd)
        self.assertEqual(
            data["per_task"]["search-b"]["keyword/off"]["correct"], 1)

    def test_first_name_is_scored_when_it_has_a_digit(self):
        # "not vtk3D..., use vtkConeSource": the first name is the digit one.
        self.assertEqual(self.correct(
            "not vtk3DLinearGridPlaneCutter, use vtkConeSource"), 0)

    def test_digit_name_after_a_plain_name_does_not_win(self):
        self.assertEqual(self.correct(
            "vtkConeSource, not vtk3DLinearGridPlaneCutter"), 1)

    def test_vtkmodules_and_digits_alone_are_no_class(self):
        self.assertEqual(self.correct("import vtkmodules, vtk9 and vtk3d"), 0)

    def test_a_run_without_an_answer_is_wrong(self):
        self.assertEqual(self.correct("vtkConeSource", outcome="max_tokens"),
                         0)


class GroundedTests(ReportCase):
    def grounded(self, **kw):
        self.add("search-a", "keyword", "off", 1, answer="x", **kw)
        return self.cell(task="search-a")["grounded"]

    def test_expected_class_in_a_search_result(self):
        self.assertEqual(self.grounded(results=[
            "p.html (class vtkSphereSource): makes a sphere"]), 1)

    def test_other_class_only(self):
        self.assertEqual(self.grounded(results=[
            "p.html (class vtkConeSource): makes a cone"]), 0)

    def test_longer_name_does_not_count(self):
        self.assertEqual(self.grounded(results=[
            "p.html (class vtkSphereSourceBig): x"]), 0)

    def test_read_file_result_does_not_count(self):
        self.assertEqual(self.grounded(read_results=["vtkSphereSource"]), 0)

    def test_any_of_several_searches(self):
        self.assertEqual(self.grounded(results=[
            "nothing", "a (class vtkSphereSource): b"],
            tins=(100, 100), touts=(1, 1)), 1)

    def test_not_scored_as_grounded_when_correct_but_not_found(self):
        self.add("search-a", "none", "off", 1, answer="vtkSphereSource")
        cell = self.cell("none/off", "search-a")
        self.assertEqual((cell["correct"], cell["grounded"]), (1, 0))


class StatsTests(ReportCase):
    def test_wilson_interval(self):
        for r in range(1, 11):
            self.add("search-a", "keyword", "off", r,
                     answer="vtkSphereSource" if r <= 9 else "vtkConeSource")
        c = self.cell()
        self.assertEqual((c["n"], c["correct"]), (10, 9))
        self.assertAlmostEqual(c["wilson"][0], 0.5958, places=3)
        self.assertAlmostEqual(c["wilson"][1], 0.9821, places=3)

    def test_wilson_interval_of_zero(self):
        for r in range(1, 11):
            self.add("search-a", "keyword", "off", r, answer="vtkConeSource")
        lo, hi = self.cell()["wilson"]
        self.assertAlmostEqual(lo, 0.0, places=6)
        self.assertAlmostEqual(hi, 0.2775, places=3)

    def test_means_and_outcome_counts(self):
        self.add("search-a", "keyword", "off", 1, answer="vtkSphereSource",
                 tins=(100, 300), touts=(10, 30), wall=10.0,
                 results=["x"])
        self.add("search-a", "keyword", "off", 2, answer="vtkSphereSource",
                 tins=(200,), touts=(20,), wall=20.0)
        self.add("search-b", "keyword", "off", 1, outcome="timeout",
                 tins=(5,), touts=(1,), wall=600.0)
        c = self.cell()
        self.assertEqual(c["n"], 3)
        self.assertEqual(c["outcomes"]["answer"], 2)
        self.assertEqual(c["outcomes"]["timeout"], 1)
        self.assertAlmostEqual(c["mean_input_tokens"], (400 + 200 + 5) / 3)
        self.assertAlmostEqual(c["mean_output_tokens"], (40 + 20 + 1) / 3)
        self.assertAlmostEqual(c["mean_tool_calls"], 1 / 3)
        self.assertAlmostEqual(c["mean_time_s"], (10 + 20 + 600) / 3)

    def test_unfinished_logs_are_left_out_and_counted(self):
        self.add("search-a", "keyword", "off", 1, answer="vtkSphereSource")
        path = self.rd / "search-a__keyword__think-off__r2.jsonl"
        path.write_text(json.dumps({"header": {
            "task": "search-a", "tool": "keyword", "thinking": "off",
            "repeat": 2}}) + "\n", encoding="utf-8")
        data = self.report_json(self.rd)
        self.assertEqual(data["total"]["keyword/off"]["n"], 1)
        self.assertEqual(data["unfinished"], 1)

    def test_markdown_is_the_default_output(self):
        self.add("search-a", "keyword", "off", 1, answer="vtkSphereSource")
        proc = self.report(self.rd)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("|", proc.stdout)
        self.assertIn("search-a", proc.stdout)
        self.assertIn("keyword", proc.stdout)


class SignTestTests(ReportCase):
    TASKS7 = ["s%d" % i for i in range(7)]

    def setUp(self):
        super().setUp()
        self.tasks.write_text("".join(
            '[[task]]\nid = "%s"\ntype = "search"\nprompt = "p"\n'
            'difficulty = "easy"\nexpected_classes = ["vtkTarget"]\n\n' % t
            for t in self.TASKS7), encoding="utf-8")

    def fill(self, a_only, b_only, both=0, neither=0, thinking="off"):
        """Pairs (task, repeat) over 7 tasks x repeats; keyword is A,
        vector is B."""
        pairs = ([(1, 0)] * a_only + [(0, 1)] * b_only + [(1, 1)] * both
                 + [(0, 0)] * neither)
        for i, (a, b) in enumerate(pairs):
            task, rep = self.TASKS7[i % 7], i // 7 + 1
            for tool, ok in (("keyword", a), ("vector", b)):
                self.add(task, tool, thinking, rep,
                         answer="vtkTarget" if ok else "vtkOther")

    def sign(self, thinking="off", a="keyword", b="vector"):
        data = self.report_json(self.rd)
        for s in data["sign_tests"]:
            if (s["thinking"], s["a"], s["b"]) == (thinking, a, b):
                return s
        self.fail("no sign test for %s %s %s: %r" % (thinking, a, b,
                                                     data["sign_tests"]))

    def test_seven_to_one_is_not_shown(self):
        self.fill(7, 1, both=3, neither=3)
        s = self.sign()
        self.assertEqual((s["wins_a"], s["wins_b"]), (7, 1))
        self.assertAlmostEqual(s["p"], 0.0703125, places=6)
        self.assertFalse(s["shown"])

    def test_six_to_zero_is_shown(self):
        self.fill(6, 0, both=4, neither=4)
        s = self.sign()
        self.assertAlmostEqual(s["p"], 0.03125, places=6)
        self.assertTrue(s["shown"])

    def test_five_to_zero_is_not_shown(self):
        self.fill(5, 0, both=5)
        s = self.sign()
        self.assertAlmostEqual(s["p"], 0.0625, places=6)
        self.assertFalse(s["shown"])

    def test_no_differing_pairs(self):
        self.fill(0, 0, both=3, neither=3)
        s = self.sign()
        self.assertEqual((s["wins_a"], s["wins_b"]), (0, 0))
        self.assertEqual(s["p"], 1.0)
        self.assertFalse(s["shown"])

    def test_thinking_settings_are_not_mixed(self):
        self.fill(6, 0, thinking="off")
        self.fill(0, 6, thinking="on")
        self.assertEqual(self.sign("off")["wins_a"], 6)
        self.assertEqual(self.sign("on")["wins_b"], 6)


class SignTestByTaskTests(ReportCase):
    TASKS7 = ["s%d" % i for i in range(7)]

    def setUp(self):
        super().setUp()
        self.tasks.write_text("".join(
            '[[task]]\nid = "%s"\ntype = "search"\nprompt = "p"\n'
            'difficulty = "easy"\nexpected_classes = ["vtkTarget"]\n\n' % t
            for t in self.TASKS7), encoding="utf-8")
        # Right answers out of 3 repeats per task: (keyword, vector).
        right = [(3, 0)] * 3 + [(2, 1), (1, 2), (3, 3), (0, 0)]
        for task, counts in zip(self.TASKS7, right):
            for tool, n in zip(("keyword", "vector"), counts):
                for rep in (1, 2, 3):
                    self.add(task, tool, "off", rep,
                             answer="vtkTarget" if rep <= n else "vtkOther")

    def test_each_task_counts_once(self):
        proc = self.report(self.rd)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        text = proc.stdout
        self.assertIn("## Paired sign test by task", text)
        section = text.split("## Paired sign test by task")[1]
        section = section.split("## Per task")[0]
        self.assertIn("| off | keyword | vector | 7 | 4 | 1 | 2 | 0.3750 |",
                      section)
        self.assertIn("Repeats of one task are not independent, so this test "
                      "counts each task once; it was added after the runs.",
                      section)
        # The table over task and repeat pairs stays.
        self.assertIn("## Paired sign test (pairs on task and repeat)", text)


class SystemPromptTests(Env):
    """Per-condition system prompt files."""

    def sha(self, path):
        import hashlib
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def test_ask_uses_and_logs_the_given_prompt_file(self):
        f = self.tmp / "p.txt"
        f.write_text("Custom prompt.\n", encoding="utf-8")
        s = self.tmp / "s.json"
        s.write_text(script([turn("end_turn", text="ok")]), encoding="utf-8")
        log = self.tmp / "l.jsonl"
        proc = subprocess.run(
            [sys.executable, "-m", "caeagent", "ask", "q", "--provider",
             "fake", "--corpus", str(self.corpus), "--log", str(log),
             "--fake-script", str(s), "--system-prompt", str(f)],
            cwd=str(ROOT), env=self.env, capture_output=True, text=True,
            timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.read(log)[0]["system_prompt_sha256"],
                         self.sha(f))

    def test_ask_default_prompt_is_unchanged(self):
        s = self.tmp / "s.json"
        s.write_text(script([turn("end_turn", text="ok")]), encoding="utf-8")
        log = self.tmp / "l.jsonl"
        subprocess.run(
            [sys.executable, "-m", "caeagent", "ask", "q", "--provider",
             "fake", "--corpus", str(self.corpus), "--log", str(log),
             "--fake-script", str(s)], cwd=str(ROOT), env=self.env,
            capture_output=True, text=True, timeout=120)
        self.assertEqual(self.read(log)[0]["system_prompt_sha256"],
                         self.sha(ROOT / "caeagent" / "system_prompt.txt"))

    def test_missing_prompt_file_exits_2_without_traceback(self):
        proc = subprocess.run(
            [sys.executable, "-m", "caeagent", "ask", "q", "--provider",
             "fake", "--system-prompt", str(self.tmp / "nope.txt")],
            cwd=str(ROOT), env=self.env, capture_output=True, text=True,
            timeout=120)
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)

    def test_prompt_files_have_the_agreed_text(self):
        tools = (ROOT / "eval" / "prompts" / "system_tools.txt").read_text(
            encoding="utf-8")
        none = (ROOT / "eval" / "prompts" / "system_none.txt").read_text(
            encoding="utf-8")
        self.assertEqual(none, "You answer questions about VTK 9.7.1 in "
                         "Python. Give a short, direct answer. If you do "
                         "not know the answer, say so.\n")
        self.assertTrue(tools.startswith("You answer questions about VTK "
                                         "9.7.1 in Python. Use the tools"))
        self.assertTrue(tools.endswith("say so.\n"))

    def test_runner_picks_the_file_per_tool_and_records_it(self):
        self.runner("--tasks", "search-a", tools="none,keyword,vector")
        for tool, name in (("none", "system_none.txt"),
                           ("keyword", "system_tools.txt"),
                           ("vector", "system_tools.txt")):
            lines = self.read(self.run_dir() / ("search-a__%s__think-off__r1"
                                                ".jsonl" % tool))
            h = lines[0]["header"]
            self.assertEqual(h["system_prompt"], "eval/prompts/" + name)
            want = self.sha(ROOT / "eval" / "prompts" / name)
            self.assertEqual(h["system_prompt_sha256"], want)
            self.assertEqual(lines[1]["system_prompt_sha256"], want)

    def test_runner_prompt_options(self):
        a = self.tmp / "a.txt"
        b = self.tmp / "b.txt"
        a.write_text("A\n", encoding="utf-8")
        b.write_text("B\n", encoding="utf-8")
        self.runner("--tasks", "search-a", "--prompt-none", str(a),
                    "--prompt-tools", str(b), tools="none,keyword")
        h = self.read(self.run_dir() / "search-a__none__think-off__r1.jsonl"
                      )[0]["header"]
        self.assertEqual(h["system_prompt_sha256"], self.sha(a))
        h = self.read(self.run_dir() / "search-a__keyword__think-off__r1"
                      ".jsonl")[0]["header"]
        self.assertEqual(h["system_prompt_sha256"], self.sha(b))

    def test_runner_refuses_a_missing_prompt_file(self):
        proc = self.runner("--prompt-none", str(self.tmp / "nope.txt"))
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_report_shows_prompt_per_cell_and_flags_mixing(self):
        self.runner("--tasks", "search-a", tools="none,keyword")
        data = self.report_json()
        self.assertEqual(data["prompts"]["none/off"][0]["file"],
                         "eval/prompts/system_none.txt")
        self.assertEqual(data["mixed_prompts"], [])
        proc = self.report()
        self.assertIn("system_none.txt", proc.stdout)
        # Change the hash of one log: the cell now mixes two prompts.
        rd = self.run_dir()
        extra = rd / "search-b__none__think-off__r1.jsonl"
        src = self.read(rd / "search-a__none__think-off__r1.jsonl")
        src[0]["header"]["task"] = "search-b"
        src[0]["header"]["system_prompt_sha256"] = "0" * 64
        extra.write_text("".join(json.dumps(x) + "\n" for x in src),
                         encoding="utf-8")
        data = self.report_json()
        self.assertEqual(data["mixed_prompts"], ["none/off"])
        self.assertIn("WARNING", self.report().stdout)


# --- caeagent options: --search none, --seed, --temperature -----------------

class CaeagentOptionTests(Env):
    def ask(self, *extra, turns=None):
        script_file = self.tmp / "s.json"
        script_file.write_text(script(turns or [turn("end_turn", text="ok")]),
                               encoding="utf-8")
        log = self.tmp / "ask.jsonl"
        cmd = [sys.executable, "-m", "caeagent", "ask", "q", "--provider",
               "fake", "--corpus", str(self.corpus), "--log", str(log),
               "--fake-script", str(script_file), *extra]
        self.p = subprocess.run(cmd, cwd=str(ROOT), env=self.env,
                                capture_output=True, text=True, timeout=120)
        return self.read(log) if log.exists() else []

    def test_search_none_offers_no_tools(self):
        lines = self.ask("--search", "none")
        self.assertEqual(self.p.returncode, 0, self.p.stderr)
        self.assertEqual(lines[0]["tools"], [])
        self.assertEqual(lines[0]["search"], "none")

    def test_search_none_refuses_a_tool_call_that_comes_anyway(self):
        lines = self.ask("--search", "none", turns=[
            turn("tool_use", [search_call()]),
            turn("end_turn", text="ok")])
        result = lines[0]["tool_calls"][0]["result"]
        self.assertTrue(result.startswith("Error"), result)
        self.assertEqual(lines[-1]["outcome"], "answer")

    def test_search_keyword_still_offers_both_tools(self):
        lines = self.ask("--search", "keyword")
        self.assertEqual(sorted(lines[0]["tools"]),
                         ["read_file", "search_docs"])

    def test_unknown_backend_still_exits_2(self):
        self.ask("--search", "bogus")
        self.assertEqual(self.p.returncode, 2)
        self.assertNotIn("Traceback", self.p.stderr)

    def test_seed_and_temperature_are_logged(self):
        lines = self.ask("--seed", "7", "--temperature", "0.25")
        self.assertEqual(lines[0]["seed"], 7)
        self.assertEqual(lines[0]["temperature"], 0.25)

    def test_unset_values_are_logged_as_null(self):
        lines = self.ask()
        self.assertIsNone(lines[0]["seed"])
        self.assertIsNone(lines[0]["temperature"])

    def test_bad_seed_exits_2(self):
        self.ask("--seed", "x")
        self.assertEqual(self.p.returncode, 2)


if __name__ == "__main__":
    unittest.main()
