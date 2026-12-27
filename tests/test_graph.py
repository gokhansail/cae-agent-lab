"""Tests for the agent graph.

They check outside behaviour only: the command
`python -m caeagent graph`, its exit code, stdout, stderr and JSON-lines
log, and the runner option `eval/run_agent.py --agent loop|graph`. They do
not look at LangGraph, so they need neither the package nor a model: the
fake provider plays the model, the fixture corpus is the documentation, no
Ollama, no cloud, no network.

Interface under test:

    python -m caeagent graph "QUESTION" [options of `ask`, except --docs]
        Documentation always goes through the MCP server; `--docs`
        does not exist for `graph` (argument error, exit 2). With --project
        the question is a code task, without it a search task.

    Nodes, in order: rewrite -> search -> work -> review -> (back to work
    with the review note if the verdict is revise; at most 2 review rounds,
    so at most 2 work rounds) -> end.
      rewrite  one model call. Its text is read line by line: leading and
               trailing white space cut, empty lines dropped, the first 3
               lines are the queries, the rest is dropped.
      search   no model call; one `search_docs` call per query, through MCP
               (arguments {"query": q}).
      work     search task: the model answers and may call the documentation
               tools; code task: the edit / run_test loop with the project
               tools and the documentation tools, at most 15 turns. A model
               turn that is an end_turn ends the node (no nudge; the review
               is the gate). Several model turns of one node are one log
               line; its tokens are the sums over the turns.
      review   one model call, the same model. The first line of the reply
               is `pass` or `revise` (lower case); the lines after it are the
               note. For a search task the program also checks the first VTK
               class named in the answer (caeagent.docsearch.CLASS_NAME_RE):
               if it is in no tool result of this run, the verdict is
               `revise` and the note names the class, whatever the model said.

    Log (JSON lines, `--log FILE`): one line per node execution, in order,
    with the keys node, round, model, input_tokens, output_tokens,
    duration_s, tool_calls ([{"name", "arguments", "result"}], the entry of
    an edit_file or run_test call also carries "edit" or "test" as in the
    loop log); `round` is 1 for rewrite and search, and the work or review
    round (1 or 2) for work and review. The review line adds "verdict" and
    "note"; a work line adds "end_reason" ("repeated_edit" when the third
    identical edit_file call of a round ended it). The search line has 0
    tokens. The last line has "outcome" (the words of the loop and the
    runner; "answer" when the graph ended with an answer, also after a
    review that still said revise in round 2) and, for "answer", "answer".
    After a review it also has "review": the last verdict, "pass" or
    "revise". An answer whose last verdict is "revise" is printed as usual
    (exit 0) with one warning line on stderr.
    The graph writes no header line of its own (`ask` writes none either;
    the runner adds its own).

    Failure kinds:
      - the model input of a node holds the task text, the search result,
        the last diff and test output (code), the review note, and the
        answer of the work node (to the review node); not earlier turns,
        tool results or text of other nodes or rounds;
      - a project round whose last run_test said `broken` is undone before
        the next round (the project files return to their content at the
        start of that round); a round that ends failing but not broken is
        kept;
      - a documentation server that dies during the run (never answers a
        call, or the pipe is closed) ends the run: last log line
        `outcome: error` with a message, exit code 1, no traceback, and no
        further model call.

    Runner: `eval/run_agent.py --agent loop|graph` (default loop, unchanged).
    With graph the runner runs `caeagent graph` instead of `caeagent ask`;
    its header gets "agent": "graph"; the outcome rules stay (the runner's
    own final test decides code runs).

Test-only hooks (a real run never sets them):

    CAEAGENT_FAKE_RECEIVED=FILE
        the fake provider appends one JSON line per complete() call:
        {"messages": [...], "tools": [names]} - what the model received.
    CAEAGENT_DOCS_SERVER_EXIT_AFTER=N
        `caeagent docs-server` answers N tool calls; on call N+1 it exits
        at once without answering. (The environment reaches the server
        process.)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_code_tasks import CodeRunnerBase  # noqa: E402
from test_run_agent import Env, REPORT, ROOT, turn  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SMALL_CORPUS = FIXTURES / "caeagent" / "corpus"

QUESTION = "Which class makes a sphere? TASK_TEXT_MARKER"
CODE_QUESTION = "Fix the value. CODE_TASK_TEXT_MARKER"

TEST_VAL = (
    "import os\nimport sys\nimport unittest\n\n"
    "sys.path.insert(0, os.path.join(os.path.dirname("
    "os.path.abspath(__file__)), '..', 'base_project'))\n"
    "from a import VALUE\n\n\n"
    "class Checks(unittest.TestCase):\n"
    "    def test_value(self):\n"
    "        self.assertEqual(VALUE, 2)\n")


def t(stop, calls=None, text="", tin=100, tout=10):
    return turn(stop, calls, text, tin, tout)


def end(text, tin=100, tout=10):
    return t("end_turn", None, text, tin, tout)


def use(name, text="", tin=100, tout=10, **arguments):
    return t("tool_use", [{"name": name, "arguments": arguments}], text,
             tin, tout)


def edit(path, old, new, text=""):
    return use("edit_file", text, path=path, old=old, new=new)


class GraphCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls._saved_env = dict(os.environ)
        os.environ["CAEAGENT_INDEX_DIR"] = str(Path(cls._tmp.name) / "index")
        cls.corpus = SMALL_CORPUS

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._saved_env)
        from caeagent import units, vectorstore
        for _, db in list(units._OPEN.values()):
            db.close()  # Windows cannot delete an open file
        units._OPEN.clear()
        vectorstore._OPEN.clear()
        cls._tmp.cleanup()

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.tmp = Path(self._t.name)

    def direct(self, name, arguments):
        from caeagent.tools import run_tool
        return run_tool(self.corpus, name, arguments, search="keyword")

    def graph(self, turns, question=QUESTION, extra=(), env=None,
              corpus=None, project=None):
        """Run `caeagent graph` with the fake provider. Returns the process;
        sets self.lines (all log lines), self.nodes (node lines), self.last
        (last log line) and self.received (what the model got, per call)."""
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        received = self.tmp / "received.jsonl"
        for p in (log, received):
            if p.exists():
                p.unlink()
        cmd = [sys.executable, "-m", "caeagent", "graph", question,
               "--provider", "fake", "--model", "test-model",
               "--thinking", "off", "--corpus", str(corpus or self.corpus),
               "--search", "keyword", "--log", str(log),
               "--fake-script", str(script)]
        if project:
            proj, tests, data = project
            cmd += ["--project", str(proj), "--tests-dir", str(tests),
                    "--test", "test_val.Checks.test_value",
                    "--data-dir", str(data), "--test-timeout", "60"]
        cmd += list(extra)
        run_env = dict(os.environ)
        run_env["CAEAGENT_FAKE_RECEIVED"] = str(received)
        run_env.update(env or {})
        self.proc = subprocess.run(cmd, cwd=str(ROOT), env=run_env,
                                   capture_output=True, text=True,
                                   timeout=300)
        self.lines = self.read(log)
        self.nodes = [ln for ln in self.lines if "node" in ln]
        self.last = self.lines[-1] if self.lines else {}
        self.received = self.read(received)
        return self.proc

    @staticmethod
    def read(path):
        if not Path(path).is_file():
            return []
        return [json.loads(ln) for ln in
                Path(path).read_text(encoding="utf-8").splitlines()
                if ln.strip()]

    def names(self):
        return [n["node"] for n in self.nodes]

    def warnings(self):
        """The stderr lines that say the review did not accept the answer."""
        return [ln for ln in self.proc.stderr.splitlines()
                if "did not accept this answer" in ln]

    def seen(self, index):
        """Everything the model received on its index-th call, as text."""
        self.assertGreater(len(self.received), index,
                           "the model was called %d times" % len(self.received))
        return json.dumps(self.received[index]["messages"])

    def project_fixture(self, content="VALUE = 1\n"):
        work = self.tmp / "work"
        proj, tests, data = (work / "base_project", work / "behaviour_tests",
                             work / "data")
        for d in (proj, tests, data):
            d.mkdir(parents=True)
        (proj / "a.py").write_text(content, encoding="utf-8", newline="\n")
        (tests / "test_val.py").write_text(TEST_VAL, encoding="utf-8")
        return proj, tests, data


class NodeOrderAndLogTests(GraphCase):
    def script(self):
        return [
            end("sphere", 111, 11),                                    # rewrite
            use("read_file", tin=200, tout=20,
                path="vtkSphereSource.html"),                          # work
            end("The class is vtkSphereSource.", 300, 30),             # work
            end("pass\nThe named class was found.", 400, 40)]          # review

    def test_search_task_runs_the_nodes_in_order_and_ends_with_the_answer(self):
        self.graph(self.script())
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.names(), ["rewrite", "search", "work", "review"])
        self.assertIn("The class is vtkSphereSource.", self.proc.stdout)
        self.assertEqual(self.last["outcome"], "answer")
        self.assertEqual(self.last["answer"], "The class is vtkSphereSource.")
        self.assertNotIn("node", self.last)

    def test_every_node_line_has_the_pinned_keys(self):
        self.graph(self.script())
        for n in self.nodes:
            for key in ("node", "round", "model", "input_tokens",
                        "output_tokens", "duration_s", "tool_calls"):
                self.assertIn(key, n, n["node"])
            self.assertIsInstance(n["duration_s"], (int, float))
            self.assertGreaterEqual(n["duration_s"], 0)
            self.assertIsInstance(n["tool_calls"], list)
        self.assertEqual([n["round"] for n in self.nodes], [1, 1, 1, 1])

    def test_tokens_and_model_come_from_the_model_calls(self):
        self.graph(self.script())
        rewrite, search, work, review = self.nodes
        self.assertEqual((rewrite["model"], rewrite["input_tokens"],
                          rewrite["output_tokens"]), ("test-model", 111, 11))
        self.assertEqual((search["input_tokens"], search["output_tokens"]),
                         (0, 0))  # no model call in the search node
        self.assertEqual((work["input_tokens"], work["output_tokens"]),
                         (500, 50))  # the sum over its two model turns
        self.assertEqual((review["input_tokens"], review["output_tokens"]),
                         (400, 40))
        self.assertEqual(len(self.received), 4)  # 4 model calls, none for search

    def test_the_review_line_holds_the_verdict_and_the_note(self):
        self.graph(self.script())
        review = self.nodes[3]
        self.assertEqual(review["verdict"], "pass")
        self.assertIn("The named class was found.", review["note"])
        self.assertNotIn("verdict", self.nodes[2])

    def test_a_tool_call_of_the_work_node_is_logged_with_its_result(self):
        self.graph(self.script())
        calls = self.nodes[2]["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "read_file")
        self.assertEqual(calls[0]["arguments"],
                         {"path": "vtkSphereSource.html"})
        self.assertEqual(calls[0]["result"], self.direct(
            "read_file", {"path": "vtkSphereSource.html"}))

    def test_documentation_has_no_local_mode_in_the_graph(self):
        proc = self.graph(self.script(), extra=("--docs", "local"))
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)
        # Refused for the option, not because the command is unknown.
        self.assertIn("--docs", proc.stderr)


class RewriteAndSearchTests(GraphCase):
    def run_with_rewrite(self, text):
        self.graph([end(text), end("vtkSphereSource"), end("pass\nok")])
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        return [c for n in self.nodes if n["node"] == "search"
                for c in n["tool_calls"]]

    def test_rewrite_keeps_at_most_three_queries(self):
        calls = self.run_with_rewrite(
            "sphere\ncone\npolygonal\nDROPPED_QUERY_MARKER\nalso dropped")
        self.assertEqual([c["arguments"]["query"] for c in calls],
                         ["sphere", "cone", "polygonal"])
        self.assertNotIn("DROPPED_QUERY_MARKER", json.dumps(self.lines[2:]))
        self.assertNotIn("DROPPED_QUERY_MARKER", self.seen(1))

    def test_search_results_equal_the_direct_tool_text(self):
        calls = self.run_with_rewrite("sphere\ncone\npolygonal")
        self.assertEqual(len(calls), 3)
        for c in calls:
            self.assertEqual(c["name"], "search_docs")
            self.assertEqual(
                c["result"],
                self.direct("search_docs", {"query": c["arguments"]["query"]}))

    def test_fewer_queries_and_blank_lines_are_handled(self):
        calls = self.run_with_rewrite("  sphere  \n\n   \ncone\n")
        self.assertEqual([c["arguments"]["query"] for c in calls],
                         ["sphere", "cone"])

    def test_the_search_node_makes_no_model_call(self):
        self.run_with_rewrite("sphere\ncone")
        # rewrite, work, review: three model calls for four nodes.
        self.assertEqual(len(self.received), 3)
        self.assertEqual(self.nodes[1]["node"], "search")


class ReviewRoundTests(GraphCase):
    def test_revise_sends_the_note_back_to_work_and_a_pass_ends_it(self):
        self.graph([end("sphere"),
                    end("vtkSphereSource first"),
                    end("revise\nNOTE_ONE_MARKER add the member name"),
                    end("vtkSphereSource second"),
                    end("pass\nnow fine")])
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.names(), ["rewrite", "search", "work", "review",
                                        "work", "review"])
        self.assertEqual([n["verdict"] for n in self.nodes
                          if n["node"] == "review"], ["revise", "pass"])
        self.assertEqual([n["round"] for n in self.nodes],
                         [1, 1, 1, 1, 2, 2])
        self.assertIn("NOTE_ONE_MARKER", self.nodes[3]["note"])
        # call 0 rewrite, 1 work, 2 review, 3 work again: it holds the note.
        self.assertIn("NOTE_ONE_MARKER", self.seen(3))
        self.assertEqual(self.last["answer"], "vtkSphereSource second")

    def test_two_review_rounds_at_most_even_when_both_say_revise(self):
        proc = self.graph([end("sphere"),
                           end("vtkSphereSource first"),
                           end("revise\nNOTE_ONE_MARKER"),
                           end("vtkSphereSource second"),
                           end("revise\nNOTE_TWO_MARKER")])
        # The script ends after the second review: a third work round or a
        # third review would need a sixth model call and fail.
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.names(), ["rewrite", "search", "work", "review",
                                        "work", "review"])
        self.assertEqual(len(self.received), 5)
        self.assertEqual(self.last["outcome"], "answer")
        self.assertEqual(self.last["answer"], "vtkSphereSource second")
        # The answer was not accepted, and the user is told so.
        self.assertEqual(proc.stdout, "vtkSphereSource second\n")
        self.assertEqual(len(self.warnings()), 1, proc.stderr)
        self.assertIn("NOTE_TWO_MARKER", self.warnings()[0])
        self.assertEqual(self.last["review"], "revise")

    def test_a_first_pass_ends_without_a_second_round(self):
        self.graph([end("sphere"), end("vtkSphereSource"), end("pass\nok")])
        self.assertEqual(self.names(), ["rewrite", "search", "work", "review"])

    def test_an_accepted_answer_gives_no_warning_and_logs_pass(self):
        self.graph([end("sphere"),
                    end("vtkSphereSource first"),
                    end("revise\nNOTE_ONE_MARKER"),
                    end("vtkSphereSource second"),
                    end("pass\nnow fine")])
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.warnings(), [])
        self.assertEqual(self.last["review"], "pass")

    def test_a_long_note_stays_on_the_one_warning_line(self):
        note = "NOTE_START_MARKER\n" + "word " * 200 + "\nNOTE_END_MARKER"
        self.graph([end("sphere"), end("vtkSphereSource"),
                    end("revise\n" + note), end("vtkSphereSource"),
                    end("revise\n" + note)])
        self.assertEqual(len(self.warnings()), 1, self.proc.stderr)
        self.assertIn("NOTE_START_MARKER", self.warnings()[0])
        self.assertLess(len(self.warnings()[0]), 400)
        self.assertNotIn("NOTE_END_MARKER", self.proc.stderr)


class NodeInputTests(GraphCase):
    def script(self):
        return [
            end("sphere\ncone\npolygonal\nREWRITE_MARKER_Q4"),     # 0 rewrite
            use("read_file", "WORK1_TURN_MARKER",
                path="notes.txt"),                                 # 1 work
            end("vtkSphereSource WORK1_ANSWER_MARKER"),            # 2 work
            end("revise\nNOTE_ONE_MARKER"),                        # 3 review
            end("vtkSphereSource second"),                         # 4 work
            end("pass\nok")]                                       # 5 review

    def test_the_inputs_hold_only_the_named_parts(self):
        self.graph(self.script())
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(len(self.received), 6)
        # Sanity: the markers do reach the model where they belong.
        self.assertIn("TASK_TEXT_MARKER", self.seen(0))
        self.assertIn("NOTES_MARKER_2208", self.seen(2))  # work's own turn
        self.assertIn("WORK1_TURN_MARKER", self.seen(2))
        # rewrite: the task text, no search result.
        self.assertNotIn("SPHERE_MARKER_7431", self.seen(0))
        # work, round 1: the task text and the search result.
        self.assertIn("TASK_TEXT_MARKER", self.seen(1))
        self.assertIn("SPHERE_MARKER_7431", self.seen(1))
        for index in range(1, 6):
            self.assertNotIn("REWRITE_MARKER_Q4", self.seen(index), index)
        # review of round 1: nothing of the work turns but the answer.
        self.assertIn("WORK1_ANSWER_MARKER", self.seen(3))
        for marker in ("WORK1_TURN_MARKER", "NOTES_MARKER_2208"):
            self.assertNotIn(marker, self.seen(3), marker)
        # work, round 2: task, search result and the note; not round 1's turns.
        self.assertIn("TASK_TEXT_MARKER", self.seen(4))
        self.assertIn("SPHERE_MARKER_7431", self.seen(4))
        self.assertIn("NOTE_ONE_MARKER", self.seen(4))
        for marker in ("WORK1_TURN_MARKER", "NOTES_MARKER_2208"):
            self.assertNotIn(marker, self.seen(4), marker)
        # review of round 2: still none of round 1's work turns.
        for marker in ("WORK1_TURN_MARKER", "NOTES_MARKER_2208"):
            self.assertNotIn(marker, self.seen(5), marker)

    def test_code_work_round_two_holds_the_last_diff_and_test_output(self):
        project = self.project_fixture()
        self.graph([
            end("value"),                                              # 0
            edit("a.py", "VALUE = 1", "VALUE = 3",
                 "CODE_ROUND1_TURN_MARKER"),                           # 1
            use("run_test"),                                           # 2
            end("done"),                                               # 3
            end("revise\nCODE_NOTE_MARKER"),                           # 4
            end("still done"),                                         # 5
            end("pass\nok")],                                          # 6
            question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.names()[:4], ["rewrite", "search", "work",
                                            "review"])
        self.assertEqual(len(self.received), 7)
        # The review sees the diff and the test result of the round.
        review = self.seen(4)
        self.assertIn("VALUE = 3", review)
        self.assertIn("3 != 2", review)
        # The second work round: task, note, last diff, last test output.
        again = self.seen(5)
        for part in ("CODE_TASK_TEXT_MARKER", "CODE_NOTE_MARKER",
                     "VALUE = 3", "3 != 2"):
            self.assertIn(part, again, part)
        self.assertNotIn("CODE_ROUND1_TURN_MARKER", again)
        self.assertNotIn("CODE_ROUND1_TURN_MARKER", self.seen(4))
        # A round that fails without being broken is kept.
        self.assertEqual((project[0] / "a.py").read_text(encoding="utf-8"),
                         "VALUE = 3\n")


class LastTestOutputIsKeptTests(GraphCase):
    def test_a_round_without_a_test_run_keeps_the_last_test_output(self):
        project = self.project_fixture()
        self.graph([
            end("value"),                                              # 0
            edit("a.py", "VALUE = 1", "VALUE = 3"),                    # 1
            use("run_test"),                                           # 2
            end("done"),                                               # 3
            end("revise\nrun it again"),                               # 4
            end("still done, no test this time"),                      # 5
            end("pass\nok")],                                          # 6
            question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(len(self.received), 7)
        # The second review sees the failing output of round 1.
        self.assertIn("3 != 2", self.seen(6))
        self.assertNotIn("the test was not run", self.seen(6))


class SearchReviewCodeCheckTests(GraphCase):
    def test_a_class_not_seen_in_tool_results_is_revise_whatever_the_model_says(
            self):
        self.graph([end("sphere"),
                    end("Use vtkNotInResults for this."),
                    end("pass\nlooks fine to me"),
                    end("vtkSphereSource"),
                    end("pass\nok")])
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        reviews = [n for n in self.nodes if n["node"] == "review"]
        self.assertEqual(reviews[0]["verdict"], "revise")
        self.assertIn("vtkNotInResults", reviews[0]["note"])
        self.assertEqual(reviews[1]["verdict"], "pass")
        # The note goes back to work.
        self.assertIn("vtkNotInResults", self.seen(3))
        self.assertEqual(self.last["answer"], "vtkSphereSource")

    def test_the_first_class_named_is_the_one_checked(self):
        # The first class is in the search result; the later one is not.
        self.graph([end("sphere"),
                    end("vtkSphereSource, not vtkNotInResults"),
                    end("pass\nok")])
        self.assertEqual(self.names(), ["rewrite", "search", "work", "review"])
        self.assertEqual(self.nodes[3]["verdict"], "pass")

    def test_a_class_seen_in_a_work_tool_result_counts(self):
        # vtkConeSource is not in the sphere search result; the work node
        # reads its page, so it is in a tool result of this run.
        self.graph([end("sphere"),
                    use("read_file", path="vtkConeSource.html"),
                    end("vtkConeSource"),
                    end("pass\nok")])
        self.assertEqual(self.nodes[3]["verdict"], "pass")

    def test_the_model_can_still_say_revise_about_a_seen_class(self):
        self.graph([end("sphere"), end("vtkSphereSource"),
                    end("revise\nthe member is missing"),
                    end("vtkSphereSource"), end("pass\nok")])
        reviews = [n for n in self.nodes if n["node"] == "review"]
        self.assertEqual([r["verdict"] for r in reviews], ["revise", "pass"])


class RejectedCodeAnswerTests(GraphCase):
    def test_the_program_check_decides_the_verdict_of_the_warning_and_log(self):
        # The model says pass twice, but the test was never run.
        self.graph([end("value"), end("done first"), end("pass\nok"),
                    end("done second"), end("pass\nok")],
                   question=CODE_QUESTION, project=self.project_fixture())
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.proc.stdout, "done second\n")
        self.assertEqual(len(self.warnings()), 1, self.proc.stderr)
        self.assertEqual(self.last["outcome"], "answer")
        self.assertEqual(self.last["review"], "revise")


class CodeTaskTests(GraphCase):
    def test_a_third_identical_edit_ends_the_work_node(self):
        project = self.project_fixture()
        same = edit("a.py", "VALUE = 1", "VALUE = 1")
        self.graph([end("value"), same, same, same,
                    end("revise\nthe edit did not change anything"),
                    edit("a.py", "VALUE = 1", "VALUE = 2"),
                    use("run_test"), end("fixed"),
                    end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        work1 = self.nodes[2]
        self.assertEqual(work1["node"], "work")
        self.assertEqual(work1["end_reason"], "repeated_edit")
        edits = [c for c in work1["tool_calls"] if c["name"] == "edit_file"]
        self.assertEqual(len(edits), 3)
        self.assertEqual([e["edit"]["repeated"] for e in edits],
                         [False, True, True])
        # The next node is the review, and the run goes on from there.
        self.assertEqual(self.nodes[3]["node"], "review")
        self.assertEqual(self.names()[4:], ["work", "review"])
        self.assertEqual((project[0] / "a.py").read_text(encoding="utf-8"),
                         "VALUE = 2\n")
        test_calls = [c for n in self.nodes for c in n["tool_calls"]
                      if c["name"] == "run_test"]
        self.assertTrue(test_calls[-1]["result"].startswith("pass"))

    def test_two_identical_edits_do_not_end_the_node(self):
        project = self.project_fixture()
        same = edit("a.py", "VALUE = 1", "VALUE = 1")
        self.graph([end("value"), same, same,
                    edit("a.py", "VALUE = 1", "VALUE = 2"), use("run_test"),
                    end("fixed"), end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertNotEqual(self.nodes[2].get("end_reason"), "repeated_edit")
        self.assertEqual(self.names(), ["rewrite", "search", "work", "review"])

    def test_the_work_node_ends_at_fifteen_model_turns_with_turn_limit(self):
        project = self.project_fixture()
        reads = [use("read_file", path="a.py") for _ in range(15)]
        self.graph([end("value")] + reads + [end("pass\nok"), end("done"),
                                             end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        work = self.nodes[2]
        self.assertEqual(work["node"], "work")
        self.assertEqual(work["end_reason"], "turn_limit")
        self.assertEqual(len(work["tool_calls"]), 15)
        # The flow goes on with the review, the 17th model call. No test was
        # run, so its "pass" does not stand and a second round follows.
        self.assertEqual(self.nodes[3]["node"], "review")
        self.assertEqual(self.nodes[3]["verdict"], "revise")
        self.assertEqual(len(self.received), 19)

    def test_a_broken_round_is_undone_before_the_next_round(self):
        project = self.project_fixture()
        before = (project[0] / "a.py").read_bytes()
        self.graph([end("value"),
                    edit("a.py", "VALUE = 1", "VALUE = ("),
                    use("run_test"), end("done"),
                    end("revise\nthe project does not even import"),
                    use("read_file", path="a.py"), end("looking"),
                    end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        work1, work2 = [n for n in self.nodes if n["node"] == "work"]
        tests = [c for c in work1["tool_calls"] if c["name"] == "run_test"]
        self.assertTrue(tests[-1]["result"].startswith("broken"),
                        tests[-1]["result"])
        # Round 2 reads the file: it is the content from before round 1.
        self.assertEqual(work2["tool_calls"][0]["result"].strip(),
                         "VALUE = 1")
        self.assertEqual((project[0] / "a.py").read_bytes(), before)

    def test_a_failing_but_working_round_is_kept(self):
        project = self.project_fixture()
        self.graph([end("value"),
                    edit("a.py", "VALUE = 1", "VALUE = 3"),
                    use("run_test"), end("done"),
                    end("revise\nthe value is wrong"),
                    use("read_file", path="a.py"), end("looking"),
                    end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        work1, work2 = [n for n in self.nodes if n["node"] == "work"]
        tests = [c for c in work1["tool_calls"] if c["name"] == "run_test"]
        self.assertTrue(tests[-1]["result"].startswith("fail"),
                        tests[-1]["result"])
        self.assertEqual(work2["tool_calls"][0]["result"].strip(),
                         "VALUE = 3")

    def test_a_code_task_ends_with_the_answer_outcome_and_the_project_state(
            self):
        project = self.project_fixture()
        self.graph([end("value"), edit("a.py", "VALUE = 1", "VALUE = 2"),
                    use("run_test"), end("fixed"), end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.last["outcome"], "answer")
        self.assertEqual(self.last["answer"], "fixed")


class UnfinishedLastRoundTests(GraphCase):
    def check_unfinished(self, outcome):
        self.assertEqual(self.proc.returncode, 1, self.proc.stderr)
        self.assertNotIn("Traceback", self.proc.stderr)
        self.assertEqual(self.last["outcome"], outcome, self.last)
        self.assertNotIn("answer", self.last)
        self.assertTrue(self.last.get("message"))
        self.assertEqual(self.proc.stdout.strip(), "")

    def test_a_last_round_at_the_turn_limit_is_not_an_answer(self):
        reads = [use("read_file", "vtkSphereSource",
                     path="vtkSphereSource.html") for _ in range(10)]
        self.graph([end("sphere")] + reads + [end("pass\nok")])
        self.check_unfinished("turn_limit")

    def test_a_last_round_stopped_on_a_repeated_edit_is_not_an_answer(self):
        same = edit("a.py", "VALUE = 1", "VALUE = 1")
        self.graph([end("value"), same, same, same, end("revise\nagain"),
                    same, same, same, end("pass\nok")],
                   question=CODE_QUESTION, project=self.project_fixture())
        self.check_unfinished("repeated_edit")

    def test_an_unexpected_stop_reason_is_an_error(self):
        self.graph([end("sphere"), t("pause_turn", text="vtkSphereSource"),
                    end("pass\nok")])
        self.check_unfinished("error")
        self.assertIn("pause_turn", self.last["message"])


class CodeReviewProgramCheckTests(GraphCase):
    def reviews(self):
        return [n for n in self.nodes if n["node"] == "review"]

    def check_overruled(self, first_round, note_part):
        self.graph([end("value")] + first_round
                   + [end("done"), end("pass\nlooks fine"),
                      edit("a.py", "VALUE = ", "VALUE = 2  # "),
                      use("run_test"), end("fixed"), end("pass\nok")],
                   question=CODE_QUESTION, project=self.project_fixture())
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual([r["verdict"] for r in self.reviews()],
                         ["revise", "pass"])
        self.assertIn(note_part, self.reviews()[0]["note"])

    def test_a_round_that_never_ran_the_test_is_revise(self):
        self.check_overruled([], "have not run the test")

    def test_a_failing_last_test_is_revise(self):
        self.check_overruled([use("run_test")], "result was fail")

    def test_an_edit_after_a_passing_test_is_revise(self):
        self.check_overruled(
            [edit("a.py", "VALUE = 1", "VALUE = 2"), use("run_test"),
             edit("a.py", "VALUE = 2", "VALUE = 3")],
            "changed a file after the last test run")


class BrokenLastRoundTests(GraphCase):
    def run_two_rounds(self, project, old, new):
        self.graph([end("value"), end("nothing"), end("pass\nok"),
                    edit("a.py", old, new), use("run_test"), end("done"),
                    end("pass\nok")],
                   question=CODE_QUESTION, project=project)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_a_last_round_that_breaks_the_project_is_undone(self):
        project = self.project_fixture()
        before = (project[0] / "a.py").read_bytes()
        self.run_two_rounds(project, "VALUE = 1", "VALUE = (")
        self.assertEqual((project[0] / "a.py").read_bytes(), before)
        self.assertIn("undone", self.last.get("message", ""))
        self.assertIsNone(self.last["last_test"])

    def test_changes_are_kept_when_the_round_started_broken(self):
        project = self.project_fixture("VALUE = (\n")
        self.run_two_rounds(project, "VALUE = (", "VALUE = [")
        self.assertEqual((project[0] / "a.py").read_text(encoding="utf-8"),
                         "VALUE = [\n")
        self.assertNotIn("undone", self.last.get("message", ""))


class DocsServerFailureTests(GraphCase):
    def check_error(self, proc):
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertEqual(self.last.get("outcome"), "error", self.lines)
        self.assertTrue(self.last.get("message"))

    def test_a_server_that_dies_during_the_search_node_ends_the_run(self):
        # Two queries, the server answers one call and is gone for the next.
        proc = self.graph([end("sphere\ncone"), end("vtkSphereSource"),
                           end("pass\nok")],
                          env={"CAEAGENT_DOCS_SERVER_EXIT_AFTER": "1"})
        self.check_error(proc)
        self.assertEqual(len(self.received), 1)  # only the rewrite call
        self.assertNotIn("work", self.names())

    def test_a_server_that_dies_during_the_work_node_ends_the_run(self):
        proc = self.graph([end("sphere"),
                           use("read_file", path="vtkSphereSource.html"),
                           end("vtkSphereSource"), end("pass\nok")],
                          env={"CAEAGENT_DOCS_SERVER_EXIT_AFTER": "1"})
        self.check_error(proc)
        # The dead server's answer never reaches the model as a tool text:
        # rewrite and the first work turn were the only model calls.
        self.assertEqual(len(self.received), 2)
        self.assertNotIn("review", self.names())
        self.assertNotIn("answer", self.last)

    def test_a_server_that_does_not_start_is_a_logged_error(self):
        proc = self.graph([end("sphere"), end("vtkSphereSource"),
                           end("pass\nok")],
                          corpus=self.tmp / "no-such-corpus")
        self.check_error(proc)


class RunnerAgentOptionTests(Env):
    GRAPH_SCRIPT = None

    def setUp(self):
        super().setUp()
        self.write_script("default", [end("sphere"), end("vtkSphereSource"),
                                      end("pass\nok")])

    @staticmethod
    def stable(lines):
        """Log lines without the header and the timing fields."""
        out = []
        for ln in lines[1:]:
            ln = {k: v for k, v in ln.items()
                  if k not in ("duration_s", "wall_s")}
            out.append(ln)
        return out

    def test_loop_is_the_default_and_is_unchanged(self):
        self.write_script("default", [end("vtkSphereSource")])
        a = self.runner(tools="keyword", run_id="default-agent")
        b = self.runner("--agent", "loop", tools="keyword", run_id="loop")
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        logs_a = self.logs("default-agent")
        logs_b = self.logs("loop")
        self.assertEqual([p.name for p in logs_a], [p.name for p in logs_b])
        for pa, pb in zip(logs_a, logs_b):
            la, lb = self.read(pa), self.read(pb)
            self.assertTrue(any("turn" in ln for ln in la))
            self.assertFalse(any("node" in ln for ln in la))
            self.assertEqual(self.stable(la), self.stable(lb))
            self.assertNotEqual(la[0]["header"].get("agent"), "graph")

    def test_graph_runs_write_node_lines_and_an_outcome_line(self):
        proc = self.runner("--agent", "graph", tools="keyword", run_id="g")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        logs = self.logs("g")
        self.assertEqual(len(logs), 2)
        for path in logs:
            lines = self.read(path)
            self.assertEqual(lines[0]["header"]["agent"], "graph")
            self.assertEqual([ln["node"] for ln in lines if "node" in ln],
                             ["rewrite", "search", "work", "review"])
            self.assertFalse(any("turn" in ln for ln in lines))
            self.assertEqual(lines[-1]["outcome"], "answer")
            self.assertEqual(lines[-1]["answer"], "vtkSphereSource")

    def test_the_report_scores_graph_runs_like_loop_runs(self):
        proc = self.runner("--agent", "graph", tools="keyword", run_id="g")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = self.report_json(self.run_dir("g"))
        cell = report["total"]["keyword/off"]
        # search-a expects vtkSphereSource, search-b a cone or a cylinder.
        self.assertEqual((cell["n"], cell["correct"]), (2, 1))

    def test_an_unknown_agent_is_refused(self):
        proc = self.runner("--agent", "nope", tools="keyword", run_id="x")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("graph", proc.stderr)  # names the valid choices
        self.assertFalse(self.run_dir("x").exists())


class RunnerGraphRepeatedEditTests(CodeRunnerBase):
    def test_a_repeated_edit_run_is_still_scored_and_counted(self):
        same = edit("a.py", "no such text", "x")
        self.write_script("code-d", [end("value"), same, same, same,
                                     end("revise\nagain"), same, same, same,
                                     end("pass\nok")])
        proc = self.run_code(tools="keyword", run_id="code-r",
                             extra=("--tasks", "code-d", "--agent", "graph"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = self.outcome("code-d", tool="keyword", run_id="code-r")
        self.assertEqual(out["loop_outcome"], "repeated_edit", out)
        self.assertEqual(out["outcome"], "fail", out)
        self.assertEqual(out["final_test"], "fail")


class RunnerGraphCodeTests(CodeRunnerBase):
    def run_graph(self, turns, run_id="code-g"):
        self.write_script("code-d", turns)
        proc = self.run_code(tools="keyword", run_id=run_id,
                             extra=("--tasks", "code-d", "--agent", "graph"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return self.outcome("code-d", tool="keyword", run_id=run_id)

    def test_the_runner_final_test_scores_a_fixed_project_as_pass(self):
        out = self.run_graph([end("value")] + self.FIX_D + [end("pass\nok")])
        self.assertEqual(out["outcome"], "pass", out)

    def test_the_final_test_decides_not_the_model_nor_the_review(self):
        out = self.run_graph([end("value"), end("All fixed, tests pass."),
                              end("pass\nlooks fixed"),
                              end("All fixed, really."),
                              end("pass\nlooks fixed")])
        self.assertEqual(out["outcome"], "fail", out)
        self.assertEqual(out["final_test"], "fail")
        lines = self.cell("code-d", tool="keyword", run_id="code-g")
        self.assertEqual([ln["node"] for ln in lines if "node" in ln],
                         ["rewrite", "search", "work", "review",
                          "work", "review"])


if __name__ == "__main__":
    unittest.main()
