"""Tests for the `ask` command.

They check outside behaviour only:
the command line, its stdout and exit behaviour, and the JSON-lines log file.
No test touches the network: only the `fake` provider is run, and
the `cloud` test runs with no key set, so a correct implementation never
reaches the network.

Command:

    python -m caeagent ask "QUESTION" --provider local|cloud|fake
        --model M --effort E --thinking on|off
        --corpus DIR --log FILE --fake-script FILE

Tools: `search_docs` (argument `query`) and `read_file` (argument `path`,
relative to the corpus root). The answer goes to stdout. Turn limit: 10.

FAKE SCRIPT FORMAT (JSON file given by --fake-script)

    {"turns": [
        {"tool_calls": [{"name": "read_file",
                         "arguments": {"path": "vtkSphereSource.html"}}],
         "text": "",
         "stop_reason": "tool_use",
         "input_tokens": 120,
         "output_tokens": 15},
        {"tool_calls": [],
         "text": "The answer is vtkSphereSource.",
         "stop_reason": "end_turn",
         "input_tokens": 200,
         "output_tokens": 9}
    ]}

Each entry is one model turn, played in order, one per loop turn. Keys:
`tool_calls` (list, may be empty or absent), `text` (string, may be absent),
`stop_reason` (one of "tool_use", "end_turn", "max_tokens", "refusal"),
`input_tokens` and `output_tokens` (integers). A turn with stop reason
"end_turn" carries the final answer text. "max_tokens" and "refusal" end the
run with the outcome of the same name; their text is never an answer. If the
loop reaches 10 turns without the model stopping, the outcome is
`turn_limit`. The script may hold more turns than the loop will play.

LOG FORMAT (JSON lines, file given by --log)

One line per model turn, in order, then one last line with the outcome.

Turn line keys:
    "turn"          integer, starting at 1
    "stop_reason"   string, as reported by the (fake) model for that turn
    "input_tokens"  integer
    "output_tokens" integer
    "thinking"      "on" or "off", the --thinking setting of the run
    "model"         string, the --model value of the run
    "duration_s"    number (int or float), wall-clock seconds of that turn:
                    the model call plus the tool calls it made; never
                    negative
    "tool_calls"    list, one item per tool call the model made that turn:
                    {"name": str, "arguments": object, "result": str}
                    `result` is the exact text that went back to the model
                    as the tool result. A refusal or a tool error is a
                    result text, not a crash. This is how tests see what
                    the model was shown.
    "text"          string, the visible text of the model that turn,
                    "" if none; thinking is never included
Last line: {"outcome": "answer" | "max_tokens" | "refusal" | "turn_limit"
| "error"} and optionally {"message": str} with a human readable reason.
It has no "turn" key. When the outcome is "answer" it also has
"answer": str, the same text that goes to stdout; no other outcome
has an "answer" key.

Exit status: 0 only for outcome `answer`. Tests assert the status only for
`answer`; other outcomes are asserted through the log and stdout.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "caeagent"
CORPUS = FIXTURES / "corpus"

SPHERE_MARKER = "SPHERE_MARKER_7431"
OUTSIDE_MARKER = "OUTSIDE_SECRET_MARKER_9915"


def turn(stop_reason, calls=None, text="", tin=100, tout=10):
    return {
        "tool_calls": calls or [],
        "text": text,
        "stop_reason": stop_reason,
        "input_tokens": tin,
        "output_tokens": tout,
    }


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


class CliCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def run_ask(self, turns=None, provider="fake", thinking="off",
                question="Which class makes a sphere?", env_extra=None,
                drop_env=(), search="keyword"):
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": turns or []}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        cmd = [
            sys.executable, "-m", "caeagent", "ask", question,
            "--provider", provider, "--model", "test-model",
            "--effort", "medium", "--thinking", thinking,
            "--corpus", str(CORPUS), "--log", str(log),
            "--fake-script", str(script), "--search", search,
        ]
        env = dict(os.environ)
        for name in drop_env:
            env.pop(name, None)
        env.update(env_extra or {})
        proc = subprocess.run(
            cmd, cwd=str(ROOT), env=env, capture_output=True,
            text=True, timeout=120,
        )
        combined = proc.stdout + proc.stderr
        if "No module named caeagent" in combined:
            self.fail("caeagent is missing: " + proc.stderr.strip()[-200:])
        self.proc = proc
        self.log = self.read_log(log)
        return proc

    def read_log(self, path):
        if not path.exists():
            self.fail("no log file was written")
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
        self.assertTrue(lines, "log file is empty")
        return [json.loads(ln) for ln in lines]

    @property
    def turn_lines(self):
        return self.log[:-1]

    @property
    def outcome_line(self):
        return self.log[-1]


class LoopAndLogTests(CliCase):
    def test_loop_runs_tools_until_model_stops(self):
        """Tool calls run until the model stops; answer on stdout."""
        proc = self.run_ask([
            turn("tool_use", [call("read_file", path="vtkSphereSource.html")]),
            turn("tool_use", [call("read_file", path="notes.txt")]),
            turn("end_turn", text="The answer is vtkSphereSource."),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("The answer is vtkSphereSource.", proc.stdout)
        self.assertEqual(len(self.turn_lines), 3)
        self.assertEqual(self.outcome_line["outcome"], "answer")
        self.assertNotIn("turn", self.outcome_line)

    def test_log_has_per_turn_fields(self):
        """Per turn: tool name, arguments, stop reason, tokens, thinking."""
        self.run_ask([
            turn("tool_use", [call("read_file", path="vtkSphereSource.html")],
                 tin=120, tout=15),
            turn("end_turn", text="Done.", tin=200, tout=9),
        ], thinking="on")
        first, second = self.turn_lines
        self.assertEqual(first["turn"], 1)
        self.assertEqual(second["turn"], 2)
        self.assertEqual(first["stop_reason"], "tool_use")
        self.assertEqual(second["stop_reason"], "end_turn")
        self.assertEqual((first["input_tokens"], first["output_tokens"]),
                         (120, 15))
        self.assertEqual((second["input_tokens"], second["output_tokens"]),
                         (200, 9))
        self.assertEqual(first["thinking"], "on")
        self.assertEqual(second["thinking"], "on")
        self.assertEqual(len(first["tool_calls"]), 1)
        self.assertEqual(first["tool_calls"][0]["name"], "read_file")
        self.assertEqual(first["tool_calls"][0]["arguments"],
                         {"path": "vtkSphereSource.html"})

    def test_thinking_off_is_logged(self):
        """The thinking setting is logged as given."""
        self.run_ask([turn("end_turn", text="Done.")], thinking="off")
        self.assertEqual(self.turn_lines[0]["thinking"], "off")

    def test_model_is_logged(self):
        """Every turn line carries the --model value of the run."""
        self.run_ask([
            turn("tool_use", [call("read_file", path="vtkSphereSource.html")]),
            turn("end_turn", text="Done."),
        ])
        self.assertEqual(len(self.turn_lines), 2)
        for line in self.turn_lines:
            self.assertEqual(line["model"], "test-model")

    def test_turn_duration_is_logged(self):
        """Every turn line carries a non-negative duration in seconds."""
        self.run_ask([
            turn("tool_use", [call("read_file", path="vtkSphereSource.html")]),
            turn("end_turn", text="Done."),
        ])
        self.assertEqual(len(self.turn_lines), 2)
        for line in self.turn_lines:
            value = line["duration_s"]
            self.assertIsInstance(value, (int, float))
            self.assertNotIsInstance(value, bool)
            self.assertGreaterEqual(value, 0)

    def test_max_tokens_is_its_own_outcome(self):
        """max_tokens is an outcome, not an answer."""
        proc = self.run_ask([
            turn("max_tokens", text="PARTIAL_TEXT_XYZ cut off here"),
        ])
        self.assertEqual(self.outcome_line["outcome"], "max_tokens")
        self.assertEqual(self.turn_lines[0]["stop_reason"], "max_tokens")
        self.assertNotIn("PARTIAL_TEXT_XYZ", proc.stdout)

    def test_refusal_is_its_own_outcome(self):
        """A refusal is an outcome, not an answer."""
        proc = self.run_ask([
            turn("refusal", text="REFUSAL_TEXT_XYZ I cannot help"),
        ])
        self.assertEqual(self.outcome_line["outcome"], "refusal")
        self.assertEqual(self.turn_lines[0]["stop_reason"], "refusal")
        self.assertNotIn("REFUSAL_TEXT_XYZ", proc.stdout)

    def test_turn_limit_of_ten_is_its_own_outcome(self):
        """A model that never stops ends at 10 turns: turn_limit."""
        turns = [turn("tool_use", [call("read_file", path="notes.txt")],
                      text="LOOPING_TEXT_XYZ")
                 for _ in range(12)]
        proc = self.run_ask(turns)
        self.assertEqual(self.outcome_line["outcome"], "turn_limit")
        self.assertEqual(len(self.turn_lines), 10)
        self.assertEqual(self.turn_lines[-1]["turn"], 10)
        self.assertNotIn("LOOPING_TEXT_XYZ", proc.stdout)


class AnswerTextLogTests(CliCase):
    def test_answer_key_equals_stdout(self):
        """The last line's "answer" is the text printed to stdout."""
        proc = self.run_ask([
            turn("tool_use", [call("read_file", path="notes.txt")]),
            turn("end_turn", text="The answer is vtkSphereSource."),
        ])
        self.assertEqual(self.outcome_line["outcome"], "answer")
        self.assertEqual(self.outcome_line["answer"], proc.stdout.strip())
        self.assertEqual(self.outcome_line["answer"],
                         "The answer is vtkSphereSource.")

    def test_no_answer_key_for_max_tokens(self):
        """No "answer" key when the outcome is max_tokens."""
        self.run_ask([turn("max_tokens", text="PARTIAL_TEXT_XYZ cut")])
        self.assertEqual(self.outcome_line["outcome"], "max_tokens")
        self.assertNotIn("answer", self.outcome_line)

    def test_no_answer_key_for_refusal(self):
        """No "answer" key when the outcome is refusal."""
        self.run_ask([turn("refusal", text="REFUSAL_TEXT_XYZ no")])
        self.assertEqual(self.outcome_line["outcome"], "refusal")
        self.assertNotIn("answer", self.outcome_line)

    def test_no_answer_key_for_turn_limit(self):
        """No "answer" key when the outcome is turn_limit."""
        self.run_ask([turn("tool_use", [call("read_file", path="notes.txt")],
                           text="LOOPING_TEXT_XYZ") for _ in range(12)])
        self.assertEqual(self.outcome_line["outcome"], "turn_limit")
        self.assertNotIn("answer", self.outcome_line)

    def test_turn_text_logged_on_tool_use_turn(self):
        """A tool_use turn with text logs that text."""
        self.run_ask([
            turn("tool_use", [call("read_file", path="notes.txt")],
                 text="Let me read the notes first."),
            turn("end_turn", text="Final."),
        ])
        self.assertEqual(self.turn_lines[0]["text"],
                         "Let me read the notes first.")
        self.assertEqual(self.turn_lines[1]["text"], "Final.")

    def test_turn_text_logged_on_cut_max_tokens_turn(self):
        """A cut max_tokens turn logs its partial text."""
        self.run_ask([turn("max_tokens", text="PARTIAL_TEXT_XYZ cut")])
        self.assertEqual(self.turn_lines[0]["text"], "PARTIAL_TEXT_XYZ cut")

    def test_turn_text_is_empty_string_when_no_text(self):
        """A turn with no text logs "text" as an empty string."""
        self.run_ask([
            turn("tool_use", [call("read_file", path="notes.txt")]),
            turn("end_turn", text="Done."),
        ])
        self.assertIn("text", self.turn_lines[0])
        self.assertEqual(self.turn_lines[0]["text"], "")


class ReadFileTests(CliCase):
    def run_one_read(self, path):
        self.run_ask([
            turn("tool_use", [call("read_file", path=path)]),
            turn("end_turn", text="Finished."),
        ])
        return self.turn_lines[0]["tool_calls"][0]["result"]

    def test_read_file_legal_path_returns_file_text(self):
        """One legal read returns the file text to the model."""
        result = self.run_one_read("vtkSphereSource.html")
        self.assertIn(SPHERE_MARKER, result)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.outcome_line["outcome"], "answer")

    def test_read_file_refuses_dotdot_path(self):
        """A path that climbs out of the corpus with .. is refused."""
        result = self.run_one_read("../outside_secret.txt")
        self.assertNotIn(OUTSIDE_MARKER, result)
        self.assertTrue(result.strip(), "refusal must be a non-empty result")
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.outcome_line["outcome"], "answer")
        self.assertNotIn("Traceback", self.proc.stderr)

    def test_read_file_refuses_dotdot_inside_a_subpath(self):
        """A .. that leaves the root after a legal prefix is refused."""
        result = self.run_one_read("notes.txt/../../outside_secret.txt")
        self.assertNotIn(OUTSIDE_MARKER, result)
        self.assertNotIn("Traceback", self.proc.stderr)

    def test_read_file_refuses_absolute_path(self):
        """An absolute path outside the corpus root is refused."""
        outside = str((FIXTURES / "outside_secret.txt").resolve())
        result = self.run_one_read(outside)
        self.assertNotIn(OUTSIDE_MARKER, result)
        self.assertTrue(result.strip())
        self.assertEqual(self.outcome_line["outcome"], "answer")

    def test_tool_error_goes_back_as_tool_result(self):
        """A missing file is a tool result, not a crash."""
        proc = self.run_ask([
            turn("tool_use", [call("read_file", path="no_such_file.html")]),
            turn("end_turn", text="Could not find it."),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.outcome_line["outcome"], "answer")
        result = self.turn_lines[0]["tool_calls"][0]["result"]
        self.assertTrue(result.strip())
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("Could not find it.", proc.stdout)

    def test_bad_tool_arguments_go_back_as_tool_result(self):
        """A tool call missing its argument is a tool result."""
        proc = self.run_ask([
            turn("tool_use", [call("read_file")]),
            turn("end_turn", text="Recovered."),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.outcome_line["outcome"], "answer")
        self.assertTrue(self.turn_lines[0]["tool_calls"][0]["result"].strip())
        self.assertNotIn("Traceback", proc.stderr)


class SearchDocsTests(CliCase):
    def test_search_docs_finds_matching_class(self):
        """A matching query returns a result naming the class."""
        self.run_ask([
            turn("tool_use", [call("search_docs", query="cone")]),
            turn("end_turn", text="Done."),
        ])
        result = self.turn_lines[0]["tool_calls"][0]["result"]
        self.assertIn("vtkConeSource", result)
        self.assertEqual(self.turn_lines[0]["tool_calls"][0]["name"],
                         "search_docs")
        self.assertEqual(self.turn_lines[0]["tool_calls"][0]["arguments"],
                         {"query": "cone"})

    def test_search_docs_other_query_finds_other_class(self):
        """A different query returns the other class."""
        self.run_ask([
            turn("tool_use", [call("search_docs", query="sphere")]),
            turn("end_turn", text="Done."),
        ])
        result = self.turn_lines[0]["tool_calls"][0]["result"]
        self.assertIn("vtkSphereSource", result)

    def test_search_docs_no_match_is_not_a_crash(self):
        """A query with no match still returns a result."""
        proc = self.run_ask([
            turn("tool_use", [call("search_docs", query="zzzqqqxxx")]),
            turn("end_turn", text="Nothing found."),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.outcome_line["outcome"], "answer")
        self.assertNotIn("Traceback", proc.stderr)


class ProviderTests(CliCase):
    def test_cloud_without_key_ends_in_error_outcome(self):
        """cloud with no usable key: outcome error, clear message."""
        proc = self.run_ask(
            [turn("end_turn", text="SHOULD_NOT_APPEAR")],
            provider="cloud",
            drop_env=("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
        )
        self.assertEqual(self.outcome_line["outcome"], "error")
        self.assertNotEqual(proc.returncode, 0)
        combined = proc.stdout + proc.stderr
        self.assertNotIn("Traceback", combined)
        self.assertNotIn("SHOULD_NOT_APPEAR", proc.stdout)
        self.assertIn("key", combined.lower())


if __name__ == "__main__":
    unittest.main()
