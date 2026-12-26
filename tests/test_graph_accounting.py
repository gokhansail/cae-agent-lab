"""Tests: the runner and the report count the tokens, tool calls
and cost of graph runs (`eval/run_agent.py --agent graph`).

Outside behaviour only: the two commands, their exit codes and the report.
The fake provider plays the model; no network, no Ollama.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_code_tasks import CodeRunnerBase
from test_graph import edit, end, use
from test_run_agent import Env

PRICED_MODEL = "claude-haiku-5-5"  # 0.10 / 0.50 USD per million tokens


def graph_turns(tin=100, tout=10, query="sphere"):
    """rewrite, one work call, review: three model calls."""
    return [end(query, tin, tout), end("vtkSphereSource", tin, tout),
            end("pass\nok", tin, tout)]


class GraphSearchAccountingTests(Env):
    def run_graph(self, turns, *extra, tasks="search-a", run_id="g"):
        self.write_script("default", turns)
        return self.runner("--agent", "graph", "--tasks", tasks, *extra,
                           tools="keyword", run_id=run_id)

    def cell(self, run_id="g"):
        return self.report_json(self.run_dir(run_id))["total"]["keyword/off"]

    def test_tokens_and_cost_are_the_sums_over_all_model_calls(self):
        proc = self.run_graph(
            [end("sphere", 100000, 1000),
             use("read_file", tin=200000, tout=2000,
                 path="vtkSphereSource.html"),
             end("vtkSphereSource", 300000, 3000),
             end("pass\nok", 400000, 4000)],
            "--model", PRICED_MODEL)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cell = self.cell()
        self.assertEqual(cell["mean_input_tokens"], 1000000)
        self.assertEqual(cell["mean_output_tokens"], 10000)
        # 1M in x 0.10 + 10K out x 0.50 per million.
        self.assertAlmostEqual(cell["cost_usd"], 0.105, places=9)

    def test_tool_calls_count_the_search_calls_and_the_work_calls(self):
        self.run_graph([end("sphere\ncone"),
                        use("read_file", path="vtkSphereSource.html"),
                        end("vtkSphereSource"), end("pass\nok")])
        self.assertEqual(self.cell()["mean_tool_calls"], 3)

    def test_a_class_found_by_the_graph_search_is_grounded(self):
        self.run_graph(graph_turns())
        self.assertEqual(self.cell()["grounded"], 1)

    def test_a_class_no_search_found_is_not_grounded(self):
        self.run_graph(graph_turns(query="zzzznothing"))
        self.assertEqual(self.cell()["grounded"], 0)

    def test_the_cost_cap_stops_a_priced_graph_run(self):
        # 3 calls x 500000 input tokens = 0.15 USD per run; cap 0.12.
        proc = self.run_graph(graph_turns(tin=500000, tout=0),
                              "--model", PRICED_MODEL, "--max-usd", "0.12",
                              tasks="search-a,search-b")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertIn("cap", proc.stderr.lower())
        self.assertEqual(len(self.logs("g")), 1)

    def test_one_model_call_that_fills_the_context_is_context_full(self):
        self.run_graph([end("sphere", 9000, 10), end("vtkSphereSource"),
                        end("pass\nok")])
        self.assertEqual(self.cell()["outcomes"]["context_full"], 1)

    def test_a_sum_over_several_calls_is_not_context_full(self):
        # Each call is far below the context size; the work node's sum is not.
        self.run_graph([end("sphere"),
                        use("read_file", tin=5000,
                            path="vtkSphereSource.html"),
                        end("vtkSphereSource", 5000), end("pass\nok")])
        cell = self.cell()
        self.assertEqual(cell["outcomes"]["context_full"], 0)
        self.assertEqual(cell["outcomes"]["answer"], 1)


class GraphCodeAccountingTests(CodeRunnerBase):
    def test_edits_test_runs_and_tokens_of_a_graph_code_run_are_counted(self):
        self.write_script("code-d", [
            end("value"),
            edit("a.py", "VALUE = 1", "VALUE = 2"),
            use("run_test"), end("Fixed."), end("pass\nok")])
        proc = self.run_code(tools="keyword", run_id="g",
                             extra=("--tasks", "code-d", "--agent", "graph"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cell = self.report_json(self.run_dir("g"))["total"]["keyword/off"]
        self.assertEqual(cell["correct"], 1)
        self.assertEqual(cell["mean_edits"], 1)
        self.assertEqual(cell["mean_test_runs"], 1)
        self.assertEqual(cell["mean_tool_calls"], 3)  # search, edit, test
        self.assertEqual(cell["mean_input_tokens"], 500)
        self.assertEqual(cell["mean_output_tokens"], 50)


if __name__ == "__main__":
    unittest.main()
