"""Tests for the oracle tool condition, the cloud model through the
measurement runner, the cost estimate and cap, and the cost columns of the
report.

They check outside behaviour only: the commands
`python eval/run_agent.py` and `python eval/report_runs.py`, their exit codes,
output, the run-log files and the report. No real network call is made:

- the model is the fake provider (script of turns) wherever possible;
- the cloud path runs against a stub `anthropic` package that is put first on
  PYTHONPATH of the runner and its child processes; the stub records the
  arguments it receives in a file and answers with fixed token counts.

What the tests rely on:

Runner options added: `--tools oracle`, `--prompt-oracle FILE`, `--effort E`
(cloud, default medium), `--max-usd N` (default 1.0), `--pilot`.
`--thinking` defaults to "on,off", and to "on" for the cloud provider, which
accepts exactly one thinking value. Cost is computed from the logged tokens
with the price of the model id (claude-haiku-5-5: 0.10 / 0.50 USD per million
input / output tokens); a model without a price has no cost. The run stops
with exit code 3 and a message naming the cap once the summed cost of the
logs in the run directory reaches the cap, checked before each run.
`--pilot` runs the first selected task, first thinking setting, repeat 1, once
per tool into <run-id>-pilot, prints an estimate line "estimate: X USD" for
the full cell set and writes it to estimate.json {"total_usd", "per_tool"}.
Run-log header: "user_message" (the text sent as the question), "provider",
and for cloud "effort", "thinking_type". Report JSON: cell "cost_usd" (None
without a price) and top-level "total_cost_usd".
"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import test_run_agent as base
from test_run_agent import ROOT, script, turn

PRICED_MODEL = "claude-haiku-5-5"


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


PLAIN_CLASS_PAGE = (ROOT / "tests" / "fixtures" / "cards" / "corpus"
                    / "vtk-class-reference" / "classvtkPlain.html")

STUB_ANTHROPIC = '''
import json
import os
from types import SimpleNamespace


class _Messages:
    def create(self, **kwargs):
        with open(os.environ["ANTHROPIC_STUB_LOG"], "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(kwargs, default=str) + "\\n")
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=os.environ.get(
                "ANTHROPIC_STUB_ANSWER", "vtkSphereSource"))],
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=int(os.environ.get("ANTHROPIC_STUB_IN", "100")),
                output_tokens=int(os.environ.get("ANTHROPIC_STUB_OUT", "10"))))


class Anthropic:
    def __init__(self, *args, **kwargs):
        self.messages = _Messages()
'''


class OracleEnv(base.Env):
    def setUp(self):
        super().setUp()
        pages = self.corpus / "vtk-class-reference"
        pages.mkdir()
        template = PLAIN_CLASS_PAGE.read_text(encoding="utf-8")
        for name, marker in (("vtkSphereSource", "SPHERE_CARD_MARKER"),
                             ("vtkConeSource", "CONE_CARD_MARKER"),
                             ("vtkCylinderSource", "CYLINDER_CARD_MARKER")):
            page = (template.replace("a plain class", marker + " a class")
                    .replace("vtkPlain", name))
            (pages / ("class%s.html" % name)).write_text(page,
                                                         encoding="utf-8")

    def header(self, task, tool, thinking="off", repeat=1, run_id="run-a"):
        name = "%s__%s__think-%s__r%d.jsonl" % (task, tool, thinking, repeat)
        return self.read(self.run_dir(run_id) / name)[0]["header"]


class OracleToolTests(OracleEnv):
    def test_message_holds_the_card_of_the_first_expected_class(self):
        proc = self.runner(tools="oracle")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        first = self.header("search-a", "oracle")["user_message"]
        self.assertTrue(first.startswith("Which class makes a sphere?"))
        self.assertIn("SPHERE_CARD_MARKER", first)
        self.assertIn("vtkSphereSource", first)
        second = self.header("search-b", "oracle")["user_message"]
        self.assertTrue(second.startswith("Which class makes a cone?"))
        self.assertIn("CONE_CARD_MARKER", second)
        # search-b lists two expected classes; only the first one is given.
        self.assertNotIn("CYLINDER_CARD_MARKER", second)
        self.assertNotIn("SPHERE_CARD_MARKER", second)

    def test_no_tools_are_offered(self):
        self.runner(tools="oracle")
        lines = self.read(self.run_dir() / "search-a__oracle__think-off__r1"
                          ".jsonl")
        self.assertEqual(self.header("search-a", "oracle")["tool"], "oracle")
        for line in lines[1:-1]:
            self.assertEqual(line["tools"], [])
        self.assertEqual(lines[-1]["outcome"], "answer")

    def test_a_tool_call_that_comes_anyway_is_refused(self):
        self.write_script("search-a", [
            turn("tool_use", [base.search_call()]),
            turn("end_turn", text="vtkSphereSource")])
        self.runner("--tasks", "search-a", tools="oracle")
        lines = self.read(self.run_dir() / "search-a__oracle__think-off__r1"
                          ".jsonl")
        self.assertTrue(lines[1]["tool_calls"][0]["result"].startswith(
            "Error"))

    def test_other_tools_get_the_plain_prompt_as_the_message(self):
        self.runner(tools="none,keyword")
        for tool in ("none", "keyword"):
            self.assertEqual(self.header("search-a", tool)["user_message"],
                             "Which class makes a sphere?")

    def test_oracle_prompt_file_is_used_and_recorded(self):
        self.runner("--tasks", "search-a", tools="none,keyword,oracle")
        want = sha256_of(ROOT / "eval" / "prompts" / "system_oracle.txt")
        h = self.header("search-a", "oracle")
        self.assertEqual(h["system_prompt"],
                         "eval/prompts/system_oracle.txt")
        self.assertEqual(h["system_prompt_sha256"], want)
        # The other conditions keep their own files.
        self.assertEqual(self.header("search-a", "none")["system_prompt"],
                         "eval/prompts/system_none.txt")
        self.assertEqual(self.header("search-a", "keyword")["system_prompt"],
                         "eval/prompts/system_tools.txt")

    def test_prompt_oracle_option(self):
        custom = self.tmp / "oracle.txt"
        custom.write_text("Custom oracle prompt.\n", encoding="utf-8")
        self.runner("--tasks", "search-a", "--prompt-oracle", str(custom),
                    tools="oracle")
        h = self.header("search-a", "oracle")
        self.assertEqual(h["system_prompt_sha256"],
                         sha256_of(custom))

    def test_missing_oracle_prompt_file_is_refused(self):
        proc = self.runner("--prompt-oracle", str(self.tmp / "nope.txt"),
                           tools="oracle")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_oracle_prompt_file_text(self):
        raw = (ROOT / "eval" / "prompts" / "system_oracle.txt").read_bytes()
        text = raw.decode("utf-8")
        self.assertNotIn(b"\r", raw)
        self.assertTrue(text.endswith("\n"))
        self.assertIn("VTK 9.7.1 in Python", text)
        self.assertIn("page", text)

    def test_missing_class_page_is_refused_before_any_run(self):
        (self.corpus / "vtk-class-reference"
         / "classvtkConeSource.html").unlink()
        proc = self.runner(tools="none,oracle")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("search-b", proc.stderr)
        self.assertIn("vtkConeSource", proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_page_that_is_no_class_page_is_refused(self):
        (self.corpus / "vtk-class-reference"
         / "classvtkConeSource.html").write_text("<html>x</html>",
                                                 encoding="utf-8")
        proc = self.runner(tools="oracle")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("vtkConeSource", proc.stderr)

    def test_missing_class_page_does_not_matter_without_oracle(self):
        (self.corpus / "vtk-class-reference"
         / "classvtkConeSource.html").unlink()
        proc = self.runner(tools="none")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_report_has_an_oracle_cell(self):
        self.runner(tools="none,oracle")
        total = self.report_json()["total"]
        self.assertEqual(total["oracle/off"]["n"], 2)
        keys = list(total)
        self.assertLess(keys.index("none/off"), keys.index("oracle/off"))


class CostTests(OracleEnv):
    """Cost from the logged tokens with the price of a priced model id. The
    fake provider plays the turns; the model id is only a name."""

    def priced(self, tokens_in, *extra, tools="none", **kw):
        self.write_script("default", [turn("end_turn", text="vtkSphereSource",
                                           tin=tokens_in, tout=0)])
        return self.runner("--model", PRICED_MODEL, *extra, tools=tools,
                           **kw)

    def test_pilot_runs_one_per_tool_and_prints_the_estimate(self):
        # 100000 input tokens = 0.01 USD per run at 0.10 USD per million.
        proc = self.priced(100000, "--pilot", "--tasks", "search-a,search-b",
                           tools="none,oracle", repeats="3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        pilot = self.run_dir("run-a-pilot")
        names = sorted(p.name for p in pilot.glob("*.jsonl"))
        self.assertEqual(names, ["search-a__none__think-off__r1.jsonl",
                                 "search-a__oracle__think-off__r1.jsonl"])
        self.assertFalse(self.run_dir().exists())
        # Full set: 2 tasks x 1 thinking x 3 repeats x 2 tools = 12 runs.
        self.assertIn("estimate: 0.1200 USD", proc.stdout)
        data = json.loads((pilot / "estimate.json").read_text(
            encoding="utf-8"))
        self.assertAlmostEqual(data["total_usd"], 0.12, places=6)
        self.assertEqual(set(data["per_tool"]), {"none", "oracle"})

    def test_pilot_uses_output_tokens_and_the_first_selected_task(self):
        self.write_script("search-b", [turn("end_turn", text="x", tin=0,
                                            tout=1000000)])
        proc = self.runner("--model", PRICED_MODEL, "--pilot", "--tasks",
                           "search-b,search-a", tools="none", repeats="2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        names = [p.name for p in self.run_dir("run-a-pilot").glob("*.jsonl")]
        self.assertEqual(names, ["search-b__none__think-off__r1.jsonl"])
        # 0.50 USD per run x (2 tasks x 2 repeats) = 2.00 USD.
        self.assertIn("estimate: 2.0000 USD", proc.stdout)

    def test_pilot_warns_when_the_estimate_is_over_the_cap(self):
        proc = self.priced(5000000, "--pilot", "--max-usd", "1.0",
                           tools="none", repeats="3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("cap", proc.stdout.lower())
        self.assertIn("exceeds", proc.stdout.lower())

    def test_pilot_of_an_unpriced_model_says_so(self):
        proc = self.runner("--pilot", "--tasks", "search-a", tools="none")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("no price", proc.stdout.lower())

    def test_pilot_still_needs_an_approved_entry(self):
        proc = self.priced(1, "--pilot", prereg="R-02")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(self.run_dir("run-a-pilot").exists())

    def test_cap_stops_the_run_once_the_cost_reaches_it(self):
        # 0.05 USD per run, cap 0.12: runs 1-3 happen (0.15 >= 0.12 after
        # the third), the fourth does not.
        proc = self.priced(500000, "--max-usd", "0.12", "--tasks",
                           "search-a,search-b", tools="none,oracle")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertIn("cap", proc.stderr.lower())
        self.assertEqual(len(self.logs()), 3)

    def test_cap_stops_exactly_at_the_cap(self):
        proc = self.priced(500000, "--max-usd", "0.10", "--tasks",
                           "search-a,search-b", tools="none,oracle")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertEqual(len(self.logs()), 2)

    def test_default_cap_is_one_usd(self):
        # 0.40 USD per run: after 3 runs 1.20 USD >= 1.0.
        proc = self.priced(4000000, "--tasks", "search-a,search-b",
                           tools="none,oracle")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertEqual(len(self.logs()), 3)

    def test_below_the_cap_everything_runs(self):
        proc = self.priced(100000, "--max-usd", "1.0", "--tasks",
                           "search-a,search-b", tools="none,oracle")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.logs()), 4)

    def test_resume_counts_the_cost_already_logged(self):
        self.priced(500000, "--max-usd", "0.12", "--tasks",
                    "search-a,search-b", tools="none,oracle")
        before = {p.name: p.read_bytes() for p in self.logs()}
        proc = self.priced(500000, "--max-usd", "0.12", "--resume",
                           "--tasks", "search-a,search-b",
                           tools="none,oracle")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in self.logs()},
                         before)
        # With a higher cap the missing cell is run.
        proc = self.priced(500000, "--max-usd", "1.0", "--resume",
                           "--tasks", "search-a,search-b",
                           tools="none,oracle")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.logs()), 4)

    def test_a_model_without_a_price_is_never_stopped(self):
        self.write_script("default", [turn("end_turn", text="vtkSphereSource",
                                           tin=900000000, tout=900000000)])
        proc = self.runner("--max-usd", "0.01", tools="none,oracle")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.logs()), 4)

    def test_report_has_cost_per_cell_and_in_total(self):
        self.write_script("default", [turn("end_turn", text="vtkSphereSource",
                                           tin=1000000, tout=2000000)])
        proc = self.runner("--model", PRICED_MODEL, "--max-usd", "100",
                           tools="none,oracle")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = self.report_json()
        # One run: 1M in x 0.10 + 2M out x 0.50 = 1.10 USD; 2 tasks per cell.
        self.assertAlmostEqual(data["total"]["none/off"]["cost_usd"], 2.2,
                               places=6)
        self.assertAlmostEqual(data["total"]["oracle/off"]["cost_usd"], 2.2,
                               places=6)
        self.assertAlmostEqual(data["total_cost_usd"], 4.4, places=6)
        self.assertAlmostEqual(
            data["per_task"]["search-a"]["none/off"]["cost_usd"], 1.1,
            places=6)
        text = self.report().stdout
        self.assertIn("cost", text.lower())
        self.assertIn("4.40", text)

    def test_report_cost_is_empty_for_a_model_without_a_price(self):
        self.runner(tools="none")
        data = self.report_json()
        self.assertIsNone(data["total"]["none/off"]["cost_usd"])
        self.assertIsNone(data["total_cost_usd"])


class CloudEnv(OracleEnv):
    def setUp(self):
        super().setUp()
        stub = self.tmp / "stub" / "anthropic"
        stub.mkdir(parents=True)
        (stub / "__init__.py").write_text(STUB_ANTHROPIC, encoding="utf-8")
        self.stub_log = self.tmp / "stub-calls.jsonl"
        self.env["PYTHONPATH"] = str(self.tmp / "stub")
        self.env["ANTHROPIC_API_KEY"] = "key-for-tests-only"
        self.env["ANTHROPIC_STUB_LOG"] = str(self.stub_log)

    def cloud(self, *extra, run_id="run-a", tools="none", repeats="1",
              provider="cloud", **kw):
        cmd = [sys.executable, str(base.RUNNER), "--prereg", "R-01",
               "--prereg-file", str(self.prereg), "--tasks-file",
               str(self.tasks), "--provider", provider, "--corpus",
               str(self.corpus), "--runs-dir", str(self.runs), "--run-id",
               run_id, "--tools", tools, "--repeats", repeats, "--timeout",
               "120", *extra]
        self.proc = base.subprocess.run(
            cmd, cwd=str(ROOT), env=kw.get("env", self.env),
            capture_output=True, text=True, timeout=600)
        return self.proc

    def stub_calls(self):
        if not self.stub_log.exists():
            return []
        return [json.loads(ln) for ln in
                self.stub_log.read_text(encoding="utf-8").splitlines()
                if ln.strip()]


class CloudRunTests(CloudEnv):
    def test_header_has_model_thinking_and_effort_instead_of_a_digest(self):
        proc = self.cloud()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        h = self.header("search-a", "none", thinking="on")
        self.assertEqual(h["provider"], "cloud")
        self.assertEqual(h["model"], PRICED_MODEL)
        self.assertEqual(h["thinking"], "on")
        self.assertEqual(h["thinking_type"], "adaptive")
        self.assertEqual(h["effort"], "medium")
        self.assertIsNone(h["model_digest"])
        self.assertIsNone(h["ollama_version"])
        self.assertIsNone(h["temperature"])
        self.assertIsNone(h["seed"])
        self.assertEqual(h["vtk_version"], "9.7.1")
        self.assertEqual(h["price_usd_per_million"], [0.10, 0.50])

    def test_default_is_one_thinking_setting_on(self):
        self.cloud(repeats="2")
        names = sorted(p.name for p in self.logs())
        self.assertEqual(len(names), 4, names)
        self.assertTrue(all("__think-on__" in n for n in names), names)

    def test_effort_option_is_passed_and_recorded(self):
        self.cloud("--effort", "high")
        self.assertEqual(self.header("search-a", "none", "on")["effort"],
                         "high")
        self.assertEqual(self.stub_calls()[0]["output_config"],
                         {"effort": "high"})

    def test_request_has_adaptive_thinking_and_no_sampling_arguments(self):
        proc = self.cloud("--thinking", "on", tools="none,oracle")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self.stub_calls()
        self.assertEqual(len(calls), 4)
        for call in calls:
            self.assertEqual(call["model"], PRICED_MODEL)
            self.assertEqual(call["thinking"], {"type": "adaptive"})
            self.assertEqual(call["output_config"], {"effort": "medium"})
            for forbidden in ("temperature", "seed", "top_p", "top_k"):
                self.assertNotIn(forbidden, call)
            self.assertNotIn("tools", call)  # none and oracle: no tools

    def test_thinking_off_is_sent_as_disabled(self):
        self.cloud("--thinking", "off")
        self.assertEqual(self.stub_calls()[0]["thinking"],
                         {"type": "disabled"})
        self.assertEqual(self.header("search-a", "none", "off")
                         ["thinking_type"], "disabled")

    def test_oracle_message_reaches_the_cloud_model(self):
        self.cloud("--tasks", "search-a", tools="oracle")
        call = self.stub_calls()[0]
        user = [m for m in call["messages"] if m["role"] == "user"]
        self.assertEqual(len(user), 1)
        self.assertIn("SPHERE_CARD_MARKER", user[0]["content"])
        self.assertIn("VTK 9.7.1 in Python", call["system"])
        self.assertNotIn("tools", call)

    def test_keyword_tool_sends_the_two_tool_definitions(self):
        self.cloud("--tasks", "search-a", tools="keyword")
        names = sorted(t["name"] for t in self.stub_calls()[0]["tools"])
        self.assertEqual(names, ["read_file", "search_docs"])

    def test_two_thinking_values_are_refused(self):
        proc = self.cloud("--thinking", "on,off")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_temperature_is_refused_on_cloud(self):
        proc = self.cloud("--temperature", "0.3")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("temperature", proc.stderr)
        self.assertEqual(self.stub_calls(), [])

    def test_model_without_a_price_is_refused(self):
        proc = self.cloud("--model", "claude-unpriced-test")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("price", proc.stderr)
        self.assertEqual(self.stub_calls(), [])

    def test_missing_key_is_refused_before_any_run(self):
        env = dict(self.env)
        env.pop("ANTHROPIC_API_KEY")
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
        proc = self.cloud(env=env)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("ANTHROPIC_API_KEY", proc.stderr)
        self.assertFalse(self.run_dir().exists())

    def test_big_turn_is_not_context_full_on_cloud(self):
        self.env["ANTHROPIC_STUB_IN"] = "8000"
        self.env["ANTHROPIC_STUB_OUT"] = "500"
        self.cloud("--tasks", "search-a")
        cell = self.report_json()["total"]["none/on"]
        self.assertEqual(cell["outcomes"]["answer"], 1)
        self.assertEqual(cell["outcomes"]["context_full"], 0)

    def test_cost_in_the_report_and_the_cap_on_cloud(self):
        # 1M in + 0 out = 0.10 USD per run; cap 0.25 stops after 3 runs.
        self.env["ANTHROPIC_STUB_IN"] = "1000000"
        self.env["ANTHROPIC_STUB_OUT"] = "0"
        proc = self.cloud("--max-usd", "0.25", "--tasks",
                          "search-a,search-b", tools="none,oracle")
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertEqual(len(self.logs()), 3)
        data = self.report_json()
        self.assertAlmostEqual(data["total_cost_usd"], 0.30, places=6)

    def test_report_names_the_cloud_settings(self):
        self.cloud("--tasks", "search-a")
        run = self.report_json()["run"]
        self.assertEqual(run["provider"], "cloud")
        self.assertEqual(run["effort"], "medium")
        self.assertEqual(run["thinking_type"], "adaptive")
        text = self.report().stdout
        self.assertIn("effort medium", text)
        self.assertIn("adaptive", text)

    def test_cloud_pilot_prints_an_estimate(self):
        self.env["ANTHROPIC_STUB_IN"] = "1000000"
        self.env["ANTHROPIC_STUB_OUT"] = "0"
        proc = self.cloud("--pilot", "--tasks", "search-a,search-b",
                          tools="none,oracle", repeats="3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(self.stub_calls()), 2)
        # 0.10 USD per run x 2 tasks x 3 repeats x 2 tools = 1.20 USD.
        self.assertIn("estimate: 1.2000 USD", proc.stdout)


if __name__ == "__main__":
    unittest.main()
