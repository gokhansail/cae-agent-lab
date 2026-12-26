"""Tests for the test sandbox with a real Docker engine.

Not part of the main suite (`discover -s tests` does not see this folder).
Own command, from the repository root:

    uv run --python 3.12 python -m unittest discover -s docker_tests -v

Needed: a running Docker engine, the sandbox image of eval/sandbox/ (how to
build it: the header of eval/sandbox/Dockerfile) and the bracket data in eval/data/ (see
eval/DATA.md). Anything missing makes these tests FAIL; nothing is skipped.

Only outside behaviour is used: `python -m caeagent ask --sandbox docker` and
`python eval/run_agent.py --sandbox host|docker` with the fake provider, their
logs, and `docker ps`. The container times of the time-limited code tasks
are printed to stderr.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
TASKS_FILE = EVAL / "tasks.toml"
CORPUS = ROOT / "tests" / "fixtures" / "caeagent" / "corpus"
SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
SECRETS = {"ANTHROPIC_API_KEY": "SANDBOX_FAKE_SECRET_1",
           "MY_SERVICE_TOKEN": "SANDBOX_FAKE_SECRET_2",
           "other_secret": "SANDBOX_FAKE_SECRET_3",
           "Db_Password": "SANDBOX_FAKE_SECRET_4"}


def clean_env(**extra):
    """The environment without real secrets and without the fake docker."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().endswith(SECRET_SUFFIXES)}
    env.pop("CAEAGENT_DOCKER", None)
    env.update(extra)
    return env


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          timeout=120)


def containers():
    done = docker("ps", "-aq", "--no-trunc")
    assert done.returncode == 0, done.stderr
    return set(done.stdout.split())


def setUpModule():
    try:
        done = docker("version", "--format", "{{.Server.Version}}")
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("Docker is not available: %s" % error)
    if done.returncode != 0:
        raise RuntimeError("the Docker engine does not answer: "
                           + done.stderr.strip())
    for name in ("148.vtk", "148field.csv"):
        if not (EVAL / "data" / name).is_file():
            raise RuntimeError("bracket data missing: eval/data/%s "
                               "(run eval/fetch_data.py)" % name)


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def turn(stop_reason, calls=None, text=""):
    return {"tool_calls": calls or [], "text": text,
            "stop_reason": stop_reason, "input_tokens": 1,
            "output_tokens": 1}


def read_log(path):
    return [json.loads(x) for x in
            Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


class ReferenceSolutions(unittest.TestCase):
    """The 15 code tasks. The fake model makes the reference change: for a
    feature task the edit of [task.solution], for a defect task the reverse
    of [task.setup]. The runner then scores the project in each sandbox."""

    @classmethod
    def setUpClass(cls):
        with open(TASKS_FILE, "rb") as handle:
            cls.tasks = [t for t in tomllib.load(handle)["task"]
                         if t["type"] == "code"]
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        tmp = Path(cls._tmp.name)
        scripts = tmp / "scripts"
        scripts.mkdir()
        for task in cls.tasks:
            if "solution" in task:
                file, old, new = (task["solution"][k]
                                  for k in ("file", "old", "new"))
            else:
                file, new, old = (task["setup"][k]
                                  for k in ("file", "old", "new"))
            (scripts / (task["id"] + ".json")).write_text(json.dumps({
                "turns": [turn("tool_use", [call("edit_file", path=file,
                                                 old=old, new=new)]),
                          turn("tool_use", [call("run_test")])]
                + [turn("end_turn", text="done")] * 13}), encoding="utf-8")
        corpus = tmp / "corpus"
        shutil.copytree(CORPUS, corpus)
        (corpus / "manifest.json").write_text(json.dumps({
            "vtk-class-reference": {
                "source": "https://example.invalid/vtkDocHtml-9.7.1.tar.gz"}
        }), encoding="utf-8")
        prereg = tmp / "PREREG.md"
        prereg.write_text("## R-01 — sandbox check\n"
                          "- **Status:** approved 2026-01-01\n",
                          encoding="utf-8")
        cls.results = {}
        for sandbox in ("host", "docker"):
            proc = subprocess.run(
                [sys.executable, str(EVAL / "run_agent.py"),
                 "--prereg", "R-01", "--prereg-file", str(prereg),
                 "--provider", "fake", "--fake-script", str(scripts),
                 "--corpus", str(corpus), "--runs-dir", str(tmp / "runs"),
                 "--run-id", sandbox, "--type", "code", "--tools", "none",
                 "--thinking", "off", "--repeats", "1",
                 "--sandbox", sandbox],
                cwd=str(ROOT), env=clean_env(), capture_output=True,
                text=True, timeout=7200)
            assert proc.returncode == 0, sandbox + ": " + proc.stderr
            results = {}
            for task in cls.tasks:
                lines = read_log(tmp / "runs" / sandbox / (
                    "%s__none__think-off__r1.jsonl" % task["id"]))
                seconds = [c["test"]["seconds"] for ln in lines if "turn" in ln
                           for c in ln["tool_calls"] if c["name"] == "run_test"]
                results[task["id"]] = (lines[-1], seconds)
            cls.results[sandbox] = results
        cls.print_timing()

    @classmethod
    def print_timing(cls):
        timed = [t["id"] for t in cls.tasks
                 if "too slow:" in (EVAL / "behaviour_tests" / (
                     t["test"].split(".")[0] + ".py")).read_text(
                         encoding="utf-8")]
        sys.stderr.write("\nD-45: seconds of run_test on the reference "
                         "solution (%s)\n" % time.strftime("%Y-%m-%d"))
        for task_id in timed:
            sys.stderr.write("  %s: host %s, docker %s\n" % (
                task_id, cls.results["host"][task_id][1],
                cls.results["docker"][task_id][1]))

    def test_there_are_15_code_tasks(self):
        self.assertEqual(len(self.tasks), 15)

    def test_every_reference_solution_passes_in_docker(self):
        for task_id, (out, _) in self.results["docker"].items():
            with self.subTest(task=task_id):
                self.assertEqual(out["outcome"], "pass", out)
                self.assertTrue(out["project_imports"], out)

    def test_docker_gives_the_same_words_as_the_host(self):
        for task_id, (host, _) in self.results["host"].items():
            out = self.results["docker"][task_id][0]
            with self.subTest(task=task_id):
                for key in ("outcome", "final_test", "baseline",
                            "project_imports"):
                    self.assertEqual(out.get(key), host.get(key), key)


PROBE = r'''
import errno
import os
import socket
import time
import unittest

SUFFIXES = ('_API_KEY', '_TOKEN', '_SECRET', '_PASSWORD')


class Probe(unittest.TestCase):
    def test_in_a_container(self):
        self.assertTrue(os.path.exists('/.dockerenv'))

    def test_network(self):
        # 192.0.2.1 is a documentation address. Without a network the
        # connect fails at once as unreachable; with one it would time out.
        s = socket.socket()
        s.settimeout(5)
        with self.assertRaises(OSError) as caught:
            s.connect(('192.0.2.1', 80))
        self.assertEqual(caught.exception.errno, errno.ENETUNREACH,
                         caught.exception)

    def test_no_secret(self):
        env = dict(os.environ)
        with open('/proc/1/environ', 'rb') as handle:
            first = handle.read().decode('utf-8', 'replace')
        self.assertEqual([k for k in env if k.upper().endswith(SUFFIXES)], [])
        self.assertNotIn('SANDBOX_FAKE_SECRET', repr(env) + first)

    def test_data_is_read_only(self):
        folder = os.environ['BRACKET_DATA_DIR']
        self.assertTrue(os.path.isfile(os.path.join(folder, 'marker.txt')))
        with self.assertRaises(OSError):
            open(os.path.join(folder, 'new.txt'), 'w')
        with self.assertRaises(OSError):
            open(os.path.join(folder, 'marker.txt'), 'a')

    def test_project_is_writable(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, '..', 'base_project', 'out.txt'),
                  'w') as handle:
            handle.write('written')

    def test_hangs(self):
        time.sleep(600)
'''


class Container(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.tmp = Path(self._t.name)
        self.proj = self.tmp / "work" / "base_project"
        self.tests = self.tmp / "work" / "behaviour_tests"
        self.data = self.tmp / "data"
        for folder in (self.proj, self.tests, self.data):
            folder.mkdir(parents=True)
        (self.proj / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
        (self.tests / "probe.py").write_text(PROBE, encoding="utf-8")
        (self.data / "marker.txt").write_text("x", encoding="utf-8")

    def run_probe(self, name, test_timeout="120"):
        """The status of run_test on one probe, in docker."""
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": [
            turn("tool_use", [call("run_test")])]
            + [turn("end_turn", text="done")] * 14}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        proc = subprocess.run(
            [sys.executable, "-m", "caeagent", "ask", "Check.",
             "--provider", "fake", "--fake-script", str(script),
             "--search", "none", "--corpus", str(CORPUS),
             "--project", str(self.proj), "--tests-dir", str(self.tests),
             "--test", "probe.Probe." + name, "--data-dir", str(self.data),
             "--test-timeout", test_timeout, "--log", str(log),
             "--sandbox", "docker"],
            cwd=str(ROOT), env=clean_env(**SECRETS), capture_output=True,
            text=True, timeout=600)
        self.assertTrue(log.is_file(), proc.stderr)
        calls = [c for ln in read_log(log) if "turn" in ln
                 for c in ln["tool_calls"]]
        self.assertTrue(calls, proc.stderr)
        self.result = calls[0]["result"]
        return calls[0].get("test", {}).get("status")

    def check(self, name):
        self.assertEqual(self.run_probe(name), "pass", self.result)

    def test_the_test_runs_in_a_container(self):
        self.check("test_in_a_container")

    def test_a_network_call_fails(self):
        self.check("test_network")

    def test_no_secret_in_the_container_environment(self):
        self.check("test_no_secret")

    def test_data_is_read_only(self):
        self.check("test_data_is_read_only")
        self.assertEqual(sorted(p.name for p in self.data.iterdir()),
                         ["marker.txt"])

    def test_the_project_copy_is_writable(self):
        self.check("test_project_is_writable")
        self.assertEqual((self.proj / "out.txt").read_text(encoding="utf-8"),
                         "written")

    def test_a_hung_test_ends_at_its_limit_and_leaves_no_container(self):
        before = containers()
        started = time.perf_counter()
        status = self.run_probe("test_hangs", test_timeout="10")
        self.assertEqual(status, "timeout", self.result)
        self.assertLess(time.perf_counter() - started, 90)
        self.assertEqual(containers() - before, set())


if __name__ == "__main__":
    unittest.main()
