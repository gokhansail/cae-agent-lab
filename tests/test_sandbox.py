"""Tests for the test sandbox.

They check outside behaviour only: the commands
`python -m caeagent ask`, `python -m caeagent graph` and
`python eval/run_agent.py`, their exit codes, their logs and the docker
command lines they issue. No Docker is needed and nothing is skipped: a fake
`docker` script records every call and plays the container. It never runs the
code of the project, so a result that only the fake can give, and a marker
file that the project code never wrote, prove that nothing ran on the host.
The tests with a real engine are in docker_tests/.

Interface under test:

    --sandbox host|docker   on `ask`, `graph` and eval/run_agent.py; default
        host. With docker, run_test, the runner's final check (named test and
        baseline suite) and the runner's import check run in a container.
        The runner hands the choice to the agent process and writes it as
        "sandbox" into the header of a code run.
    CAEAGENT_DOCKER=JSON    test-only hook: a list with the command that
        replaces `docker`. A real run never sets it.
    Code in the container is started with `docker run` (or `docker container
    run`). A container that outlives its time limit is ended with `docker
    kill`, `stop` or `rm`, by the name (--name) or the id (--cidfile) it was
    started with.
    No image is downloaded: every `docker run` has `--pull never`, and
        `docker pull` is never called.
    Docker not usable (no engine, no image, no docker program) is an error of
    the infrastructure: never a test result, never a run on the host.
        `ask` and `graph` with --sandbox docker on a project check docker
        before the first model call, exit non-zero, and the last log line is
        `outcome: error` with a message.
        The runner stops: it exits non-zero, names docker on stderr and starts
        no further cell. The affected cell gets no outcome line, so --resume
        runs it again.
    --resume with another --sandbox than the code runs already in the run
        folder is refused and the logs stay as they are. A header without
        "sandbox" counts as host.
    The header of a docker code run names the image in "sandbox_image".
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_code_tasks import CodeRunnerBase, ROOT, tcall  # noqa: E402
from test_graph import GraphCase, end, use  # noqa: E402
from test_run_agent import turn  # noqa: E402

SECRETS = {"ANTHROPIC_API_KEY": "SANDBOX_FAKE_SECRET_1",
           "MY_SERVICE_TOKEN": "SANDBOX_FAKE_SECRET_2",
           "other_secret": "SANDBOX_FAKE_SECRET_3",
           "Db_Password": "SANDBOX_FAKE_SECRET_4"}
SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
TEST_REF = "test_val.Checks.test_value"
# A test time limit that ends a hung container. The fake docker is a Python
# process: it must have started and logged its call before the limit ends it,
# which takes many seconds on a loaded machine.
HANG_LIMIT_S = "30"

# The fake docker. LOG and MODE are written into the file, so they do not
# depend on the environment that the caller gives to docker.
FAKE_DOCKER = r'''
import json, os, sys, time

LOG = %(log)r
MODE = %(mode)r
TRIP = %(trip)r  # once this file exists, the engine is down
if TRIP and os.path.exists(TRIP):
    MODE = "down"
argv = sys.argv[1:]
rest = argv[1:] if argv[:1] == ["container"] else argv
sub = rest[0] if rest else ""
passed = {}
for i, a in enumerate(argv[:-1]):
    if a in ("-e", "--env") and "=" not in argv[i + 1]:
        passed[argv[i + 1]] = os.environ.get(argv[i + 1])
with open(LOG, "a", encoding="utf-8") as f:
    f.write(json.dumps({"sub": sub, "argv": argv, "passed": passed}) + "\n")

if MODE == "down":
    sys.stderr.write("Cannot connect to the Docker daemon. Is the docker "
                     "daemon running?\n")
    sys.exit(1)
if MODE == "noimage":
    if sub == "run":
        sys.stderr.write("docker: Error response from daemon: No such image."
                         "\nUnable to find image locally\n")
        sys.exit(125)
    if sub in ("image", "inspect", "images"):
        sys.stderr.write("Error: No such image\n")
        sys.exit(1)
if sub != "run":
    if sub in ("image", "inspect", "images"):
        image = "sha256:" + "ab" * 32
        if "-q" in argv or "--quiet" in argv or any(
                a == "-f" or a.startswith("--format") for a in argv):
            print(image)
        else:
            print(json.dumps([{"Id": image, "RepoDigests": [],
                               "Config": {}}]))
    sys.exit(0)
if MODE == "dies":  # the engine answered so far and is gone now
    sys.stderr.write("Cannot connect to the Docker daemon. Is the docker "
                     "daemon running?\n")
    sys.exit(1)

for i, a in enumerate(argv):
    path = None
    if a == "--cidfile":
        path = argv[i + 1]
    elif a.startswith("--cidfile="):
        path = a.split("=", 1)[1]
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write("fakecontainerid")

line = " ".join(argv)
if "unittest" not in line:  # the import check, or a check of docker itself
    mounted = any(a == "--mount" or a.startswith(("-v", "--volume",
                                                  "--mount=")) for a in argv)
    if MODE == "import_fail" and mounted:
        sys.stderr.write("ImportError: SANDBOX_IMPORT_MARKER\n")
        sys.exit(1)
    sys.exit(0)

if MODE == "hang":
    time.sleep(600)
ran = "\n" + "-" * 70 + "\nRan 1 test in 0.001s\n\n"
if MODE in ("pass", "import_fail"):
    sys.stderr.write("." + ran + "OK\n")
    sys.exit(0)
if MODE == "fail":
    sys.stderr.write("AssertionError: SANDBOX_FAIL_MARKER" + ran
                     + "FAILED (failures=1)\n")
elif MODE == "too_slow":
    sys.stderr.write("AssertionError: too slow: SANDBOX_SLOW_MARKER" + ran
                     + "FAILED (failures=1)\n")
elif MODE == "broken":
    sys.stderr.write("ERROR: x (unittest.loader._FailedTest.x)" + ran
                     + "FAILED (errors=1)\n")
sys.exit(1)
'''


# --- reading docker command lines -------------------------------------------

def is_run(call):
    return call["sub"] == "run"


def option_values(argv, *names):
    out = []
    for i, a in enumerate(argv):
        for name in names:
            if a == name and i + 1 < len(argv):
                out.append(argv[i + 1])
            elif a.startswith(name + "="):
                out.append(a[len(name) + 1:])
    return out


def mounts(argv):
    """[(host source, container target, read only)] of one `run` call."""
    specs = []
    for i, a in enumerate(argv):
        if a in ("-v", "--volume") and i + 1 < len(argv):
            specs.append(argv[i + 1])
        elif a.startswith("--volume="):
            specs.append(a.split("=", 1)[1])
        elif a.startswith("-v") and len(a) > 2 and ":" in a:
            specs.append(a[2:])
    out = []
    for spec in specs:
        if ":" not in spec:
            continue  # not a mount (for example `-v` of unittest)
        head, _, last = spec.rpartition(":")
        flags = last.split(",")
        read_only = False
        if set(flags) <= {"ro", "rw", "z", "Z", "cached", "delegated",
                          "consistent"}:
            read_only = "ro" in flags
            head, _, last = head.rpartition(":")
        out.append((head, last, read_only))
    for spec in option_values(argv, "--mount"):
        fields = dict((p.split("=", 1) + ["true"])[:2]
                      for p in spec.split(","))
        read_only = any(fields.get(k) in ("true", "1")
                        for k in ("ro", "readonly"))
        out.append((fields.get("source") or fields.get("src") or "",
                    fields.get("target") or fields.get("dst")
                    or fields.get("destination") or "", read_only))
    return out


def norm(path):
    return Path(os.path.normcase(str(Path(path).resolve())))


def within(path, folder):
    return norm(path).is_relative_to(norm(folder))


def add_subfolder(data):
    """A folder inside the data folder, like runs/ and corpus/ of eval/data."""
    (data / "runs").mkdir()
    (data / "runs" / "earlier.jsonl").write_text("{}\n", encoding="utf-8")


def clean_env(**extra):
    """The environment without the real secrets of this machine."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().endswith(SECRET_SUFFIXES)}
    env.pop("CAEAGENT_DOCKER", None)
    env.update(extra)
    return env


def marked(marker):
    """A line of Python that leaves a file behind where it runs."""
    return "open(%r, 'w').close()\n" % str(marker)


class FakeDocker:
    """Mixed into a test case that has self.tmp."""

    def fake(self, mode, trip=""):
        """Install a fake docker; returns the value of CAEAGENT_DOCKER."""
        self.docker_log = self.tmp / "docker.jsonl"
        if self.docker_log.exists():
            self.docker_log.unlink()
        if mode == "missing":
            return json.dumps([str(self.tmp / "no-such-docker")])
        script = self.tmp / "fake_docker.py"
        script.write_text(FAKE_DOCKER % {"log": str(self.docker_log),
                                         "mode": mode, "trip": str(trip)},
                          encoding="utf-8")
        return json.dumps([sys.executable, str(script)])

    def docker_calls(self):
        if not self.docker_log.is_file():
            return []
        return [json.loads(x) for x in
                self.docker_log.read_text(encoding="utf-8").splitlines()]

    def docker_runs(self):
        return [c for c in self.docker_calls() if is_run(c)]

    def unittest_runs(self):
        return [c for c in self.docker_runs()
                if "unittest" in " ".join(c["argv"])]

    def assert_no_download(self):
        self.assertTrue(self.docker_runs(), "docker run was never called")
        for c in self.docker_runs():
            self.assertEqual(option_values(c["argv"], "--pull"), ["never"],
                             c["argv"])
        self.assert_no_pull()

    def assert_no_pull(self):
        for c in self.docker_calls():
            self.assertNotEqual(c["sub"], "pull", c["argv"])
            self.assertNotEqual(c["argv"][:2], ["image", "pull"])

    def assert_network_off(self):
        self.assertTrue(self.docker_runs(), "docker run was never called")
        for c in self.docker_runs():
            self.assertEqual(
                option_values(c["argv"], "--network", "--net"), ["none"],
                c["argv"])

    def assert_no_secret(self):
        self.assertTrue(self.docker_calls())
        for c in self.docker_calls():
            line = " ".join(c["argv"]).upper()
            self.assertNotIn("--ENV-FILE", line)
            for name, value in SECRETS.items():
                self.assertNotIn(name.upper(), line)
                self.assertNotIn(value, line)
                self.assertNotIn(value, c["passed"].values())

    def assert_container_ended(self):
        """The hung container was stopped or removed by name or id."""
        calls = self.docker_calls()
        first = next((c for c in calls
                      if is_run(c) and "unittest" in " ".join(c["argv"])), None)
        self.assertIsNotNone(first, "the fake docker logged no test run")
        handles = option_values(first["argv"], "--name")
        if option_values(first["argv"], "--cidfile"):
            handles.append("fakecontainerid")
        self.assertTrue(handles, "the container has no name and no cidfile: "
                        "it cannot be stopped " + str(first["argv"]))
        ended = [c for c in calls[calls.index(first) + 1:]
                 if c["sub"] in ("kill", "stop", "rm")
                 and set(handles) & set(c["argv"])]
        self.assertTrue(ended, "the hung container was left running")

    def assert_only_data_files(self, data):
        """Each run with mounts gives marker.txt of the data folder, read-only,
        under BRACKET_DATA_DIR, and neither the folder nor what is around or
        below it."""
        runs = [c["argv"] for c in self.docker_runs() if mounts(c["argv"])]
        self.assertTrue(runs, "docker run was never called with a mount")
        for argv in runs:
            found = mounts(argv)
            for source, _, _ in found:
                self.assertFalse(within(data, source),
                                 "mounts the data folder or above: " + source)
                self.assertFalse(within(source, data / "runs"),
                                 "mounts the subfolder: " + source)
            folder = [v.split("=", 1)[1]
                      for v in option_values(argv, "-e", "--env")
                      if v.startswith("BRACKET_DATA_DIR=")]
            self.assertEqual(len(folder), 1, argv)
            marker = [m for m in found
                      if norm(m[0]) == norm(data / "marker.txt")]
            self.assertEqual(len(marker), 1, "the data file is not mounted")
            self.assertEqual(marker[0][1], folder[0] + "/marker.txt")
            self.assertTrue(marker[0][2], "the data file is writable")

    def assert_nothing_left(self):
        """Every container is removed, by --rm or by a later `rm`."""
        removed = {a for c in self.docker_calls() if c["sub"] == "rm"
                   for a in c["argv"]}
        for c in self.docker_runs():
            if "--rm" not in c["argv"]:
                self.assertTrue(
                    set(option_values(c["argv"], "--name")) & removed,
                    "container neither --rm nor removed: %s" % c["argv"])


class AskCase(FakeDocker, unittest.TestCase):
    """`caeagent ask --project` on a project whose code leaves marker files."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.tmp = Path(self._t.name)
        self.proj = self.tmp / "work" / "base_project"
        self.tests = self.tmp / "work" / "behaviour_tests"
        self.data = self.tmp / "data"  # not under work/: mounted on its own
        for folder in (self.proj, self.tests, self.data):
            folder.mkdir(parents=True)
        self.marker = self.tmp / "ran_on_host"
        (self.proj / "a.py").write_text(marked(self.marker) + "VALUE = 2\n",
                                        encoding="utf-8")
        (self.tests / "test_val.py").write_text(
            "import os\nimport sys\nimport unittest\n\n"
            + marked(self.marker) +
            "sys.path.insert(0, os.path.join(os.path.dirname("
            "os.path.abspath(__file__)), '..', 'base_project'))\n\n\n"
            "class Checks(unittest.TestCase):\n"
            "    def test_value(self):\n"
            "        import a\n"
            "        self.assertEqual(a.VALUE, 2)\n", encoding="utf-8")
        self.corpus = ROOT / "tests" / "fixtures" / "caeagent" / "corpus"

    def ask(self, mode, sandbox="docker", test_timeout="60", env=None,
            turns=None):
        turns = turns or [turn("tool_use", [tcall("run_test")]),
                          turn("end_turn", text="done")] \
            + [turn("end_turn", text="done")] * 20
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        if log.exists():
            log.unlink()
        cmd = [sys.executable, "-m", "caeagent", "ask", "Fix it.",
               "--provider", "fake", "--fake-script", str(script),
               "--search", "none", "--corpus", str(self.corpus),
               "--project", str(self.proj), "--tests-dir", str(self.tests),
               "--test", TEST_REF, "--data-dir", str(self.data),
               "--test-timeout", test_timeout, "--log", str(log)]
        if sandbox:
            cmd += ["--sandbox", sandbox]
        run_env = clean_env(CAEAGENT_DOCKER=self.fake(mode), **(env or {}))
        started = time.perf_counter()
        self.proc = subprocess.run(cmd, cwd=str(ROOT), env=run_env,
                                   capture_output=True, text=True,
                                   timeout=300)
        self.elapsed = time.perf_counter() - started
        self.lines = [json.loads(x) for x in
                      log.read_text(encoding="utf-8").splitlines()] \
            if log.is_file() else []
        return self.proc

    def run_test_calls(self):
        return [c for ln in self.lines if "turn" in ln
                for c in ln["tool_calls"] if c["name"] == "run_test"]

    def result_of_run_test(self):
        self.assertTrue(self.run_test_calls(), self.proc.stderr)
        return self.run_test_calls()[0]


class HostIsTheDefault(AskCase):
    def test_without_the_option_the_test_runs_on_the_host(self):
        self.ask("down", sandbox=None)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.result_of_run_test()["test"]["status"], "pass")
        self.assertTrue(self.marker.exists())
        self.assertEqual(self.docker_calls(), [])

    def test_sandbox_host_runs_on_the_host(self):
        self.ask("down", sandbox="host")
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertTrue(self.marker.exists())
        self.assertEqual(self.docker_calls(), [])

    def test_an_unknown_value_is_refused(self):
        self.ask("pass", sandbox="podman")
        self.assertEqual(self.proc.returncode, 2)
        self.assertNotIn("Traceback", self.proc.stderr)
        self.assertIn("docker", self.proc.stderr)  # the choices are named
        self.assertIn("host", self.proc.stderr)
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.docker_calls(), [])


class AskInDocker(AskCase):
    def word(self, mode, **kw):
        self.ask(mode, **kw)
        call = self.result_of_run_test()
        self.assertFalse(self.marker.exists(), "code ran on the host")
        self.assertTrue(self.docker_runs(), "docker run was never called")
        self.assertTrue(call["result"].startswith(call["test"]["status"]),
                        call["result"])
        return call["test"]["status"], call["result"]

    def test_pass(self):
        self.assertEqual(self.word("pass")[0], "pass")
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_fail_shows_the_output_of_the_container(self):
        status, result = self.word("fail")
        self.assertEqual(status, "fail")
        self.assertIn("SANDBOX_FAIL_MARKER", result)

    def test_too_slow(self):
        self.assertEqual(self.word("too_slow")[0], "too_slow")

    def test_broken(self):
        self.assertEqual(self.word("broken")[0], "broken")

    def test_the_named_test_is_what_docker_is_asked_to_run(self):
        self.word("pass")
        self.assertIn(TEST_REF, " ".join(self.unittest_runs()[0]["argv"]))
        self.assert_nothing_left()

    def test_the_network_is_off(self):
        self.word("pass")
        self.assert_network_off()

    def test_no_image_is_downloaded(self):
        self.word("pass")
        self.assert_no_download()

    def test_no_secret_on_the_docker_command_line(self):
        self.word("pass", env=SECRETS)
        self.assert_no_secret()

    def test_data_is_read_only_and_the_project_is_writable(self):
        (self.data / "marker.txt").write_text("x", encoding="utf-8")
        self.word("pass")
        found = mounts(self.unittest_runs()[0]["argv"])
        self.assertTrue(found, self.unittest_runs()[0]["argv"])
        for source, _, _ in found:
            self.assertTrue(os.path.isabs(source), source)
        data = [m for m in found if within(m[0], self.data)]
        self.assertTrue(data, "the data folder is not mounted")
        for source, _, read_only in found:
            if within(source, self.data) or within(self.data, source):
                self.assertTrue(read_only, "data is writable via " + source)
        project = [m for m in found if within(self.proj, m[0])]
        self.assertTrue(project, "the project is not mounted")
        self.assertTrue(any(not m[2] for m in project),
                        "the project is read-only")
        self.assertTrue([m for m in found if within(self.tests, m[0])],
                        "the tests are not mounted")

    def test_only_the_files_of_the_data_folder_are_mounted(self):
        (self.data / "marker.txt").write_text("x", encoding="utf-8")
        add_subfolder(self.data)
        self.word("pass")
        self.assert_only_data_files(self.data)

    def test_a_hung_container_ends_at_the_time_limit_and_is_stopped(self):
        status, result = self.word("hang", test_timeout=HANG_LIMIT_S)
        self.assertEqual(status, "timeout", result)
        self.assertLess(self.elapsed, 240)  # the container sleeps 600 s
        self.assert_container_ended()


class AskWithoutDocker(AskCase):
    def check_error(self, mode, turns=None):
        self.ask(mode, turns=turns)
        self.assertNotEqual(self.proc.returncode, 0, self.proc.stdout)
        self.assertNotIn("Traceback", self.proc.stderr)
        self.assertTrue(self.lines, self.proc.stderr)  # an outcome line
        self.assertEqual(self.lines[-1]["outcome"], "error")
        self.assertTrue(self.lines[-1].get("message"))
        self.assertIn("outcome: error", self.proc.stderr)
        self.assertFalse(self.marker.exists(), "fell back to the host")
        for call in self.run_test_calls():  # never reported as a test result
            self.assertNotIn(call.get("test", {}).get("status"),
                             ("pass", "fail", "too_slow", "broken",
                              "timeout"))

    def test_engine_not_running(self):
        self.check_error("down")

    def test_image_not_available(self):
        self.check_error("noimage")

    def test_docker_program_not_found(self):
        self.check_error("missing")

    def test_engine_lost_after_the_check(self):
        # `docker run` then exits 1, the same code as a failing test.
        self.check_error("dies")

    def check_before_the_model(self, mode):
        received = self.tmp / "received.jsonl"
        self.ask(mode, env={"CAEAGENT_FAKE_RECEIVED": str(received)},
                 turns=[turn("end_turn", text="done")] * 20)
        self.assertNotEqual(self.proc.returncode, 0, self.proc.stdout)
        self.assertNotIn("Traceback", self.proc.stderr)
        self.assertTrue(self.lines, self.proc.stderr)
        self.assertEqual(self.lines[-1]["outcome"], "error")
        self.assertTrue(self.lines[-1].get("message"))
        self.assertFalse([x for x in self.lines if "turn" in x])
        self.assertFalse(received.exists(), "the model was called")
        self.assertFalse(self.marker.exists())
        self.assert_no_pull()

    def test_engine_down_is_seen_before_the_first_model_call(self):
        self.check_before_the_model("down")

    def test_missing_image_is_seen_before_the_first_model_call(self):
        self.check_before_the_model("noimage")

    def test_missing_program_is_seen_before_the_first_model_call(self):
        self.check_before_the_model("missing")


class GraphSandbox(FakeDocker, GraphCase):
    def run_graph(self, mode, sandbox="docker", call_test=True):
        marker = self.tmp / "ran_on_host"
        self.marker = marker
        # VALUE = 1 makes the test fail on the host.
        proj, tests, data = self.project_fixture(marked(marker)
                                                 + "VALUE = 1\n")
        extra = ("--sandbox", sandbox) if sandbox else ()
        work = [use("run_test")] if call_test else []
        self.graph([end("value"), *work, end("done"), end("pass\nok")]
                   + [end("done")] * 5,
                   question="Fix the value.", extra=extra,
                   env={"CAEAGENT_DOCKER": self.fake(mode)},
                   project=(proj, tests, data))

    def statuses(self):
        return [c["test"]["status"] for n in self.nodes
                for c in n["tool_calls"] if c["name"] == "run_test"]

    def test_default_graph_runs_the_test_on_the_host(self):
        self.run_graph("down", sandbox=None)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.statuses(), ["fail"])
        self.assertTrue(self.marker.exists())
        self.assertEqual(self.docker_calls(), [])

    def test_docker_graph_runs_the_test_in_the_container(self):
        self.run_graph("pass")
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.statuses(), ["pass"])
        self.assertFalse(self.marker.exists(), "code ran on the host")
        self.assert_network_off()
        self.assert_no_download()

    def test_engine_down_is_seen_before_the_first_model_call(self):
        self.run_graph("down", call_test=False)
        self.assertNotEqual(self.proc.returncode, 0, self.proc.stdout)
        self.assertNotIn("Traceback", self.proc.stderr)
        self.assertEqual(self.last.get("outcome"), "error", self.proc.stderr)
        self.assertEqual(self.received, [], "the model was called")
        self.assertEqual(self.nodes, [])

    def test_engine_not_running_ends_the_graph_with_an_error(self):
        self.run_graph("down")
        self.assertNotEqual(self.proc.returncode, 0)
        self.assertNotIn("Traceback", self.proc.stderr)
        self.assertEqual(self.last.get("outcome"), "error", self.proc.stderr)
        self.assertTrue(self.last.get("message"))
        self.assertFalse(self.marker.exists(), "fell back to the host")


class RunnerSandbox(FakeDocker, CodeRunnerBase):
    """The model changes nothing: on the host the defect task must fail."""

    def setUp(self):
        super().setUp()
        self.marker = self.tmp / "ran_on_host"
        a_py = self.proj / "a.py"
        a_py.write_text(marked(self.marker) + a_py.read_text(encoding="utf-8"),
                        encoding="utf-8")
        self.write_script("code-d", [turn("end_turn", text="done")] * 20)
        for name in list(self.env):
            if name.upper().endswith(SECRET_SUFFIXES):
                del self.env[name]

    def run_sandbox(self, mode, sandbox="docker", more=(), **kw):
        self.env["CAEAGENT_DOCKER"] = self.fake(mode)
        extra = ("--tasks", "code-d", *more)
        if sandbox:
            extra += ("--sandbox", sandbox)
        proc = self.run_code(extra=extra, **kw)
        lines = self.cell("code-d")
        self.header, self.out = lines[0]["header"], lines[-1]
        return proc

    def test_default_runner_stays_on_the_host(self):
        proc = self.run_sandbox("down", sandbox=None)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.out["outcome"], "fail", self.out)
        self.assertTrue(self.marker.exists())
        self.assertEqual(self.docker_calls(), [])

    def test_default_header_says_host(self):
        self.run_sandbox("down", sandbox=None)
        self.assertEqual(self.header.get("sandbox"), "host")

    def test_header_says_docker(self):
        self.run_sandbox("pass")
        self.assertEqual(self.header.get("sandbox"), "docker")

    def test_final_check_and_import_check_run_in_the_container(self):
        proc = self.run_sandbox("pass")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.out["outcome"], "pass", self.out)
        self.assertEqual(self.out["final_test"], "pass")
        self.assertEqual(self.out["baseline"], "pass")
        self.assertTrue(self.out["project_imports"])
        self.assertFalse(self.marker.exists(), "code ran on the host")
        lines = [" ".join(c["argv"]) for c in self.docker_runs()]
        self.assert_no_download()
        self.assertTrue([x for x in lines if "test_a.Checks.test_value" in x])
        self.assertTrue([x for x in lines
                         if "unittest" in x and "discover" in x])
        self.assertTrue([c for c in self.docker_runs() if mounts(c["argv"])
                         and "unittest" not in " ".join(c["argv"])],
                        "no import check in docker")
        self.assert_network_off()
        self.assert_nothing_left()

    def test_the_runner_mounts_the_copy_not_the_original(self):
        self.run_sandbox("pass")
        self.assertTrue(self.unittest_runs())
        for c in [c for c in self.docker_runs() if mounts(c["argv"])]:
            found = mounts(c["argv"])
            writable = [m for m in found if not m[2]]
            self.assertTrue(writable, c["argv"])
            for source, _, read_only in found:
                self.assertFalse(within(source, self.proj), source)
                if within(source, self.data) or within(self.data, source):
                    self.assertTrue(read_only, "data is writable: " + source)

    def test_the_runner_mounts_only_the_files_of_the_data_folder(self):
        add_subfolder(self.data)
        self.run_sandbox("pass")
        self.assert_only_data_files(self.data)

    def test_no_secret_reaches_docker(self):
        self.env.update(SECRETS)
        self.run_sandbox("pass")
        self.assert_no_secret()

    def test_import_failure_of_the_container_is_recorded(self):
        self.run_sandbox("import_fail")
        self.assertIs(self.out.get("project_imports"), False, self.out)
        self.assertIn("SANDBOX_IMPORT_MARKER",
                      self.out["project_imports_tail"])
        self.assertFalse(self.marker.exists(), "code ran on the host")

    def test_the_result_of_the_container_is_the_score(self):
        self.run_sandbox("too_slow")
        self.assertEqual(self.out["outcome"], "too_slow", self.out)

    def test_a_hung_final_check_is_a_timeout_and_is_stopped(self):
        started = time.perf_counter()
        self.run_sandbox("hang", more=("--test-timeout", HANG_LIMIT_S),
                         timeout="600")  # the limit of the whole run
        self.assertLess(time.perf_counter() - started, 400)  # sleeps 600 s
        self.assertEqual(self.out["outcome"], "timeout", self.out)
        self.assert_container_ended()

    def test_the_header_names_the_image(self):
        self.run_sandbox("pass")
        image = self.header.get("sandbox_image")
        self.assertIsInstance(image, str, self.header)
        self.assertTrue(image.strip())

    def test_an_unknown_value_is_refused(self):
        self.env["CAEAGENT_DOCKER"] = self.fake("pass")
        proc = self.run_code(extra=("--tasks", "code-d", "--sandbox",
                                    "podman"))
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("docker", proc.stderr)
        self.assertIn("host", proc.stderr)
        self.assertFalse(self.run_dir("code-a").exists())


class RunnerCells(FakeDocker, CodeRunnerBase):
    """Two cells (the defect task, two repeats): stopping and resuming."""

    FIRST = "code-d__none__think-off__r1.jsonl"
    SECOND = "code-d__none__think-off__r2.jsonl"

    def setUp(self):
        super().setUp()
        self.marker = self.tmp / "ran_on_host"
        a_py = self.proj / "a.py"
        a_py.write_text(marked(self.marker) + a_py.read_text(encoding="utf-8"),
                        encoding="utf-8")
        self.write_script("code-d", [turn("end_turn", text="done")] * 20)

    def cells(self, mode, sandbox="docker", repeats="2", resume=False,
              trip=""):
        self.env["CAEAGENT_DOCKER"] = self.fake(mode, trip)
        extra = ("--tasks", "code-d")
        if sandbox:
            extra += ("--sandbox", sandbox)
        if resume:
            extra += ("--resume",)
        return self.run_code(extra=extra, repeats=repeats)

    def finished(self, name):
        path = self.run_dir("code-a") / name
        if not path.is_file():
            return False
        lines = self.read(path)
        return bool(lines) and "outcome" in lines[-1] \
            and "turn" not in lines[-1]

    def outcome_of(self, name):
        return self.read(self.run_dir("code-a") / name)[-1]["outcome"]

    def files(self):
        return {p.name: p.read_bytes()
                for p in self.run_dir("code-a").glob("*.jsonl")}

    def assert_stopped(self, proc):
        self.assertNotIn("unrecognized arguments", proc.stderr)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("docker", proc.stderr.lower())
        self.assertFalse(self.marker.exists(), "fell back to the host")
        self.assert_no_pull()

    def assert_resume_completes(self):
        proc = self.cells("pass", resume=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for name in (self.FIRST, self.SECOND):
            self.assertTrue(self.finished(name), name)
            self.assertEqual(self.outcome_of(name), "pass", name)
        self.assertFalse(self.marker.exists())

    def check_down_from_the_start(self, mode):
        self.assert_stopped(self.cells(mode))
        self.assertFalse(self.finished(self.FIRST))
        self.assertEqual(
            list(self.run_dir("code-a").glob("*__r2*")), [],
            "a further cell was started")
        self.assert_resume_completes()

    def test_engine_not_running_stops_the_runner(self):
        self.check_down_from_the_start("down")

    def test_image_not_available_stops_the_runner(self):
        self.check_down_from_the_start("noimage")

    def test_docker_program_not_found_stops_the_runner(self):
        self.check_down_from_the_start("missing")

    def test_engine_lost_after_the_check_stops_the_runner(self):
        self.check_down_from_the_start("dies")

    def test_engine_failing_midway_keeps_the_finished_cells(self):
        trip = self.run_dir("code-a") / self.FIRST
        self.assert_stopped(self.cells("pass", trip=trip))
        self.assertTrue(self.finished(self.FIRST))
        self.assertEqual(self.outcome_of(self.FIRST), "pass")
        self.assertFalse(self.finished(self.SECOND))
        first = trip.read_bytes()
        self.assert_resume_completes()
        self.assertEqual(trip.read_bytes(), first)

    # -- resume and the sandbox of the runs already there ---------------

    def start(self, sandbox):
        proc = self.cells("pass", sandbox=sandbox, repeats="1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self.finished(self.FIRST))

    def drop_the_sandbox_field(self):
        """Make the folder look like one written before the option."""
        path = self.run_dir("code-a") / self.FIRST
        lines = self.read(path)
        lines[0]["header"].pop("sandbox", None)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines),
                        encoding="utf-8")

    def assert_refused(self, sandbox):
        before = self.files()
        proc = self.cells("pass", sandbox=sandbox, resume=True)
        self.assertNotIn("unrecognized arguments", proc.stderr)
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertNotIn("Traceback", proc.stderr)
        for word in ("sandbox", "host", "docker"):
            self.assertIn(word, proc.stderr.lower())
        self.assertEqual(self.files(), before)

    def assert_resumes(self, sandbox):
        proc = self.cells("pass", sandbox=sandbox, resume=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self.finished(self.SECOND))

    def test_host_runs_cannot_be_resumed_with_docker(self):
        self.start("host")
        self.assert_refused("docker")

    def test_docker_runs_cannot_be_resumed_with_host(self):
        self.start("docker")
        self.assert_refused("host")
        self.assert_refused(None)  # the default is host

    def test_docker_runs_resume_with_docker(self):
        self.start("docker")
        self.assert_resumes("docker")

    def test_host_runs_resume_with_host(self):
        self.start("host")
        self.assert_resumes("host")

    def test_a_header_without_the_field_counts_as_host(self):
        self.start(None)
        self.drop_the_sandbox_field()
        self.assert_refused("docker")

    def test_a_header_without_the_field_resumes_on_the_host(self):
        self.start(None)
        self.drop_the_sandbox_field()
        self.assert_resumes(None)


if __name__ == "__main__":
    unittest.main()
