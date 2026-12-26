"""Running the behaviour tests of a project copy in a subprocess.

Used by the `run_test` tool of the agent and by the measurement runner, so
both run tests the same way. eval/verify_tasks.py keeps its own small copy of
run_unittest so that it can run alone, without this package. A test run is
one `python -m unittest ARGS` process with a timeout; its result is one of
the words below. The code under test is written by a model, so the
environment of the process has no secrets (see run_env).

With a DockerSandbox the same process runs in a container without network
(--sandbox docker). A container engine that is not usable raises SandboxError: it is an
error of the infrastructure, never a result of the code, and nothing falls
back to the host.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

PASS, FAIL, TOO_SLOW, BROKEN, TIMEOUT = (
    "pass", "fail", "too_slow", "broken", "timeout")
RAN_PATTERN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
# The behaviour tests of the time-limited tasks fail with this text in the
# assertion message; it tells a slow solution from a wrong one.
TOO_SLOW_MARKER = "too slow:"


# A variable is a secret when one "_" part of its name is one of these words.
SECRET_WORDS = frozenset((
    "KEY", "APIKEY", "TOKEN", "SECRET", "SECRETS", "PASSWORD", "PASSWD",
    "PWD", "CREDENTIAL", "CREDENTIALS"))


def is_secret_name(name):
    upper = name.upper()
    # PWD and OLDPWD alone are the shell's working folders.
    return (upper not in ("PWD", "OLDPWD")
            and not SECRET_WORDS.isdisjoint(upper.split("_")))


def run_env(data_dir):
    """The environment of a process that runs model-written code: the
    current one without keys, tokens, secrets and passwords."""
    env = {k: v for k, v in os.environ.items() if not is_secret_name(k)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if data_dir is not None:
        env["BRACKET_DATA_DIR"] = str(Path(data_dir).resolve())
    return env


# --- the container sandbox -------------------------------------------------

SANDBOXES = ("host", "docker")
IMAGE = "caeagent-sandbox:latest"  # built from eval/sandbox/Dockerfile
EXIT_SANDBOX = 4  # exit code of `caeagent` and the runner on a SandboxError
DOCKER_CALL_TIMEOUT = 60  # every docker call that is not a test run
# The tests need far less; the limit only stops a runaway allocation from
# taking the RAM of the host (16 GB, shared with the local model).
MEMORY_LIMIT = "4g"
CONTAINER_OPTIONS = (
    "--rm", "--pull", "never", "--network", "none", "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges", "--pids-limit", "512",
    "--memory", MEMORY_LIMIT, "--memory-swap", MEMORY_LIMIT,
    "--user", "1000:1000", "-e", "PYTHONDONTWRITEBYTECODE=1",
    "-e", "HOME=/tmp")


class SandboxError(Exception):
    """Docker is not usable: an error of the infrastructure."""


def _docker_command():
    # CAEAGENT_DOCKER is for the tests only: a JSON list that replaces docker.
    hook = os.environ.get("CAEAGENT_DOCKER")
    return json.loads(hook) if hook else ["docker"]


def _docker(args, timeout):
    """One docker command: (exit code, stdout bytes, stderr bytes). Output
    goes to files, not pipes, so a stuck client cannot outlive the timeout."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            done = subprocess.run(_docker_command() + list(args),
                                  stdin=subprocess.DEVNULL, stdout=out,
                                  stderr=err, env=run_env(None),
                                  timeout=timeout)
        except OSError as exc:
            raise SandboxError("docker cannot be started: %s"
                               % (exc.strerror or exc)) from exc
        out.seek(0)
        err.seek(0)
        return done.returncode, out.read(), err.read()


def _docker_error(what, stderr):
    text = stderr.decode("utf-8", errors="replace")
    return SandboxError("docker is not usable: %s: %s"
                        % (what, mask_paths(tail(text, 3))))


def image_id(image=IMAGE):
    """The id of a local image; SandboxError when docker does not answer or
    does not have the image."""
    try:
        code, out, err = _docker(
            ["image", "inspect", "--format", "{{.Id}}", image],
            DOCKER_CALL_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise SandboxError("docker did not answer within %d seconds"
                           % DOCKER_CALL_TIMEOUT) from exc
    found = out.decode("utf-8", errors="replace").strip()
    if code != 0 or not found:
        raise _docker_error("no sandbox image %s (the build command is "
                            "in the header of eval/sandbox/Dockerfile)" % image, err)
    return found


def _container_name():
    return "caeagent-" + uuid.uuid4().hex


def _remove(name):
    try:
        _docker(["rm", "--force", name], DOCKER_CALL_TIMEOUT)
    except (subprocess.TimeoutExpired, SandboxError):
        pass  # the check that follows reports an engine that is gone


def _host_markers(data):
    """Container paths as the markers mask_paths gives host paths."""
    text = data.decode("utf-8", errors="replace")
    text = re.sub(r"(?<![\w.>-])/work(?![\w.-])", "<copy>", text)
    text = re.sub(r"(?<![\w.>-])/usr/local(?=/lib/)", "<python>", text)
    return text.encode("utf-8")


class DockerSandbox:
    """Runs python in a container for one project copy. The project and the
    tests are sibling folders, mounted as siblings under /work (the project
    writable, the tests not). Of the data folder only the files directly in
    it are mounted, read-only, at /data/<name>: eval/data also holds the run
    logs and the corpus, which the code under test must not read."""

    def __init__(self, project_dir, tests_dir, data_dir, image=None):
        self.project = Path(project_dir).resolve()
        self.tests = Path(tests_dir).resolve()
        self.data = None if data_dir is None else Path(data_dir).resolve()
        self.image = image or IMAGE

    def check(self):
        """Fail early, and pin the image id for every later container."""
        if self.project.parent != self.tests.parent:
            raise SandboxError("docker sandbox: the project and tests folders "
                               "must be siblings")
        self._mounts()  # a path that cannot be mounted fails here
        self.image = image_id(self.image)

    def _mounts(self):
        mounts = [(self.project, "/work/" + self.project.name, ""),
                  (self.tests, "/work/" + self.tests.name, ",readonly")]
        options = []
        if self.data is not None:
            options = ["-e", "BRACKET_DATA_DIR=/data"]
            if self.data.is_dir():
                mounts += [(p, "/data/" + p.name, ",readonly")
                           for p in sorted(self.data.iterdir())
                           if p.is_file() and not p.is_symlink()]
        for source, target, flag in mounts:
            # --mount is a comma-separated list; a target ends like its source.
            if "," in str(source) or '"' in str(source):
                raise SandboxError("docker cannot mount a path with a comma "
                                   "or a quote: " + mask_paths(str(source)))
            options += ["--mount", "type=bind,source=%s,target=%s%s"
                        % (source, target, flag)]
        return options

    def _probe(self):
        """Can the engine still run a container from the image?"""
        name = _container_name()
        try:
            code, _, err = _docker(
                ["run", *CONTAINER_OPTIONS, "--name", name, self.image,
                 "python", "-I", "-c", "pass"], DOCKER_CALL_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            _remove(name)
            raise SandboxError("docker did not run a container within %d "
                               "seconds" % DOCKER_CALL_TIMEOUT) from exc
        if code != 0:
            raise _docker_error("a trivial container does not run", err)

    def run_python(self, args, cwd, timeout):
        """`python ARGS` in a new container, like subprocess.run on the host:
        a CompletedProcess, or TimeoutExpired.

        A failed `docker run` and a failed test can have the same exit code.
        So a non-zero exit without the unittest summary is checked with a
        second, trivial container: if that runs, the failure belongs to the
        code (crash, memory kill, import error); if not, to docker."""
        relative = Path(cwd).resolve().relative_to(self.tests.parent)
        workdir = Path("/work", relative).as_posix()
        name = _container_name()
        # `timeout` inside ends a container whose client is gone.
        command = ["run", *CONTAINER_OPTIONS, "--name", name,
                   *self._mounts(), "-w", workdir, self.image,
                   "timeout", "-s", "KILL", str(int(timeout) + 60),
                   "python", *args]
        try:
            code, out, err = _docker(command, timeout)
        except subprocess.TimeoutExpired:
            _remove(name)
            self._probe()  # a hung engine is not a slow test
            raise
        out, err = _host_markers(out), _host_markers(err)
        if code != 0 and not RAN_PATTERN.search(
                (out + err).decode("utf-8", errors="replace")):
            if code == 125 and b"docker:" in err:  # no container was started
                raise _docker_error("the container did not start", err)
            self._probe()
        return subprocess.CompletedProcess(command, code, out, err)


def _python(args, cwd, timeout, data_dir, sandbox):
    """Run python with args, on the host or in the sandbox."""
    if sandbox is not None:
        return sandbox.run_python(args, cwd, timeout)
    return subprocess.run([sys.executable, *args], cwd=cwd,
                          env=run_env(data_dir), capture_output=True,
                          timeout=timeout)


def run_unittest(args, cwd, timeout, data_dir, sandbox=None):
    """Run python -m unittest with args. Returns (PASS|FAIL|BROKEN|TIMEOUT,
    output)."""
    try:
        done = _python(["-m", "unittest", *args], cwd, timeout, data_dir,
                       sandbox)
    except subprocess.TimeoutExpired:
        return TIMEOUT, ""
    text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    ran = RAN_PATTERN.search(text)
    if "unittest.loader._FailedTest" in text or not ran or int(ran.group(1)) == 0:
        return BROKEN, text  # the test could not be loaded or no test ran
    return (PASS if done.returncode == 0 else FAIL), text


def run_named_test(ref, tests_dir, timeout, data_dir, sandbox=None):
    """Run one named test (module.Class.method) with the tests folder as the
    working folder. Returns (PASS|FAIL|TOO_SLOW|BROKEN|TIMEOUT, output)."""
    status, text = run_unittest([ref], tests_dir, timeout, data_dir, sandbox)
    if status == FAIL and TOO_SLOW_MARKER in text:
        status = TOO_SLOW
    return status, text


def tail(text, lines=6):
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(line.strip() for line in kept)


def short_output(text, lines=15, chars=2000):
    """The last lines of a test output, short enough for a small context."""
    kept = [line.rstrip() for line in text.strip().splitlines()
            if line.strip()][-lines:]
    out = "\n".join(kept)
    return out if len(out) <= chars else out[-chars:]


def project_imports(project_dir, timeout, data_dir, sandbox=None):
    """True when every module of the project folder imports. Returns
    (True|False, short output)."""
    names = sorted(p.stem for p in Path(project_dir).glob("*.py"))
    code = ("import importlib\n"
            "for name in %r:\n    importlib.import_module(name)\n" % names)
    try:
        done = _python(["-c", code], project_dir, timeout, data_dir, sandbox)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    text = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    roots = [Path(project_dir).resolve().parent]
    return done.returncode == 0, short_output(mask_paths(text, roots), 4, 400)


def _variants(path):
    """The spellings of a folder path that can appear in test output."""
    text = str(path).rstrip("\\/")
    names = {text, text.replace("\\", "/"), text.replace("/", "\\")}
    names |= {n.replace("\\", "\\\\") for n in list(names)}  # repr form
    return sorted(filter(None, names), key=len, reverse=True)


def mask_paths(text, copy_roots=()):
    """Replace local absolute paths in a test output with neutral markers, so
    that the model (and the log) never sees a user name or a folder layout.
    The folder that holds the working copy becomes <copy>, the Python
    environment <python>, the home folder <home>; any other drive path under
    a Users folder is masked too. File names and line numbers stay."""
    marks = [(r, "<copy>") for r in copy_roots]
    marks += [(sys.prefix, "<python>"), (sys.base_prefix, "<python>"),
              (Path.home(), "<home>")]
    for folder, mark in marks:
        spellings = set()
        for f in (Path(folder), Path(folder).resolve()):
            spellings.update(_variants(f))
        for spelling in sorted(spellings, key=len, reverse=True):
            text = re.sub(re.escape(spelling), mark, text, flags=re.I)
    # <copy>/behaviour_tests/../base_project/x.py -> <copy>/base_project/x.py
    text = re.sub(r"(<copy>)[\\/]+[^\\/\"'\s]+[\\/]+\.\.[\\/]+", r"\1/", text)
    text = re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"'\s]+", "<home>", text)
    # one slash style after a marker
    return re.sub(r"(<copy>|<python>|<home>)([\w\\/.\-]*)",
                  lambda m: m.group(1) + re.sub(r"[\\/]+", "/", m.group(2)), text)

