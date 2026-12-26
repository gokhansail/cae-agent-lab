"""Tests for documentation search over MCP.

They check outside behaviour only: the command
`python -m caeagent docs-server`, the client wrapper `DocsClient` (a context
manager that starts the server as a subprocess over stdio), and the `ask`
command with `--docs local|mcp` and the fake provider.

Interface under test:

    python -m caeagent docs-server --corpus DIR [--search keyword|bm25|vector]
        stdio MCP server; tools `search_docs(query, backend)` and
        `read_file(path, section)`; the result text is the text the direct
        call returns today (caeagent.tools.run_tool).

    from caeagent.docclient import DocsClient, DocsServerError
    with DocsClient(corpus_root, search="keyword", timeout=30,
                    command=None, start_timeout=120) as client:
        client.list_tools()   -> dict: tool name -> JSON input schema
        client.call(name, arguments) -> str, same as tools.run_tool(...)
    `search` is the backend used when a search_docs call gives no `backend`.
    `command` (optional list of strings) replaces the server command; it
    exists so a test can start a server that never comes up.
    A server that is not up within `start_timeout` seconds, or a call without
    an answer within `timeout` seconds, raises DocsServerError (never hangs,
    never another exception type).

    python -m caeagent ask ... --docs local|mcp   (default local)

The test processes use the fixture corpus tests/fixtures/cards/corpus and the
test-only `hash` embedder; no network, no Ollama, no cloud. The environment
(CAEAGENT_INDEX_DIR, CAEAGENT_VECTOR_DIR, CAEAGENT_EMBEDDER) is set in this
process; the server subprocess must receive it.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CARDS_CORPUS = FIXTURES / "cards" / "corpus"
SMALL_CORPUS = FIXTURES / "caeagent" / "corpus"
BUILD = ROOT / "eval" / "build_vectors.py"

WIDGET = "vtk-class-reference/classvtkWidget.html"
EXAMPLE = "vtk-examples-python/FirstExample.py"
BACKENDS = ("keyword", "bm25", "vector")
QUERIES = ("widget value", "example file searchable", "zzzqqqxxx")


def tool_turn(name, **arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}],
            "text": "", "stop_reason": "tool_use",
            "input_tokens": 100, "output_tokens": 10}


END_TURN = {"tool_calls": [], "text": "done", "stop_reason": "end_turn",
            "input_tokens": 100, "output_tokens": 10}


class DocsCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls.corpus = base / "corpus"
        shutil.copytree(CARDS_CORPUS, cls.corpus)
        cls._saved_env = dict(os.environ)
        os.environ["CAEAGENT_INDEX_DIR"] = str(base / "index")
        os.environ["CAEAGENT_VECTOR_DIR"] = str(base / "vectors")
        os.environ["CAEAGENT_EMBEDDER"] = "hash"
        built = subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "hash", "--variant",
             "card", "--corpus", str(cls.corpus), "--store", "json"],
            capture_output=True, text=True, env=dict(os.environ))
        if built.returncode != 0:
            raise AssertionError("vector build failed: " + built.stderr)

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

    def direct(self, name, arguments, search="keyword"):
        from caeagent.tools import run_tool
        return run_tool(self.corpus, name, arguments, search=search)

    def client(self, search="keyword", timeout=60, **kw):
        from caeagent.docclient import DocsClient
        return DocsClient(self.corpus, search=search, timeout=timeout, **kw)


class ServerToolListTests(DocsCase):
    def test_server_lists_exactly_the_two_tools(self):
        with self.client() as c:
            tools = c.list_tools()
        self.assertEqual(sorted(tools), ["read_file", "search_docs"])

    def test_search_docs_schema_matches_todays_spec(self):
        from caeagent.tools import TOOL_SPECS
        spec = {s["name"]: s["parameters"] for s in TOOL_SPECS}
        with self.client() as c:
            schema = c.list_tools()["search_docs"]
        self.assertEqual(schema["type"], "object")
        props = schema["properties"]
        self.assertEqual(props["query"]["type"],
                         spec["search_docs"]["properties"]["query"]["type"])
        self.assertEqual(props["backend"]["type"], "string")
        # backend is optional: the model never has to name it.
        self.assertEqual(schema["required"], ["query"])

    def test_read_file_schema_matches_todays_spec(self):
        from caeagent.tools import TOOL_SPECS
        spec = {s["name"]: s["parameters"] for s in TOOL_SPECS}
        with self.client() as c:
            schema = c.list_tools()["read_file"]
        self.assertEqual(schema["type"], "object")
        self.assertEqual(sorted(schema["properties"]),
                         sorted(spec["read_file"]["properties"]))
        for name, want in spec["read_file"]["properties"].items():
            self.assertEqual(schema["properties"][name]["type"],
                             want["type"])
        self.assertEqual(schema["required"], spec["read_file"]["required"])

    def test_command_line_server_starts_and_answers(self):
        # The documented command itself, not only the wrapper: an MCP
        # initialize request over stdio gets an answer.
        request = json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "0"}}})
        proc = subprocess.Popen(
            [sys.executable, "-m", "caeagent", "docs-server", "--corpus",
             str(self.corpus), "--search", "keyword"], cwd=str(ROOT),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=dict(os.environ))
        # stdin stays open: wait for the answer itself. The deadline only
        # ends a server that never answers; a loaded machine starts slowly.
        lines = []
        reader = threading.Thread(
            target=lambda: lines.append(proc.stdout.readline()), daemon=True)
        try:
            proc.stdin.write(request + "\n")
            proc.stdin.flush()
            reader.start()
            reader.join(180)
        finally:
            proc.kill()
            proc.wait()
            reader.join(10)
            proc.stdin.close()
            proc.stdout.close()
        self.assertTrue(lines and lines[0].strip(),
                        "the server wrote no answer")
        self.assertEqual(json.loads(lines[0]).get("id"), 1)


class SameTextOverStdioTests(DocsCase):
    def test_search_docs_equals_the_direct_call_for_each_backend(self):
        for backend in BACKENDS:
            with self.client(search=backend) as c:
                for query in QUERIES:
                    got = c.call("search_docs", {"query": query})
                    want = self.direct("search_docs", {"query": query},
                                       search=backend)
                    self.assertEqual(got, want, backend + " / " + query)

    def test_a_backend_argument_overrides_the_server_default(self):
        with self.client(search="keyword") as c:
            got = c.call("search_docs", {"query": "widget value",
                                         "backend": "bm25"})
        want = self.direct("search_docs", {"query": "widget value"},
                           search="bm25")
        self.assertEqual(got, want)

    def test_read_file_without_section_equals_the_direct_call(self):
        with self.client() as c:
            for path in (WIDGET, EXAMPLE):
                self.assertEqual(
                    c.call("read_file", {"path": path}),
                    self.direct("read_file", {"path": path}), path)

    def test_read_file_with_section_equals_the_direct_call(self):
        args = {"path": WIDGET, "section": "GetValue"}
        with self.client() as c:
            got = c.call("read_file", args)
        self.assertEqual(got, self.direct("read_file", args))
        self.assertIn("GETVALUE_DOC_MARKER", got)

    def test_one_session_serves_many_calls(self):
        with self.client() as c:
            first = c.call("search_docs", {"query": "widget value"})
            c.call("read_file", {"path": WIDGET})
            again = c.call("search_docs", {"query": "widget value"})
        self.assertEqual(first, again)


class NotesStayTheSameTests(DocsCase):
    def test_unknown_section_gives_todays_note_and_card(self):
        args = {"path": WIDGET, "section": "NoSuchMember"}
        with self.client() as c:
            got = c.call("read_file", args)
        self.assertEqual(got, self.direct("read_file", args))
        self.assertIn("does not exist", got.splitlines()[0])

    def test_bad_backend_gives_todays_note(self):
        args = {"query": "widget value", "backend": "nope"}
        with self.client() as c:
            got = c.call("search_docs", args)
        want = self.direct("search_docs", {"query": "widget value"},
                           search="nope")
        self.assertEqual(got, want)
        self.assertTrue(got.startswith("Error: nope search is not"), got)

    def test_path_outside_the_corpus_and_missing_file_keep_their_text(self):
        with self.client() as c:
            for path in ("../outside.txt", "no_such_file.html"):
                self.assertEqual(
                    c.call("read_file", {"path": path}),
                    self.direct("read_file", {"path": path}), path)


class ServerFailureTests(DocsCase):
    def check_raises_fast(self, command, timeout=3, message="", **kw):
        from caeagent.docclient import DocsServerError
        started = time.monotonic()
        with self.assertRaisesRegex(DocsServerError, message):
            with self.client(timeout=timeout, command=command, **kw) as c:
                c.call("search_docs", {"query": "widget"})
        self.assertLess(time.monotonic() - started, timeout + 8)

    def test_a_server_that_exits_at_once_raises_the_named_error(self):
        self.check_raises_fast([sys.executable, "-c", "raise SystemExit(3)"])

    def test_a_server_that_never_answers_raises_within_the_start_limit(self):
        # The start limit ends it, not the (longer here) limit of a call.
        self.check_raises_fast(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_timeout=3, message="did not start: no answer within 3 s")

    def test_a_slow_start_is_not_held_against_the_call_limit(self):
        # The server answers only after a wait longer than the call limit.
        code = ("import runpy, time; time.sleep(8); "
                "runpy.run_module('caeagent', run_name='__main__', "
                "alter_sys=True)")
        command = [sys.executable, "-c", code, "docs-server", "--corpus",
                   str(self.corpus), "--search", "keyword"]
        with self.client(timeout=5, command=command) as c:
            self.assertIn("search_docs", c.list_tools())

    def test_a_command_that_does_not_exist_raises_the_named_error(self):
        self.check_raises_fast(["caeagent-no-such-program-xyz"])


class AskDocsOptionTests(DocsCase):
    def ask(self, turns, docs=None, corpus=None, search="keyword"):
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        if log.exists():
            log.unlink()
        cmd = [sys.executable, "-m", "caeagent", "ask", "a question",
               "--provider", "fake", "--model", "test-model",
               "--thinking", "off", "--corpus", str(corpus or self.corpus),
               "--search", search, "--log", str(log),
               "--fake-script", str(script)]
        if docs is not None:
            cmd += ["--docs", docs]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ),
                              capture_output=True, text=True, timeout=180)
        lines = []
        if log.is_file():
            lines = [json.loads(ln) for ln in
                     log.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
        return proc, lines

    @staticmethod
    def results(lines):
        return [c["result"] for ln in lines if "turn" in ln
                for c in ln["tool_calls"]]

    def script(self):
        return [
            tool_turn("search_docs", query="widget value"),
            tool_turn("read_file", path=WIDGET),
            tool_turn("read_file", path=WIDGET, section="GetValue"),
            tool_turn("read_file", path=WIDGET, section="NoSuchMember"),
            END_TURN]

    def test_mcp_tool_results_equal_local_ones(self):
        for backend in BACKENDS:
            local, local_log = self.ask(self.script(), docs="local",
                                        search=backend)
            mcp, mcp_log = self.ask(self.script(), docs="mcp", search=backend)
            self.assertEqual(local.returncode, 0, local.stderr)
            self.assertEqual(mcp.returncode, 0, mcp.stderr)
            self.assertEqual(len(self.results(local_log)), 4)
            self.assertEqual(self.results(mcp_log),
                             self.results(local_log), backend)
            self.assertEqual(mcp_log[-1]["outcome"], "answer")

    def test_local_is_the_default(self):
        default, default_log = self.ask(self.script())
        local, local_log = self.ask(self.script(), docs="local")
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(self.results(default_log),
                         self.results(local_log))
        self.assertEqual(default.stdout, local.stdout)

    def test_unknown_docs_value_is_refused(self):
        proc, _ = self.ask([END_TURN], docs="nope")
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)

    def test_a_server_that_does_not_start_is_a_logged_error(self):
        # A corpus folder that does not exist: the server refuses to start.
        # With --docs local the same run only gets tool error texts.
        missing = self.tmp / "no-such-corpus"
        started = time.monotonic()
        proc, lines = self.ask(self.script(), docs="mcp", corpus=missing)
        self.assertLess(time.monotonic() - started, 120)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertTrue(lines, "no log was written")
        self.assertEqual(lines[-1]["outcome"], "error")
        self.assertTrue(lines[-1].get("message"))


if __name__ == "__main__":
    unittest.main()
