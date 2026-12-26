"""Tests for the agent's choice of search backend.

They check outside behaviour only: the `ask` command
with the fake provider (the log file shows what `search_docs` and `read_file`
handed back to the model), and eval/retrieval.py (the ranking the agent must
share). Vector paths use the test-only `hash` embedder and a JSON store, built
with eval/build_vectors.py into a folder of the test's own. The embedder the
agent uses is chosen by CAEAGENT_EMBEDDER (default: nomic); the tests set it
to `hash`. No network.

Fixture corpus: tests/fixtures/cards/corpus (five class pages, one nested-type
page that is never searched, one example file).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_CORPUS = Path(__file__).resolve().parent / "fixtures" / "cards" \
    / "corpus"
BUILD = ROOT / "eval" / "build_vectors.py"
RETRIEVAL = ROOT / "eval" / "retrieval.py"

WIDGET = "vtk-class-reference/classvtkWidget.html"
EXAMPLE = "vtk-examples-python/FirstExample.py"
WIDGET_BRIEF = "makes a small test widget"
EXAMPLE_BRIEF = "a small example file that must stay searchable"
BACKENDS = ("keyword", "bm25", "vector")
QUERIES = ("widget value", "plain class", "example file searchable",
           "odd class with no description")


def tool_turn(name, **arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}],
            "text": "", "stop_reason": "tool_use",
            "input_tokens": 100, "output_tokens": 10}


END_TURN = {"tool_calls": [], "text": "done", "stop_reason": "end_turn",
            "input_tokens": 100, "output_tokens": 10}


class BackendCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name)
        cls.corpus = cls.base / "corpus"
        shutil.copytree(FIXTURE_CORPUS, cls.corpus)
        cls.index_dir = cls.base / "index"
        cls.vector_dir = cls.base / "vectors"
        built = subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "hash", "--variant",
             "card", "--corpus", str(cls.corpus), "--store", "json"],
            capture_output=True, text=True, env=cls.env())
        if built.returncode != 0:
            raise AssertionError("vector build failed: " + built.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def env(cls, vector_dir=None, **extra):
        e = dict(os.environ)
        e["CAEAGENT_INDEX_DIR"] = str(cls.index_dir)
        e["CAEAGENT_VECTOR_DIR"] = str(vector_dir or cls.vector_dir)
        e["CAEAGENT_EMBEDDER"] = "hash"
        e.update(extra)
        return e

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.tmp = Path(self._t.name)

    def ask(self, turns, search=None, corpus=None, vector_dir=None):
        """Run the command; returns the process. self.log holds the lines."""
        script = self.tmp / "script.json"
        script.write_text(json.dumps({"turns": turns}), encoding="utf-8")
        log = self.tmp / "run.jsonl"
        if log.exists():
            log.unlink()
        cmd = [sys.executable, "-m", "caeagent", "ask", "a question",
               "--provider", "fake", "--model", "test-model",
               "--thinking", "off", "--corpus", str(corpus or self.corpus),
               "--log", str(log), "--fake-script", str(script)]
        if search is not None:
            cmd += ["--search", search]
        self.proc = subprocess.run(cmd, cwd=str(ROOT),
                                   env=self.env(vector_dir),
                                   capture_output=True, text=True,
                                   timeout=300)
        self.log = []
        if log.is_file():
            self.log = [json.loads(ln) for ln in
                        log.read_text(encoding="utf-8").splitlines()
                        if ln.strip()]
        return self.proc

    def tool(self, name, search=None, corpus=None, vector_dir=None, **args):
        """Result text of one tool call, as the model saw it."""
        self.ask([tool_turn(name, **args), END_TURN], search=search,
                 corpus=corpus, vector_dir=vector_dir)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        return self.log[0]["tool_calls"][0]["result"]

    def search(self, backend, query, **kw):
        return self.tool("search_docs", search=backend, query=query, **kw)


def result_paths(text):
    """The path at the start of each result line."""
    paths = []
    for ln in text.splitlines():
        m = re.match(r"(\S+)", ln)
        if m:
            paths.append(m.group(1))
    return paths


class OptionTests(BackendCase):
    def test_default_backend_is_vector_and_is_logged(self):
        self.ask([END_TURN])
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(self.log[0]["search"], "vector")

    def test_each_backend_is_logged_on_every_turn(self):
        for backend in BACKENDS:
            self.ask([tool_turn("search_docs", query="widget"), END_TURN],
                     search=backend)
            self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
            turns = [ln for ln in self.log if "turn" in ln]
            self.assertEqual(len(turns), 2)
            for line in turns:
                self.assertEqual(line["search"], backend)

    def test_existing_log_fields_stay(self):
        self.ask([END_TURN], search="bm25")
        line = self.log[0]
        for key in ("turn", "stop_reason", "input_tokens", "output_tokens",
                    "thinking", "model", "duration_s", "tool_calls", "text"):
            self.assertIn(key, line)
        self.assertEqual(self.log[-1]["outcome"], "answer")

    def test_unknown_backend_exits_2_with_one_line(self):
        self.ask([END_TURN], search="nope")
        self.assertEqual(self.proc.returncode, 2)
        self.assertNotIn("Traceback", self.proc.stderr)
        lines = [ln for ln in self.proc.stderr.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1, self.proc.stderr)
        self.assertIn("nope", lines[0])
        self.assertEqual(self.proc.stdout.strip(), "")

    def test_known_backends_are_not_refused(self):
        for backend in BACKENDS:
            self.ask([END_TURN], search=backend)
            self.assertEqual(self.proc.returncode, 0, self.proc.stderr)


class ResultFormatTests(BackendCase):
    def test_class_hit_has_path_class_name_and_brief_line(self):
        for backend in BACKENDS:
            text = self.search(backend, "widget value")
            lines = [ln for ln in text.splitlines() if WIDGET in ln]
            self.assertEqual(len(lines), 1, backend + ": " + text)
            self.assertIn("vtkWidget", lines[0].replace(WIDGET, ""))
            self.assertIn(WIDGET_BRIEF, lines[0])

    def test_example_hit_has_path_file_name_and_brief_line(self):
        for backend in BACKENDS:
            text = self.search(backend, "example file searchable")
            lines = [ln for ln in text.splitlines() if EXAMPLE in ln]
            self.assertEqual(len(lines), 1, backend + ": " + text)
            self.assertIn("FirstExample", lines[0].replace(EXAMPLE, ""))
            self.assertIn(EXAMPLE_BRIEF, lines[0])

    def test_markdown_example_brief_skips_the_description_heading(self):
        corpus = self.tmp / "examples"
        folder = corpus / "vtk-examples-python" / "IO"
        folder.mkdir(parents=True)
        (folder / "Writer.md").write_text(
            "### Description\n\nThis example writes a gizmo file.\n",
            encoding="utf-8")
        (folder / "Writer.py").write_text(
            "#!/usr/bin/env python3\nimport vtk\n", encoding="utf-8")
        (folder / "Titled.md").write_text(
            "# Titled gizmo example\n", encoding="utf-8")
        text = self.search("keyword", "gizmo", corpus=corpus)
        self.assertIn("This example writes a gizmo file.", text)
        self.assertIn("Titled gizmo example", text)
        self.assertNotIn("Description", text)
        self.assertNotIn("import vtk", text)  # the .py takes the .md brief
        self.assertNotIn("#!", text)

    def test_no_raw_text_snippet_from_the_description(self):
        # The marker sits in the description, far from the brief line. The
        # old result showed text around the match; the new one never does.
        for backend in BACKENDS:
            text = self.search(backend, "ZEBRA_DESCRIPTION_MARKER shows")
            self.assertIn(WIDGET, text, backend)
            self.assertNotIn("ZEBRA_DESCRIPTION_MARKER", text, backend)

    def test_at_most_five_results_one_line_each(self):
        for backend in BACKENDS:
            text = self.search(backend, "class widget example value")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            self.assertLessEqual(len(lines), 5, backend)
            self.assertEqual(len(result_paths(text)), len(lines))
            self.assertEqual(len(set(result_paths(text))), len(lines))

    def test_nested_type_page_is_never_a_result(self):
        for backend in BACKENDS:
            text = self.search(backend, "nested helper type Inner")
            self.assertNotIn("_1_1", text, backend)

    def test_no_match_is_a_plain_result_not_a_crash(self):
        text = self.search("keyword", "zzzqqqxxx")
        self.assertTrue(text.strip())
        self.assertNotIn("Traceback", self.proc.stderr)


class SameRankingAsTheRetrievalTableTests(BackendCase):
    def table_top5(self, backend, queries):
        tasks = "\n".join(
            '[[task]]\nid = "t%d"\ntype = "search"\nprompt = "%s"\n'
            'expected_classes = ["vtkWidget"]\n' % (i, q)
            for i, q in enumerate(queries))
        tf = self.tmp / "tasks.toml"
        tf.write_text(tasks, encoding="utf-8")
        out = self.tmp / "table.json"
        name = "vector-hash-card" if backend == "vector" else backend
        r = subprocess.run(
            [sys.executable, str(RETRIEVAL), "--backend", name, "--corpus",
             str(self.corpus), "--tasks", str(tf), "--k", "5", "--out",
             str(out)], capture_output=True, text=True, env=self.env())
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(out.read_text(encoding="utf-8"))
        return [t["results"] for t in data["tasks"]]

    def test_top_five_equals_the_retrieval_backend_for_each_query(self):
        for backend in BACKENDS:
            expected = self.table_top5(backend, QUERIES)
            for query, want in zip(QUERIES, expected):
                text = self.search(backend, query)
                got = result_paths(text) if want else []
                self.assertEqual(got, want, "%s / %s:\n%s"
                                 % (backend, query, text))


class MissingStoreTests(BackendCase):
    def test_missing_vector_store_is_an_error_result_not_a_traceback(self):
        empty = self.tmp / "no-vectors"
        text = self.tool("search_docs", search="vector", query="widget",
                         vector_dir=empty)
        self.assertTrue(text.strip())
        self.assertIn("vector", text.lower())
        self.assertNotIn("Traceback", text + self.proc.stderr)
        self.assertEqual(self.log[-1]["outcome"], "answer")

    def test_stale_vector_store_is_an_error_result_not_a_traceback(self):
        changed = self.tmp / "changed"
        shutil.copytree(self.corpus, changed)
        (changed / "vtk-examples-python" / "Extra.py").write_text(
            "# one more file\n", encoding="utf-8")
        text = self.tool("search_docs", search="vector", query="widget",
                         corpus=changed)
        self.assertIn("vector", text.lower())
        self.assertNotIn("Traceback", text + self.proc.stderr)

    def test_other_backends_work_without_a_vector_store(self):
        empty = self.tmp / "no-vectors"
        for backend in ("keyword", "bm25"):
            text = self.tool("search_docs", search=backend, query="widget",
                             vector_dir=empty)
            self.assertIn(WIDGET, text)


class CardFallbackTests(BackendCase):
    def read(self, path, **kw):
        return self.tool("read_file", search="keyword", path=path, **kw)

    def test_unknown_section_returns_the_card_after_one_note_line(self):
        card = self.read(WIDGET)
        text = self.read(WIDGET, section="NoSuchMember")
        first, _, rest = text.partition("\n")
        self.assertIn("NoSuchMember", first)
        self.assertIn("does not exist", first)
        self.assertIn("card", first)
        self.assertEqual(rest.strip(), card.strip())

    def test_known_section_is_unchanged(self):
        text = self.read(WIDGET, section="GetValue")
        self.assertIn("GETVALUE_DOC_MARKER", text)
        self.assertNotIn("does not exist", text)

    def test_unknown_section_on_a_non_class_file_is_ignored(self):
        text = self.read(EXAMPLE, section="anything")
        self.assertIn("EXAMPLE_FILE_MARKER", text)
        self.assertNotIn("does not exist", text)

    def test_fallback_result_stays_within_8000_characters(self):
        rows = "".join(
            '<tr class="memitem:a%d"><td class="memItemLeft">void&#160;</td>'
            '<td class="memItemRight"><a href="#a%d">Method%d (int a)</a>'
            '</td></tr>\n<tr class="memdesc:a%d"><td class="mdescLeft">'
            '&#160;</td><td class="mdescRight">%s</td></tr>\n'
            % (n, n, n, n, "brief " * 15) for n in range(400))
        page = ('<html><body><div class="header"><div class="headertitle">'
                '<div class="title">vtkBig Class Reference</div></div></div>'
                '<div class="contents"><p>generated class </p>'
                '<table class="memberdecls"><tr class="heading"><td '
                'colspan="2"><h2 class="groupheader">Public Member '
                'Functions</h2></td></tr>%s</table><h2 '
                'class="groupheader">Detailed Description</h2>'
                '<div class="textblock"><p>%s</p></div></div></body></html>'
                % (rows, "text " * 1500))
        corpus = self.tmp / "big"
        corpus.mkdir()
        (corpus / "classvtkBig.html").write_text(page, encoding="utf-8")
        text = self.tool("read_file", search="keyword", corpus=corpus,
                         path="classvtkBig.html", section="NoSuchMember")
        self.assertLessEqual(len(text), 8000)
        self.assertIn("does not exist", text.splitlines()[0])
        self.assertIn("Method0", text)
        # The cut note inside the card tells the same rule.
        self.assertIn("does not exist returns the card", text)
        self.assertNotIn("list of sections", text)


if __name__ == "__main__":
    unittest.main()
