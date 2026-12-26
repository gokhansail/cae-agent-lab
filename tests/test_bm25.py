"""Tests for the BM25 backend and the new retrieval table.

Only outside behaviour is checked: eval/retrieval.py and eval/build_vectors.py
run as subprocesses; stdout, stderr, exit codes and the JSON file of --out are
read. No model and no network.

The corpus is written to a temporary folder. Class pages (plain pages, so each
card is the page text):

    vtkQuasar   "quasar" four times, short
    vtkPulsar   "quasar" once in a long page: ranks second for "quasar"
    vtkNebula   one "nebula"
    vtkRing01..vtkRing09   same length, "ringword" 9, 8, ... 1 times: for the
                query "ringword" vtkRing08 is the 8th result
    vtkWidget   a Doxygen-style page with a card text and member sections

Example files (folder Demo):

    PulsarDemo.py   imports and calls vtkPulsar; word "pulsarbeat"
    SolarDemo.py    calls vtk.vtkSolar(); word "solarflare"; no class page
    CommentDemo.py  vtkNebula only in a comment, a docstring and a string;
                    vtkCommonCore only as a module; word "nebuladrift";
                    really uses vtkObject through the module
    BrokenDemo.py   does not parse; calls vtk.vtkBroken; word "brokenword"
    CutterDemo.py   calls vtk3DLinearGridPlaneCutter (a digit after "vtk");
                    word "cutterword"
    CutterBroken.py does not parse; calls vtk.vtk3DBrokenCutter, names the
                    module vtkmodules.vtkFiltersCore and a lowercase vtk9thing;
                    word "cutterbroken"
    Tidal.py/.md    the description (md) has the word "tidalwave"; the code
                    next to it calls vtkTidal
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
RETRIEVAL = ROOT / "eval" / "retrieval.py"
BUILD = ROOT / "eval" / "build_vectors.py"
WIDGET = (Path(__file__).resolve().parent / "fixtures" / "cards" / "corpus"
          / "vtk-class-reference" / "classvtkWidget.html")

FILLER = "plain filler words " * 40


def page(text):
    return "<html><body><p>%s</p></body></html>" % text


def make_corpus(root):
    cls = Path(root) / "vtk-class-reference"
    ex = Path(root) / "vtk-examples-python" / "Demo"
    cls.mkdir(parents=True)
    ex.mkdir(parents=True)
    pages = {
        "vtkQuasar": "quasar quasar quasar quasar bright core",
        "vtkPulsar": "pulsar emits a beam " + FILLER + " quasar",
        "vtkNebula": "nebula cloud of gas",
    }
    for i in range(1, 10):
        pages["vtkRing%02d" % i] = "ringword " * (10 - i) + "pad " * i
    for name, text in pages.items():
        (cls / ("class%s.html" % name)).write_text(page(text),
                                                   encoding="utf-8")
    shutil.copy(WIDGET, cls / "classvtkWidget.html")
    files = {
        "PulsarDemo.py": ("from vtkmodules.vtkFiltersCore import vtkPulsar\n"
                          "pulsarbeat = vtkPulsar()\n"),
        "SolarDemo.py": "import vtk\nsolarflare = vtk.vtkSolar()\n",
        "CommentDemo.py": ('"""vtkNebula docstring."""\n'
                           "# vtkNebula is only named in this comment\n"
                           "from vtkmodules import vtkCommonCore\n"
                           'label = "vtkNebula"\n'
                           "nebuladrift = vtkCommonCore.vtkObject()\n"),
        "BrokenDemo.py": "brokenword = vtk.vtkBroken(\n",
        "CutterDemo.py": ("from vtkmodules.vtkFiltersCore import "
                          "vtk3DLinearGridPlaneCutter\n"
                          "cutterword = vtk3DLinearGridPlaneCutter()\n"),
        "CutterBroken.py": ("import vtkmodules.vtkFiltersCore\n"
                            "cutterbroken = vtk.vtk3DBrokenCutter(\n"
                            "vtk9thing = 1\n"),
        "Tidal.py": ("from vtkmodules.vtkFiltersGeneral import vtkTidal\n"
                     "x = vtkTidal()\n"),
        "Tidal.md": "### Description\n\nThe tidalwave example.\n",
    }
    for name, text in files.items():
        (ex / name).write_text(text, encoding="utf-8")
    (Path(root) / "manifest.json").write_text(json.dumps(
        {"vtk-class-reference": {"source": "vtkDocHtml-9.7.1.tar.gz"}}),
        encoding="utf-8")


def task(tid, kind, prompt, expected):
    return ('[[task]]\nid = "%s"\ntype = "%s"\nprompt = "%s"\n'
            'expected_classes = [%s]\n'
            % (tid, kind, prompt, ", ".join('"%s"' % e for e in expected)))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fresh(self):
        """A new corpus, index folder and vector folder for one test."""
        d = Path(tempfile.mkdtemp(dir=self.base))
        make_corpus(d / "corpus")
        (d / "index").mkdir()
        (d / "vectors").mkdir()
        return d

    def env(self, d, **extra):
        e = dict(os.environ)
        e["CAEAGENT_INDEX_DIR"] = str(d / "index")
        e["CAEAGENT_VECTOR_DIR"] = str(d / "vectors")
        e.update(extra)
        return e

    def retrieve(self, d, backend, tasks, k=5, **extra):
        tf = d / "tasks.toml"
        tf.write_text("\n".join(tasks), encoding="utf-8")
        out = d / "out.json"
        if out.exists():
            out.unlink()
        r = subprocess.run(
            [sys.executable, str(RETRIEVAL), "--backend", backend,
             "--corpus", str(d / "corpus"), "--tasks", str(tf),
             "--k", str(k), "--out", str(out)],
            capture_output=True, text=True, encoding="utf-8",
            env=self.env(d, **extra))
        data = None
        if out.is_file():
            data = json.loads(out.read_text(encoding="utf-8"))
        return r, data

    @staticmethod
    def rows(data):
        return {r["id"]: r for r in data["tasks"]}


class Bm25Tests(Base):
    def test_order_follows_term_frequency_and_length(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("first", "search", "quasar", ["vtkQuasar"]),
            task("second", "search", "quasar", ["vtkPulsar"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.rows(data)
        self.assertEqual(rows["first"]["rank"], 1)
        self.assertEqual(rows["second"]["rank"], 2)

    def test_natural_language_prompt_and_query_operators(self):
        # Query words are OR-ed; words that look like operators are plain
        # words and do not break the query.
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("q", "search", "which AND class OR NOT handles the quasar?",
                 ["vtkQuasar"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIsNotNone(self.rows(data)["q"]["rank"])

    def test_member_section_text_is_searchable_and_reduces_to_its_class(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("sec", "search", "SETVALUE_INT_DOC_MARKER", ["vtkWidget"]),
            task("card", "search", "ZEBRA_DESCRIPTION_MARKER",
                 ["vtkWidget"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.rows(data)
        self.assertEqual(rows["sec"]["rank"], 1)
        self.assertEqual(rows["card"]["rank"], 1)
        # one entry per document: the widget page is listed once
        self.assertEqual(rows["sec"]["results"].count(
            "vtk-class-reference/classvtkWidget.html"), 1)

    def test_a_document_appears_once(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("t", "search", "quasar value marker", ["vtkQuasar"])],
            k=20)
        self.assertEqual(r.returncode, 0, r.stderr)
        results = self.rows(data)["t"]["results"]
        self.assertEqual(len(results), len(set(results)))

    def test_hit_through_an_example_that_uses_the_class(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("ex", "code", "pulsarbeat", ["vtkPulsar"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        row = self.rows(data)["ex"]
        self.assertEqual(row["rank"], 1)
        self.assertIsNone(row["old_rank"])  # old rule: class page only

    def test_class_used_without_a_class_page(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("a", "code", "solarflare", ["vtkSolar"])])
        self.assertEqual(self.rows(data)["a"]["rank"], 1)

    def test_comment_docstring_string_and_module_name_are_not_use(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("named", "code", "nebuladrift", ["vtkNebula"]),
            task("module", "code", "nebuladrift", ["vtkCommonCore"]),
            task("real", "code", "nebuladrift", ["vtkObject"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.rows(data)
        self.assertIsNone(rows["named"]["rank"])
        self.assertIsNone(rows["module"]["rank"])
        self.assertEqual(rows["real"]["rank"], 1)

    def test_example_that_does_not_parse_still_counts(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("b", "code", "brokenword", ["vtkBroken"])])
        self.assertEqual(self.rows(data)["b"]["rank"], 1)

    def test_class_name_with_a_digit_after_vtk_is_linked(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("c", "code", "cutterword", ["vtk3DLinearGridPlaneCutter"]),
            task("cb", "code", "cutterbroken", ["vtk3DBrokenCutter"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.rows(data)
        self.assertEqual(rows["c"]["rank"], 1)
        self.assertEqual(rows["cb"]["rank"], 1)  # example that does not parse

    def test_module_and_lowercase_digit_names_are_not_classes(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("m", "code", "cutterbroken", ["vtkFiltersCore"]),
            task("l", "code", "cutterbroken", ["vtk9thing"])])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = self.rows(data)
        self.assertIsNone(rows["m"]["rank"])
        self.assertIsNone(rows["l"]["rank"])

    def test_description_file_takes_the_classes_of_its_code_file(self):
        d = self.fresh()
        r, data = self.retrieve(d, "bm25", [
            task("md", "code", "tidalwave", ["vtkTidal"])])
        row = self.rows(data)["md"]
        self.assertEqual(row["rank"], 1)
        self.assertTrue(row["results"][0].endswith("Tidal.md"))

    def test_rename_invalidates_the_index(self):
        d = self.fresh()
        t = [task("ex", "code", "pulsarbeat", ["vtkPulsar"])]
        r, data = self.retrieve(d, "bm25", t)
        self.assertTrue(self.rows(data)["ex"]["results"][0]
                        .endswith("PulsarDemo.py"))
        demo = d / "corpus" / "vtk-examples-python" / "Demo"
        (demo / "PulsarDemo.py").rename(demo / "PulsarDemoX.py")  # same size
        r, data = self.retrieve(d, "bm25", t)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(self.rows(data)["ex"]["results"][0]
                        .endswith("PulsarDemoX.py"))


class TableTests(Base):
    TASKS = [
        task("q-first", "search", "quasar", ["vtkQuasar"]),
        task("q-second", "search", "quasar", ["vtkPulsar"]),
        task("ex-hit", "search", "pulsarbeat", ["vtkPulsar"]),
        task("ring-late", "code", "ringword", ["vtkRing08"]),
        task("miss", "code", "nebula", ["vtkNowhere"]),
    ]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        d = Path(tempfile.mkdtemp(dir=cls.base))
        make_corpus(d / "corpus")
        (d / "index").mkdir()
        (d / "vectors").mkdir()
        cls.d = d
        # run through an instance helper: the helpers are instance methods
        helper = cls("test_run_succeeds")
        cls.result, cls.data = helper.retrieve(d, "bm25", cls.TASKS)

    def test_run_succeeds(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr)

    def test_top_20_count_beyond_the_top_5(self):
        row = self.rows(self.data)["ring-late"]
        self.assertIsNone(row["rank"])      # not in the top 5
        self.assertEqual(row["rank20"], 8)  # in the top 20
        t = self.data["totals"]
        self.assertEqual((t["all_hits"], t["all_total"]), (3, 5))
        self.assertEqual(t["all_hits_20"], 4)
        self.assertEqual((t["code_hits"], t["code_hits_20"]), (0, 1))
        self.assertEqual((t["search_hits"], t["search_hits_20"]), (3, 3))

    def test_reciprocal_rank(self):
        t = self.data["totals"]
        self.assertAlmostEqual(t["search_mrr"], (1 + 0.5 + 1) / 3, places=3)
        self.assertAlmostEqual(t["code_mrr"], 0.125 / 2, places=3)
        self.assertAlmostEqual(t["all_mrr"], 2.625 / 5, places=3)

    def test_wilson_interval_on_the_totals(self):
        # 3 hits of 5 and 4 of 5: Wilson 95% scores (z = 1.96)
        t = self.data["totals"]
        self.assertAlmostEqual(t["all_ci"][0], 0.2307, places=3)
        self.assertAlmostEqual(t["all_ci"][1], 0.8824, places=3)
        self.assertAlmostEqual(t["all_ci_20"][0], 0.3755, places=3)
        self.assertAlmostEqual(t["all_ci_20"][1], 0.9638, places=3)

    def test_old_hit_rule_column(self):
        rows = self.rows(self.data)
        self.assertIsNone(rows["ex-hit"]["old_rank"])
        self.assertEqual(rows["q-first"]["old_rank"], 1)
        self.assertEqual(self.data["totals"]["all_old_hits"], 2)
        self.assertEqual(self.data["totals"]["search_old_hits"], 2)

    def test_table_text_has_every_column_and_group(self):
        out = self.result.stdout
        for word in ("search", "code", "all", "MRR", "Wilson", "old rule",
                     "top 5", "top 20"):
            self.assertIn(word, out)
        self.assertIn("q-first", out)

    def test_timing_fields_in_json(self):
        d = self.data
        self.assertEqual(d["backend"], "bm25")
        self.assertEqual(d["depth"], 20)
        for key in ("load_ms", "mean_query_ms", "index_bytes"):
            self.assertIn(key, d["totals"])
        self.assertGreater(d["totals"]["index_bytes"], 0)


class CacheIdentityTests(Base):
    def build(self, d, digest="d1", extra=()):
        return subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "hash", "--variant",
             "card", "--corpus", str(d / "corpus"), "--store", "json",
             *extra], capture_output=True, text=True, encoding="utf-8",
            env=self.env(d, CAEAGENT_HASH_DIGEST=digest))

    def test_card_vectors_cover_cards_and_example_files_only(self):
        d = self.fresh()
        r = self.build(d)
        self.assertEqual(r.returncode, 0, r.stderr)
        # 13 class pages (3 + 9 + widget) + 8 example files; no sections
        self.assertIn("vectors: 21", r.stdout)
        self.assertIn("truncated: 0", r.stdout)

    def test_unchanged_corpus_is_up_to_date(self):
        d = self.fresh()
        self.build(d)
        r = self.build(d)
        self.assertIn("up to date", r.stdout)

    def test_rename_makes_the_store_stale(self):
        d = self.fresh()
        self.build(d)
        demo = d / "corpus" / "vtk-examples-python" / "Demo"
        (demo / "SolarDemo.py").rename(demo / "SolarDemoY.py")  # same size
        r = self.build(d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("up to date", r.stdout)

    def test_changed_model_digest_makes_the_store_stale(self):
        d = self.fresh()
        self.build(d, digest="d1")
        r = self.build(d, digest="d2")
        self.assertNotIn("up to date", r.stdout)
        # a search with the new digest against the old store is refused
        self.build(d, digest="d1", extra=("--force",))
        rr, _ = self.retrieve(
            d, "vector-hash-card",
            [task("t", "search", "nebula cloud", ["vtkNebula"])],
            CAEAGENT_HASH_DIGEST="d2")
        self.assertNotEqual(rr.returncode, 0)
        self.assertIn("rebuild", rr.stderr)

    def test_vector_card_backend_finds_a_card(self):
        d = self.fresh()
        self.build(d)
        r, data = self.retrieve(
            d, "vector-hash-card",
            [task("t", "search", "nebula cloud of gas", ["vtkNebula"])],
            CAEAGENT_HASH_DIGEST="d1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.rows(data)["t"]["rank"], 1)


class KeywordCacheTests(Base):
    def test_keyword_index_follows_a_rename(self):
        d = self.fresh()
        t = [task("ex", "search", "pulsarbeat", ["vtkPulsar"])]
        r, data = self.retrieve(d, "keyword", t)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(self.rows(data)["ex"]["results"][0]
                        .endswith("PulsarDemo.py"))
        demo = d / "corpus" / "vtk-examples-python" / "Demo"
        (demo / "PulsarDemo.py").rename(demo / "PulsarDemoX.py")
        r, data = self.retrieve(d, "keyword", t)
        self.assertTrue(self.rows(data)["ex"]["results"][0]
                        .endswith("PulsarDemoX.py"))


if __name__ == "__main__":
    unittest.main()
