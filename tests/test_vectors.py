"""Tests for the vector backends.

Only outside behaviour is checked: eval/build_vectors.py and eval/retrieval.py
are run as subprocesses; their stdout, stderr and exit codes are read. No
model and no network: the embedder "hash" (a hashed bag of words, test only)
stands in for the real ones, and the store is the JSON file store
(--store json). One optional test uses the real Chroma store and is skipped
when chromadb cannot be imported.

The corpus is written to a temporary folder. Its class pages:

    vtkAlpha      short, "alloy sheet metal"
    vtkBeta       short, "banana smoothie recipe"
    vtkDeep       a plain head of about 1000 characters, then 1600 characters
                  of "zirconium alloy": the matching text lies beyond the head
    vtkRepeat     5000 characters of "quartz": many chunks match the query
    vtkQuartzOne  short, "quartz mineral crystal": one match

Chunking rule under test: chunks of 1000 characters, each starting 800
characters after the previous one (200 overlap), the last one reaching the
end of the text.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import chromadb  # noqa: F401
    HAVE_CHROMA = True
except ImportError:
    HAVE_CHROMA = False

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "eval" / "build_vectors.py"
RETRIEVAL = ROOT / "eval" / "retrieval.py"


def page(text):
    return "<html><body><p>%s</p></body></html>" % text


def repeat_to(word_group, length):
    """Repeat a group of words with single spaces, cut to exactly length
    characters and ended on a letter."""
    s = (word_group + " ") * (length // len(word_group) + 2)
    return s[:length].rstrip()


def expected_chunks(length):
    if length <= 1000:
        return 1
    return 1 + -(-(length - 1000) // 800)


def make_corpus(root):
    cls = Path(root) / "vtk-class-reference"
    cls.mkdir(parents=True)
    texts = {
        "vtkAlpha": "alloy sheet metal",
        "vtkBeta": "banana smoothie recipe",
        "vtkDeep": repeat_to("plain filler", 1000) + " "
                   + repeat_to("zirconium alloy", 1600),
        "vtkRepeat": repeat_to("quartz", 5000),
        "vtkQuartzOne": "quartz mineral crystal",
    }
    for name, text in texts.items():
        (cls / ("class%s.html" % name)).write_text(page(text),
                                                   encoding="utf-8")
    (Path(root) / "manifest.json").write_text(json.dumps(
        {"vtk-class-reference": {"source": "vtkDocHtml-9.7.1.tar.gz"}}),
        encoding="utf-8")
    return texts


def tasks_toml(tasks):
    out = []
    for tid, prompt, expected in tasks:
        out.append('[[task]]\nid = "%s"\ntype = "search"\nprompt = "%s"\n'
                   'expected_classes = [%s]\n'
                   % (tid, prompt, ", ".join('"%s"' % e for e in expected)))
    return "\n".join(out)


class VectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.corpus = cls.base / "corpus"
        cls.texts = make_corpus(cls.corpus)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.store_root = tempfile.mkdtemp(dir=self.base)

    def env(self):
        e = dict(os.environ)
        e["CAEAGENT_VECTOR_DIR"] = self.store_root
        return e

    def build(self, variant, store="json", extra=()):
        return subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "hash", "--variant",
             variant, "--corpus", str(self.corpus), "--store", store,
             *extra], capture_output=True, text=True, encoding="utf-8",
            env=self.env())

    def retrieve(self, variant, tasks, k, corpus=None):
        tf = self.base / "tasks.toml"
        tf.write_text(tasks_toml(tasks), encoding="utf-8")
        out = self.base / "out.json"
        if out.exists():
            out.unlink()
        r = subprocess.run(
            [sys.executable, str(RETRIEVAL), "--backend",
             "vector-hash-" + variant, "--corpus",
             str(corpus or self.corpus), "--tasks", str(tf), "--k", str(k),
             "--out", str(out)],
            capture_output=True, text=True, encoding="utf-8",
            env=self.env())
        data = None
        if out.is_file():
            data = json.loads(out.read_text(encoding="utf-8"))
        return r, data

    @staticmethod
    def vector_count(stdout):
        for line in stdout.splitlines():
            if line.startswith("vectors:"):
                return int(line.split(":")[1].strip())
        raise AssertionError("no 'vectors:' line in:\n" + stdout)

    # build script

    def test_head_builds_one_vector_per_document(self):
        r = self.build("head")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.vector_count(r.stdout), 5)

    def test_chunks_cover_the_whole_text_with_overlap(self):
        r = self.build("chunks")
        self.assertEqual(r.returncode, 0, r.stderr)
        want = sum(expected_chunks(len(t)) for t in self.texts.values())
        self.assertEqual(want, 12)
        self.assertEqual(self.vector_count(r.stdout), want)

    def test_build_prints_time_and_size(self):
        r = self.build("head")
        self.assertIn("build time:", r.stdout)
        self.assertIn("disk size:", r.stdout)

    def test_second_build_reuses_unchanged_store(self):
        self.build("head")
        r = self.build("head")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("up to date", r.stdout)
        r = self.build("head", extra=("--force",))
        self.assertNotIn("up to date", r.stdout)

    def test_bad_arguments_exit_2(self):
        r = subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "nope", "--variant",
             "head", "--corpus", str(self.corpus)],
            capture_output=True, text=True, env=self.env())
        self.assertEqual(r.returncode, 2)
        r = subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "hash", "--variant",
             "head", "--corpus", str(self.base / "missing")],
            capture_output=True, text=True, env=self.env())
        self.assertEqual(r.returncode, 2)

    # retrieval

    def test_nearest_document_ranks_first(self):
        self.build("head")
        r, data = self.retrieve("head", [("t", "banana smoothie", ["vtkBeta"]),
                                         ("u", "alloy", ["vtkAlpha"])], 3)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([t["rank"] for t in data["tasks"]], [1, 1])

    def test_head_variant_misses_text_beyond_the_head(self):
        self.build("head")
        r, data = self.retrieve("head", [("t", "zirconium alloy",
                                          ["vtkDeep"])], 1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIsNone(data["tasks"][0]["rank"])

    def test_chunks_variant_finds_text_beyond_the_head(self):
        self.build("chunks")
        r, data = self.retrieve("chunks", [("t", "zirconium alloy",
                                            ["vtkDeep"])], 1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(data["tasks"][0]["rank"], 1)

    def test_chunk_hits_reduce_to_distinct_documents(self):
        # vtkRepeat has 6 chunks that all match "quartz" better than
        # vtkQuartzOne; the top 2 documents must still be two documents.
        self.build("chunks")
        r, data = self.retrieve("chunks", [("t", "quartz", ["vtkQuartzOne"])],
                                2)
        self.assertEqual(r.returncode, 0, r.stderr)
        row = data["tasks"][0]
        self.assertEqual(row["classes"], ["vtkRepeat", "vtkQuartzOne"])
        self.assertEqual(row["rank"], 2)

    def test_k_larger_than_document_count_returns_each_document_once(self):
        self.build("chunks")
        r, data = self.retrieve("chunks", [("t", "quartz", ["vtkBeta"])], 9)
        self.assertEqual(r.returncode, 0, r.stderr)
        classes = data["tasks"][0]["classes"]
        self.assertEqual(len(classes), 5)
        self.assertEqual(len(set(classes)), 5)
        self.assertEqual(classes[:2], ["vtkRepeat", "vtkQuartzOne"])

    def test_table_has_query_time(self):
        self.build("head")
        r, data = self.retrieve("head", [("t", "alloy", ["vtkAlpha"])], 3)
        self.assertIn("mean query time", r.stderr)
        self.assertNotIn("mean query time", r.stdout)
        self.assertGreaterEqual(data["totals"]["mean_query_ms"], 0)

    # missing and stale stores

    def test_missing_store_asks_for_the_build_script(self):
        r, _ = self.retrieve("head", [("t", "alloy", ["vtkAlpha"])], 3)
        self.assertEqual(r.returncode, 2)
        self.assertIn("build_vectors.py", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_store_of_a_changed_corpus_asks_for_a_rebuild(self):
        self.build("head")
        other = self.base / "corpus2"
        shutil.copytree(self.corpus, other)
        extra = other / "vtk-class-reference" / "classvtkGamma.html"
        extra.write_text(page("gamma text"), encoding="utf-8")
        r, _ = self.retrieve("head", [("t", "alloy", ["vtkAlpha"])], 3,
                             corpus=other)
        self.assertEqual(r.returncode, 2)
        self.assertIn("build_vectors.py", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    @unittest.skipUnless(HAVE_CHROMA, "chromadb is not importable")
    def test_chroma_store_gives_the_same_ranks(self):
        r = self.build("chunks", store="chroma")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.vector_count(r.stdout), 12)
        r, data = self.retrieve("chunks", [("t", "quartz", ["vtkQuartzOne"])],
                                2)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(data["tasks"][0]["classes"],
                         ["vtkRepeat", "vtkQuartzOne"])


if __name__ == "__main__":
    unittest.main()
