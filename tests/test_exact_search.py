"""Exact vector search.

The same query on the same store must return the same ranked list in every
launch. Checked from outside: the store is opened fresh, queried, and the
result is compared with a brute-force ranking of the stored vectors
(1 - cosine similarity, ties by id). Chroma tests are skipped without chromadb.
No model, no network.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import chromadb  # noqa: F401
    import numpy as np
    HAVE_CHROMA = True
except ImportError:
    HAVE_CHROMA = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from caeagent import vectorstore  # noqa: E402
from test_vectors import (RETRIEVAL, BUILD, make_corpus,  # noqa: E402
                                tasks_toml)

DIM = 32


def brute_force(rows, query, k):
    q = np.asarray(query, dtype=np.float64)
    out = []
    for i, m, e in rows:
        v = np.asarray(e, dtype=np.float64)
        d = 1.0 - float(v @ q) / (np.linalg.norm(v) * np.linalg.norm(q))
        out.append((d, i, m))
    out.sort(key=lambda t: (t[0], t[1]))
    return [(i, m, d) for d, i, m in out[:k]]


def make_rows(n, seed=1):
    rng = np.random.default_rng(seed)
    return [("id%03d" % j, {"path": "p%d" % j},
             rng.standard_normal(DIM).tolist()) for j in range(n)]


def fill(kind, path, rows):
    store = vectorstore.open_store(kind, path)
    store.add([r[0] for r in rows], [""] * len(rows), [r[1] for r in rows],
              [r[2] for r in rows])
    store.save()


@unittest.skipUnless(HAVE_CHROMA, "chromadb is not importable")
class ExactSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        # Chroma keeps vectors as float32: rank what is really stored
        self.rows = [(i, m, np.asarray(e, dtype=np.float32).tolist())
                     for i, m, e in make_rows(300)]
        self.query = np.random.default_rng(7).standard_normal(DIM).tolist()

    def _ranked(self, got):
        return [(i, m) for i, m, _ in got]

    def test_chroma_equals_brute_force(self):
        path = Path(self.tmp.name) / "c"
        fill("chroma", path, self.rows)
        for k in (1, 5, 50, 300, 500):
            got = vectorstore.open_store("chroma", path).query(self.query, k)
            want = brute_force(self.rows, self.query, k)
            self.assertEqual(self._ranked(got), self._ranked(want))
            for g, w in zip(got, want):
                self.assertAlmostEqual(g[2], w[2], places=6)

    def test_two_fresh_opens_give_the_same_list(self):
        path = Path(self.tmp.name) / "c"
        fill("chroma", path, self.rows)
        a = vectorstore.open_store("chroma", path).query(self.query, 5)
        b = vectorstore.open_store("chroma", path).query(self.query, 5)
        self.assertEqual(a, b)

    def test_equal_distances_order_by_id(self):
        same = [0.5] * DIM
        rows = [("b", {"n": 1}, same), ("c", {"n": 2}, same),
                ("a", {"n": 3}, same), ("d", {"n": 4}, [-v for v in same])]
        for kind in ("chroma", "json"):
            path = Path(self.tmp.name) / kind
            fill(kind, path, rows)
            got = vectorstore.open_store(kind, path).query(same, 4)
            self.assertEqual([g[0] for g in got], ["a", "b", "c", "d"], kind)

    def test_json_store_ties_by_id_not_add_order(self):
        path = Path(self.tmp.name) / "j"
        v = [1.0, 0.0, 0.0]
        fill("json", path, [("z", {}, v), ("m", {}, v), ("a", {}, v)])
        got = vectorstore.open_store("json", path).query(v, 3)
        self.assertEqual([g[0] for g in got], ["a", "m", "z"])

    def test_retrieval_vector_rows_identical_twice(self):
        base = Path(self.tmp.name)
        corpus = base / "corpus"
        make_corpus(corpus)
        env = dict(os.environ)
        env["CAEAGENT_VECTOR_DIR"] = str(base / "vec")
        r = subprocess.run(
            [sys.executable, str(BUILD), "--embedder", "hash", "--variant",
             "chunks", "--corpus", str(corpus), "--store", "chroma"],
            capture_output=True, text=True, encoding="utf-8", env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        tf = base / "tasks.toml"
        tf.write_text(tasks_toml([("t1", "quartz", ["vtkQuartzOne"]),
                                  ("t2", "alloy", ["vtkAlpha"])]),
                      encoding="utf-8")
        results = []
        for n in range(2):
            out = base / ("out%d.json" % n)
            r = subprocess.run(
                [sys.executable, str(RETRIEVAL), "--backend",
                 "vector-hash-chunks", "--corpus", str(corpus), "--tasks",
                 str(tf), "--k", "5", "--out", str(out)],
                capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            data = json.loads(out.read_text(encoding="utf-8"))
            results.append([t["classes"] for t in data["tasks"]])
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
