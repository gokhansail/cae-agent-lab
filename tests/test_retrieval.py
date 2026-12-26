"""Tests for eval/retrieval.py.

The script is run as a subprocess. Checked: its stdout, exit code and the JSON
file written by --out. The fixture corpus has the layout of the real one
(flat class pages, examples folder, manifest.json) and the fixture task file
has five tasks with known outcomes:

    s-rank1    search  hit at rank 1
    s-rank2    search  hit at rank 2 (a page with more matches ranks first)
    s-example  search  miss: only example files match, and they name no class
    c-miss     code    miss (the expected class is not in the corpus)
    c-alt      code    hit at rank 1 through the second alternative
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "eval" / "retrieval.py"
FIX = Path(__file__).resolve().parent / "fixtures" / "retrieval"
CORPUS = FIX / "corpus"
TASKS = FIX / "tasks.toml"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, text=True, encoding="utf-8")


def row_cells(stdout, task_id):
    """Cells of the Markdown table row that starts with the task id."""
    for line in stdout.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and cells and cells[0] == task_id:
            return cells
    raise AssertionError("no table row for " + task_id + " in:\n" + stdout)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.json_path = Path(cls.tmp.name) / "out.json"
        cls.result = run("--backend", "keyword", "--corpus", str(CORPUS),
                         "--tasks", str(TASKS), "--out", str(cls.json_path))
        cls.data = None
        if cls.json_path.is_file():
            cls.data = json.loads(cls.json_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exit_code_zero(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr)

    def test_header_block(self):
        out = self.result.stdout
        self.assertIn("keyword", out)
        self.assertIn("9.7.1", out)  # VTK version from the corpus manifest
        self.assertIn("tasks.toml", out)
        self.assertRegex(out, r"\d{4}-\d{2}-\d{2}")  # date

    def test_hit_at_rank_1(self):
        self.assertEqual(row_cells(self.result.stdout, "s-rank1")[2], "1")

    def test_hit_at_lower_rank(self):
        self.assertEqual(row_cells(self.result.stdout, "s-rank2")[2], "2")

    def test_miss_shows_dash(self):
        self.assertEqual(row_cells(self.result.stdout, "c-miss")[2], "-")

    def test_alternative_counts(self):
        self.assertEqual(row_cells(self.result.stdout, "c-alt")[2], "1")

    def test_example_file_never_counts_as_class(self):
        # Examples named Gizmo.py and vtkGizmo.py match the query strongly,
        # but no class page does: the task must be a miss.
        cells = row_cells(self.result.stdout, "s-example")
        self.assertEqual(cells[2], "-")

    def test_type_column(self):
        self.assertEqual(row_cells(self.result.stdout, "s-rank1")[1], "search")
        self.assertEqual(row_cells(self.result.stdout, "c-miss")[1], "code")

    def test_class_column_lists_ranked_classes(self):
        self.assertIn("vtkMany", row_cells(self.result.stdout, "s-rank2")[-1])

    def test_totals_in_stdout(self):
        out = self.result.stdout
        self.assertRegex(out, r"(?i)search\D*2\D+3")
        self.assertRegex(out, r"(?i)code\D*1\D+2")
        self.assertRegex(out, r"(?i)all\D*3\D+5")

    def test_json_content(self):
        d = self.data
        self.assertIsNotNone(d, "no JSON file written")
        self.assertEqual(d["backend"], "keyword")
        self.assertEqual(d["k"], 5)
        self.assertEqual(d["vtk_version"], "9.7.1")
        self.assertIn("tasks.toml", d["tasks_file"])
        self.assertRegex(d["date"], r"^\d{4}-\d{2}-\d{2}")
        rows = {r["id"]: r for r in d["tasks"]}
        self.assertEqual(set(rows), {"s-rank1", "s-rank2", "s-example",
                                     "c-miss", "c-alt"})
        self.assertEqual(rows["s-rank1"]["rank"], 1)
        self.assertEqual(rows["s-rank2"]["rank"], 2)
        self.assertIsNone(rows["c-miss"]["rank"])
        self.assertEqual(rows["c-alt"]["type"], "code")
        t = d["totals"]
        self.assertEqual((t["search_hits"], t["search_total"]), (2, 3))
        self.assertEqual((t["code_hits"], t["code_total"]), (1, 2))
        self.assertEqual((t["all_hits"], t["all_total"]), (3, 5))

    def test_deterministic_apart_from_date(self):
        again = run("--backend", "keyword", "--corpus", str(CORPUS),
                    "--tasks", str(TASKS))

        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("s-rank1", again.stdout)

        def strip(s):
            return re.sub(r"\d{4}-\d{2}-\d{2}", "DATE", s)
        self.assertEqual(strip(again.stdout), strip(self.result.stdout))

    def test_k_limits_the_top_results(self):
        out = Path(self.tmp.name) / "k1.json"
        r = run("--backend", "keyword", "--corpus", str(CORPUS),
                "--tasks", str(TASKS), "--k", "1", "--out", str(out))
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(d["k"], 1)
        rows = {x["id"]: x for x in d["tasks"]}
        self.assertIsNone(rows["s-rank2"]["rank"])  # was rank 2
        self.assertEqual(rows["s-rank1"]["rank"], 1)

    def test_version_unknown_without_manifest(self):
        # The run builds an index cache for the temporary corpus path; remove
        # whatever cache files appeared so that they do not pile up.
        cache_dir = ROOT / ".cache" / "caeagent"
        before = set(cache_dir.glob("*")) if cache_dir.is_dir() else set()

        def cleanup():
            if cache_dir.is_dir():
                for f in set(cache_dir.glob("*")) - before:
                    f.unlink()
        self.addCleanup(cleanup)
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            shutil.copytree(CORPUS, corpus)
            (corpus / "manifest.json").unlink()
            r = run("--backend", "keyword", "--corpus", str(corpus),
                    "--tasks", str(TASKS))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("unknown", r.stdout)

    def test_unknown_backend_exits_nonzero(self):
        r = run("--backend", "nosuch", "--corpus", str(CORPUS),
                "--tasks", str(TASKS))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("nosuch", r.stderr)
        self.assertIn("keyword", r.stderr)  # lists the known backends


if __name__ == "__main__":
    unittest.main()
