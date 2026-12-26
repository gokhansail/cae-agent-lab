"""Behaviour tests for eval/fetch_data.py.

The script is run as a command on a small fake zip built in a temporary folder
(--from-zip, --expected-sha256, --data-dir). Standard library only, no VTK, no network.
Run them with: uv run --no-project --python 3.12 python -m unittest discover -s tests
"""
import hashlib
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

FETCHER = Path(__file__).resolve().parent.parent / "eval" / "fetch_data.py"

VTK_TEXT = b"# vtk DataFile Version 2.0\nfake\n"
CSV_TEXT = b"id,surf,x,y,z,ver_xdisp\n1,1,0,0,0,0\n"
GOOD_MEMBERS = {"148.vtk": VTK_TEXT, "148field.csv": CSV_TEXT, "README.txt": b"not used"}


class FetchDataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.target = self.dir / "out" / "data"

    def make_zip(self, members, name="sample.zip"):
        path = self.dir / name
        with zipfile.ZipFile(path, "w") as zf:
            for member, content in members.items():
                zf.writestr(member, content)
        return path

    def fetch(self, archive, sha256=None):
        if sha256 is None:
            sha256 = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        cmd = [sys.executable, str(FETCHER), "--from-zip", str(archive), "--data-dir", str(self.target),
               "--expected-sha256", sha256]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr

    def written(self):
        return sorted(p.relative_to(self.dir).as_posix() for p in self.dir.rglob("*") if p.is_file())

    def test_good_zip_extracts_only_the_two_files(self):
        archive = self.make_zip(GOOD_MEMBERS)
        code, out = self.fetch(archive)
        self.assertEqual(code, 0, out)
        self.assertIn("RESULT: no problems found", out)
        self.assertEqual(sorted(p.name for p in self.target.iterdir()), ["148.vtk", "148field.csv"])
        self.assertEqual((self.target / "148.vtk").read_bytes(), VTK_TEXT)
        self.assertEqual((self.target / "148field.csv").read_bytes(), CSV_TEXT)

    def test_hash_mismatch_writes_nothing_and_fails(self):
        archive = self.make_zip(GOOD_MEMBERS)
        before = self.written()
        code, out = self.fetch(archive, sha256="0" * 64)
        self.assertEqual(code, 1, out)
        self.assertTrue(any(line.startswith("PROBLEM:") and "SHA-256" in line for line in out.splitlines()), out)
        self.assertEqual(self.written(), before)
        self.assertFalse(self.target.exists())

    def test_default_pin_refuses_a_different_file(self):
        archive = self.make_zip(GOOD_MEMBERS)
        cmd = [sys.executable, str(FETCHER), "--from-zip", str(archive), "--data-dir", str(self.target)]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertFalse(self.target.exists())

    def test_zip_missing_a_member_is_refused(self):
        archive = self.make_zip({"148.vtk": VTK_TEXT, "README.txt": b"x"})
        code, out = self.fetch(archive)
        self.assertEqual(code, 1, out)
        self.assertIn("148field.csv", out)
        self.assertFalse(self.target.exists())

    def test_member_that_is_not_the_expected_file_type_is_refused(self):
        archive = self.make_zip({"148.vtk": b"something else", "148field.csv": CSV_TEXT})
        code, out = self.fetch(archive)
        self.assertEqual(code, 1, out)
        self.assertFalse((self.target / "148.vtk").exists())

    def test_unsafe_paths_in_the_archive_are_not_extracted(self):
        members = dict(GOOD_MEMBERS)
        members["../escape.txt"] = b"bad"
        members["sub/148.vtk"] = b"# vtk DataFile nested"
        members["/abs_escape.txt"] = b"bad"
        archive = self.make_zip(members)
        code, out = self.fetch(archive)
        self.assertEqual(code, 0, out)
        self.assertFalse((self.dir / "escape.txt").exists())
        self.assertFalse((self.target.parent / "escape.txt").exists())
        self.assertEqual(sorted(p.name for p in self.target.iterdir()), ["148.vtk", "148field.csv"])
        self.assertEqual((self.target / "148.vtk").read_bytes(), VTK_TEXT)
        self.assertFalse(any("escape" in path for path in self.written()))

    def test_member_found_only_under_an_unsafe_path_counts_as_missing(self):
        archive = self.make_zip({"../148.vtk": VTK_TEXT, "148field.csv": CSV_TEXT})
        code, out = self.fetch(archive)
        self.assertEqual(code, 1, out)
        self.assertFalse((self.dir / "out" / "148.vtk").exists())
        self.assertFalse(self.target.exists())

    def test_missing_zip_file_is_an_error(self):
        code, out = self.fetch(self.dir / "nothing.zip", sha256="0" * 64)
        self.assertEqual(code, 2, out)
        self.assertIn("PROBLEM:", out)


if __name__ == "__main__":
    unittest.main()
