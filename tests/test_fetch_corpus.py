"""Behaviour tests for eval/fetch_corpus.py.

The script is run as a command on small fake inputs built in a temporary folder: a fake
tarball (--from-tar, --expected-sha256) and a small local git repository
(--examples-repo, --examples-commit, --examples-ref). Standard library plus the git
command, no VTK, no network.
Run them with: uv run --no-project --python 3.12 python -m unittest discover -s tests
"""
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

FETCHER = Path(__file__).resolve().parent.parent / "eval" / "fetch_corpus.py"

PAGES = {
    "html/classvtkActor.html": b"<html>actor</html>",
    "html/classvtkConeSource.html": b"<html>cone</html>",
    "html/classvtkActor-members.html": b"<html>members</html>",
    "html/classvtkActor__coll__graph.map": b"map",
    "html/classvtkActor__coll__graph.svg": b"<svg/>",
    "html/classRTW_1_1Geometry.html": b"<html>not vtk</html>",
    "html/structvtkThing.html": b"<html>struct</html>",
    "html/vtkActor_8h.html": b"<html>header</html>",
    "html/index.html": b"<html>index</html>",
    "html/doxygen.css": b"css",
}
CLASS_PAGES = ["classvtkActor.html", "classvtkConeSource.html"]
GIT_ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="test@users.noreply.github.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="test@users.noreply.github.com")


def git(cwd, *args):
    done = subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


class FetchCorpusTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.target = self.dir / "out" / "corpus"

    def make_tar(self, members, extra=(), name="docs.tar.gz"):
        """members: name -> bytes. extra: ready TarInfo objects (name, TarInfo, data or None)."""
        path = self.dir / name
        with tarfile.open(path, "w:gz") as tar:
            for member, content in members.items():
                info = tarfile.TarInfo(member)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
            for info, data in extra:
                tar.addfile(info, io.BytesIO(data) if data is not None else None)
        return path

    def run_cmd(self, *args):
        cmd = [sys.executable, str(FETCHER), "--data-dir", str(self.target), *args]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout + done.stderr

    def fetch_tar(self, archive, sha256=None, *more):
        if sha256 is None:
            sha256 = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        return self.run_cmd("--from-tar", str(archive), "--expected-sha256", sha256, "--skip-examples", *more)

    def written(self):
        return sorted(p.relative_to(self.dir).as_posix() for p in self.dir.rglob("*") if p.is_file())

    def make_repo(self):
        repo = self.dir / "examples-repo"
        repo.mkdir()
        git(repo, "init", "--quiet", "-b", "main")
        git(repo, "config", "uploadpack.allowFilter", "true")
        git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
        (repo / "src" / "Python" / "Sub").mkdir(parents=True)
        (repo / "src" / "Cxx").mkdir(parents=True)
        (repo / "src" / "Python" / "Hello.py").write_text("print('first')\n")
        (repo / "src" / "Python" / "Sub" / "Deep.py").write_text("x = 1\n")
        (repo / "src" / "Python" / "notes.md").write_text("notes\n")
        (repo / "src" / "Cxx" / "Other.cxx").write_text("int main() {}\n")
        (repo / "README.md").write_text("top\n")
        git(repo, "add", "-A")
        git(repo, "commit", "--quiet", "-m", "first")
        first = git(repo, "rev-parse", "HEAD")
        (repo / "src" / "Python" / "Hello.py").write_text("print('second')\n")
        git(repo, "commit", "--quiet", "-am", "second")
        second = git(repo, "rev-parse", "HEAD")
        return repo, first, second

    def test_good_tarball_keeps_only_class_pages(self):
        archive = self.make_tar(PAGES)
        code, out = self.fetch_tar(archive)
        self.assertEqual(code, 0, out)
        self.assertIn("RESULT: no problems found", out)
        pages = self.target / "vtk-class-reference"
        self.assertEqual(sorted(p.name for p in pages.iterdir()), CLASS_PAGES)
        self.assertEqual((pages / "classvtkActor.html").read_bytes(), b"<html>actor</html>")
        self.assertIn("class pages: 2", out)
        manifest = json.loads((self.target / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["vtk-class-reference"]["class_pages"], 2)
        self.assertEqual(manifest["vtk-class-reference"]["tarball_sha256"],
                         hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_hash_mismatch_writes_nothing_and_fails(self):
        archive = self.make_tar(PAGES)
        before = self.written()
        code, out = self.fetch_tar(archive, sha256="0" * 64)
        self.assertEqual(code, 1, out)
        self.assertTrue(any(line.startswith("PROBLEM:") and "SHA-256" in line for line in out.splitlines()), out)
        self.assertEqual(self.written(), before)
        self.assertFalse(self.target.exists())

    def test_default_pin_refuses_a_different_file(self):
        archive = self.make_tar(PAGES)
        code, out = self.run_cmd("--from-tar", str(archive), "--skip-examples")
        self.assertEqual(code, 1, out)
        self.assertFalse(self.target.exists())

    def test_missing_tarball_is_an_error(self):
        code, out = self.fetch_tar(self.dir / "nothing.tar.gz", sha256="0" * 64)
        self.assertEqual(code, 2, out)
        self.assertIn("PROBLEM:", out)

    def test_not_a_tarball_is_an_error(self):
        bad = self.dir / "bad.tar.gz"
        bad.write_bytes(b"this is not a tarball")
        code, out = self.fetch_tar(bad)
        self.assertEqual(code, 2, out)
        self.assertFalse((self.target / "vtk-class-reference").exists())

    def test_tarball_without_class_pages_is_refused(self):
        archive = self.make_tar({"html/index.html": b"x"})
        code, out = self.fetch_tar(archive)
        self.assertEqual(code, 1, out)
        self.assertFalse(self.target.exists())

    def test_classvtk_underscore_internal_pages_are_dropped(self):
        archive = self.make_tar({
            "html/classvtkActor.html": b"<html>actor</html>",
            "html/classvtk_1_1detail_1_1smp_1_1vtkSMPToolsImpl.html": b"<html>internal</html>",
            "html/classvtkActor-members.html": b"<html>members</html>",
        })
        code, out = self.fetch_tar(archive)
        self.assertEqual(code, 0, out)
        self.assertEqual([p.name for p in (self.target / "vtk-class-reference").iterdir()],
                         ["classvtkActor.html"])
        manifest = json.loads((self.target / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["vtk-class-reference"]["class_pages"], 1)

    def test_tarball_with_only_classvtk_underscore_pages_is_refused(self):
        archive = self.make_tar({"html/classvtk_1_1detail_1_1smp_1_1vtkSMPToolsImpl.html": b"x"})
        code, out = self.fetch_tar(archive)
        self.assertEqual(code, 1, out)
        self.assertIn("PROBLEM:", out)
        self.assertFalse(self.target.exists())

    def test_unsafe_members_write_nothing_outside_the_target(self):
        cases = {}
        link = tarfile.TarInfo("html/classvtkLink.html")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../secret.txt"
        cases["symlink"] = ({"html/classvtkActor.html": b"ok"}, [(link, None)])
        hard = tarfile.TarInfo("html/classvtkHard.html")
        hard.type = tarfile.LNKTYPE
        hard.linkname = "html/classvtkActor.html"
        cases["hardlink"] = ({"html/classvtkActor.html": b"ok"}, [(hard, None)])
        cases["dotdot"] = ({"../classvtkEscape.html": b"bad", "html/classvtkActor.html": b"ok"}, [])
        cases["absolute"] = ({"/classvtkAbs.html": b"bad", "html/classvtkActor.html": b"ok"}, [])
        cases["backslash"] = ({"..\\classvtkWin.html": b"bad", "html/classvtkActor.html": b"ok"}, [])
        for label, (members, extra) in cases.items():
            with self.subTest(label):
                archive = self.make_tar(members, extra, name=f"{label}.tar.gz")
                code, out = self.fetch_tar(archive)
                self.assertEqual(code, 1, out)
                self.assertIn("PROBLEM:", out)
                self.assertFalse(self.target.exists(), out)
                escaped = [p for p in self.written() if p.endswith(".html") or "secret" in p]
                self.assertEqual(escaped, [], out)

    def test_nested_archive_path_is_ignored_for_the_output_path(self):
        archive = self.make_tar({"deep/er/html/classvtkActor.html": b"ok"})
        code, out = self.fetch_tar(archive)
        self.assertEqual(code, 0, out)
        self.assertEqual([p.name for p in (self.target / "vtk-class-reference").iterdir()], ["classvtkActor.html"])

    def test_second_run_leaves_a_correct_result(self):
        first = self.make_tar(PAGES, name="one.tar.gz")
        self.assertEqual(self.fetch_tar(first)[0], 0)
        second = self.make_tar({"html/classvtkSphereSource.html": b"sphere"}, name="two.tar.gz")
        code, out = self.fetch_tar(second)
        self.assertEqual(code, 0, out)
        self.assertEqual([p.name for p in (self.target / "vtk-class-reference").iterdir()],
                         ["classvtkSphereSource.html"])
        leftovers = [p.name for p in self.target.parent.iterdir() if p.name != "corpus"]
        self.assertEqual(leftovers, [])
        self.assertEqual(sorted(p.name for p in self.target.iterdir()), ["manifest.json", "vtk-class-reference"])

    def test_failed_second_run_keeps_the_earlier_corpus(self):
        good = self.make_tar(PAGES)
        self.assertEqual(self.fetch_tar(good)[0], 0)
        before = self.written()
        code, _out = self.fetch_tar(good, sha256="0" * 64)
        self.assertEqual(code, 1)
        self.assertEqual(self.written(), before)

    def test_examples_from_a_local_repository_keep_only_src_python(self):
        repo, first, _second = self.make_repo()
        code, out = self.run_cmd("--skip-docs", "--examples-repo", str(repo), "--examples-commit", first)
        self.assertEqual(code, 0, out)
        examples = self.target / "vtk-examples-python"
        files = sorted(p.relative_to(examples).as_posix() for p in examples.rglob("*") if p.is_file())
        self.assertEqual(files, ["Hello.py", "Sub/Deep.py", "notes.md"])
        self.assertEqual((examples / "Hello.py").read_text(), "print('first')\n")
        self.assertFalse(list(self.target.rglob(".git")))
        self.assertFalse(list(self.target.rglob("*.cxx")))
        manifest = json.loads((self.target / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["vtk-examples-python"]["commit"], first)
        self.assertEqual(manifest["vtk-examples-python"]["files"], 3)

    def test_examples_commit_mismatch_is_refused(self):
        repo, first, second = self.make_repo()
        code, out = self.run_cmd("--skip-docs", "--examples-repo", str(repo), "--examples-commit", first,
                                 "--examples-ref", second)
        self.assertEqual(code, 1, out)
        self.assertIn("expected " + first, out)
        self.assertFalse(self.target.exists())

    def test_unknown_examples_commit_is_a_fetch_error(self):
        repo, _first, _second = self.make_repo()
        code, out = self.run_cmd("--skip-docs", "--examples-repo", str(repo), "--examples-commit", "0" * 40)
        self.assertEqual(code, 2, out)
        self.assertFalse(self.target.exists())

    def test_short_commit_pin_is_refused(self):
        repo, first, _second = self.make_repo()
        code, out = self.run_cmd("--skip-docs", "--examples-repo", str(repo), "--examples-commit", first[:8])
        self.assertEqual(code, 1, out)

    def test_docs_and_examples_together_and_part_rerun_keeps_the_other(self):
        repo, first, _second = self.make_repo()
        archive = self.make_tar(PAGES)
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        code, out = self.run_cmd("--from-tar", str(archive), "--expected-sha256", sha,
                                 "--examples-repo", str(repo), "--examples-commit", first)
        self.assertEqual(code, 0, out)
        self.assertIn("class pages: 2; example files: 3", out)
        code, out = self.run_cmd("--skip-docs", "--examples-repo", str(repo), "--examples-commit", first)
        self.assertEqual(code, 0, out)
        self.assertIn("class pages: 2; example files: 3", out)
        self.assertTrue((self.target / "vtk-class-reference" / "classvtkActor.html").is_file())


def load_fetcher():
    spec = importlib.util.spec_from_file_location("fetch_corpus_under_test", FETCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SwapInRetryTests(unittest.TestCase):
    """Windows may refuse a rename for a moment while another process holds a file open."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.staging = root / "staging"
        self.data = root / "data"
        for base, text in ((self.staging, "new"), (self.data, "old")):
            (base / "part").mkdir(parents=True)
            (base / "part" / "f.txt").write_text(text, encoding="utf-8")
        self.fetcher = load_fetcher()
        self.real_replace = os.replace
        self.calls = 0
        patcher = mock.patch("time.sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def swap(self, error, times=None):
        """Run swap_in while moving the new data into place raises error (times: None = always)."""
        def replace(src, dst):
            if Path(src) == self.staging / "part":
                self.calls += 1
                if times is None or self.calls <= times:
                    raise error
            self.real_replace(src, dst)

        with mock.patch("os.replace", replace):
            self.fetcher.swap_in(self.staging, self.data, ["part"])

    def content(self):
        return (self.data / "part" / "f.txt").read_text(encoding="utf-8")

    def test_brief_permission_error_is_retried(self):
        self.swap(PermissionError(13, "in use"), times=3)
        self.assertEqual(self.content(), "new")
        self.assertEqual(self.calls, 4)
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), ["part"])

    def test_lasting_permission_error_raises_and_restores_the_old_data(self):
        with self.assertRaises(PermissionError):
            self.swap(PermissionError(13, "in use"))
        self.assertEqual(self.content(), "old")
        self.assertGreater(self.calls, 1)
        self.assertLessEqual(sum(c.args[0] for c in self.sleep.call_args_list), 30)

    def test_other_os_errors_are_not_retried(self):
        with self.assertRaises(OSError):
            self.swap(OSError(28, "no space left"))
        self.assertEqual(self.calls, 1)
        self.sleep.assert_not_called()
        self.assertEqual(self.content(), "old")


if __name__ == "__main__":
    unittest.main()
