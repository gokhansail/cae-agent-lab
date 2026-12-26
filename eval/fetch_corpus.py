#!/usr/bin/env python3
"""Fetch the pinned RAG corpus: VTK class reference pages and VTK Python examples.

Standard library plus the git command. The class reference is the release
tarball from https://vtk.org/files/release/9.7/ (BSD-3-Clause); the examples are
from https://gitlab.kitware.com/vtk/vtk-examples (Apache-2.0).

Usage:
    python eval/fetch_corpus.py [--data-dir DIR] [--skip-docs] [--skip-examples]
        [--from-tar PATH] [--expected-sha256 HEX]
        [--examples-repo PATH_OR_URL] [--examples-commit SHA] [--examples-ref REF]

Class reference: vtkDocHtml-9.7.1.tar.gz is checked against a pinned size and SHA-256
before anything is read from it. Only regular files whose base name matches
classvtk*.html (not the "-members" pages, not the C++ internal classvtk_*.html pages) are kept, written flat into
DIR/vtk-class-reference/ under their base name. The archive is untrusted: nothing is
extracted with extractall; links, device entries, absolute paths, ".." and drive
prefixes are refused (the run fails, nothing usable is written); the output path is
built from the base name only.

Examples: a shallow, partial, sparse git fetch of one pinned commit of vtk/vtk-examples
(GIT_LFS_SKIP_SMUDGE=1), folder src/Python only. The checked-out commit must equal the
pin. All regular files of src/Python are copied (symbolic links are skipped) into
DIR/vtk-examples-python/, keeping the folder layout, without any .git folder. The
scripts are data: they are never imported or executed.

Everything is built in a temporary sibling folder of DIR and swapped in at the end, so a
failed or repeated run never leaves a half-replaced corpus. DIR/manifest.json records the
pins and counts of what is in DIR.

--from-tar uses a local tarball instead of the network. --expected-sha256 replaces the
tarball pin (for tests); the size check applies to the pinned hash only.
--examples-repo, --examples-commit and --examples-ref replace the repository, the pinned
commit and the thing to fetch (default: the commit itself); the checked-out commit must
still equal --examples-commit. --skip-docs and --skip-examples leave a part out.

Exit code: 0 when the corpus is in place, 1 when the content is wrong (hash, size, unsafe
archive member, commit mismatch, nothing found), 2 when something cannot be fetched or read.
"PROBLEM:" starts one problem, "RESULT:" ends the run (same lines as fetch_data.py).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DOC_URL = "https://vtk.org/files/release/9.7/vtkDocHtml-9.7.1.tar.gz"
DOC_SHA256 = "e6262e3a80a438bf9271ab37739061b551a1861c3457390a30623bed125c6c93"
DOC_SIZE = 209973178
EXAMPLES_REPO = "https://gitlab.kitware.com/vtk/vtk-examples.git"
EXAMPLES_COMMIT = "d4fb4767dcd627bbb1a1f61ef24949f0702fcf3b"
EXAMPLES_FOLDER = "src/Python"
USER_AGENT = "Mozilla/5.0 (corpus fetch script)"
DOCS_DIR = "vtk-class-reference"
EXAMPLES_DIR = "vtk-examples-python"
MANIFEST = "manifest.json"
CLASS_PAGE = re.compile(r"classvtk(?!_).*\.html")
HERE = Path(__file__).resolve().parent


class Fetch2(Exception):
    """Something could not be fetched or read (exit code 2)."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def force_rmtree(path):
    """Remove a folder or a file; read-only files (git objects) are made writable first."""
    if not Path(path).is_dir():
        os.chmod(path, stat.S_IWRITE)
        os.remove(path)
        return

    def fix(func, target, _info):
        os.chmod(target, stat.S_IWRITE)
        func(target)
    shutil.rmtree(path, onerror=fix)


def download(target):
    """Download with urllib. When Python cannot verify the server certificate chain
    (seen on Windows), use curl, which verifies it too. Certificate checks are never
    switched off."""
    request = urllib.request.Request(DOC_URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
    except urllib.error.URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError) or not shutil.which("curl"):
            raise
        done = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                               "--user-agent", USER_AGENT, "--output", str(target), DOC_URL],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise OSError(f"curl failed: {done.stderr.strip()}")


def unsafe_reason(member):
    """Why an archive member must be refused, or None when it is fine."""
    if not (member.isreg() or member.isdir()):
        return "is not a regular file or folder (link or special entry)"
    name = member.name
    if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        return "has an absolute path"
    if ".." in re.split(r"[/\\]", name):
        return "has a '..' path part"
    return None


def extract_docs(archive, out_dir):
    """Keep only class pages, flat, by base name. Returns (count, problems)."""
    problems = []
    count = 0
    seen = set()
    out_dir.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            reason = unsafe_reason(member)
            if reason:
                problems.append(f"archive member {member.name!r} {reason}")
                continue
            if not member.isreg():
                continue
            base = member.name.replace("\\", "/").rsplit("/", 1)[-1]
            if not CLASS_PAGE.fullmatch(base) or base.endswith("-members.html"):
                continue
            if base in seen:
                problems.append(f"two class pages share the base name {base}")
                continue
            seen.add(base)
            source = tar.extractfile(member)
            with open(out_dir / base, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            count += 1
    if not problems and count == 0:
        problems.append("the tarball holds no class pages (classvtk*.html)")
    return count, problems


def git(args, cwd, check_what):
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    try:
        done = subprocess.run(["git", "-c", "protocol.file.allow=always", *args], cwd=cwd, env=env,
                              capture_output=True, text=True)
    except OSError as error:
        raise Fetch2(f"cannot run git: {error}")
    if done.returncode != 0:
        raise Fetch2(f"{check_what} failed: {done.stderr.strip().splitlines()[-1] if done.stderr.strip() else done.returncode}")
    return done.stdout.strip()


def fetch_examples(repo, commit, ref, out_dir):
    """Shallow partial sparse fetch of one commit. Returns (count, problems)."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return 0, [f"the commit pin {commit!r} is not a full 40-character hex id"]
    work = Path(tempfile.mkdtemp(prefix="fetch_corpus_git_"))
    try:
        git(["init", "--quiet"], work, "git init")
        git(["remote", "add", "origin", repo], work, "git remote add")
        git(["config", "extensions.partialClone", "origin"], work, "git config")
        git(["sparse-checkout", "set", "--cone", EXAMPLES_FOLDER], work, "git sparse-checkout")
        git(["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", ref or commit], work,
            "git fetch")
        git(["checkout", "--quiet", "--detach", "FETCH_HEAD"], work, "git checkout")
        head = git(["rev-parse", "HEAD"], work, "git rev-parse")
        if head != commit:
            return 0, [f"checked-out commit is {head}, expected {commit}"]
        source = work / EXAMPLES_FOLDER
        if not source.is_dir():
            return 0, [f"the commit has no {EXAMPLES_FOLDER} folder"]
        count = 0
        for path in sorted(source.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            target = out_dir / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            count += 1
        if count == 0:
            return 0, [f"{EXAMPLES_FOLDER} holds no files"]
        return count, []
    finally:
        force_rmtree(work)


def disk_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def replace_with_retry(src, dst):
    """os.replace that waits out a short PermissionError.

    On Windows a virus scanner, the indexer or a folder walk can hold a file open for a
    moment, and the rename is refused. Waits add up to under 30 seconds.
    """
    for wait in (0.1, 0.2, 0.5, 1, 2, 4, 4, 4, 4, 4, 4):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(src, dst)


def swap_in(staging, data_dir, names):
    """Replace data_dir/<name> by staging/<name> for each name; the old one is restored on failure."""
    done = []
    try:
        for name in names:
            dest = data_dir / name
            old = None
            if dest.exists():
                old = data_dir / (".old-" + name)
                if old.exists():
                    force_rmtree(old)
                replace_with_retry(dest, old)
            done.append((dest, old))
            replace_with_retry(staging / name, dest)
    except OSError:
        for dest, old in reversed(done):
            if dest.exists():
                force_rmtree(dest)
            if old:
                replace_with_retry(old, dest)
        raise
    for _dest, old in done:
        if old and old.exists():
            force_rmtree(old)


def run(args, out):
    data_dir = Path(args.data_dir)
    expected = (args.expected_sha256 or DOC_SHA256).lower()
    pinned = expected == DOC_SHA256
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".corpus-staging-", dir=data_dir.parent))
    dl_dir = None
    built = {}
    problems = []
    try:
        if not args.skip_docs:
            if args.from_tar:
                archive = Path(args.from_tar)
                if not archive.is_file():
                    print(f"PROBLEM: cannot read {archive}: no such file", file=out)
                    return 2
            else:
                dl_dir = tempfile.mkdtemp(prefix="fetch_corpus_")
                archive = Path(dl_dir) / "download.tar.gz"
                try:
                    download(archive)
                except OSError as error:
                    print(f"PROBLEM: download failed: {error}", file=out)
                    return 2
            size = archive.stat().st_size
            if pinned and size != DOC_SIZE:
                problems.append(f"tarball size is {size} bytes, expected {DOC_SIZE}")
            actual = sha256_of(archive)
            if actual != expected:
                problems.append(f"tarball SHA-256 is {actual}, expected {expected}")
            if not problems:
                try:
                    count, found = extract_docs(archive, staging / DOCS_DIR)
                except (OSError, tarfile.TarError, EOFError) as error:
                    print(f"PROBLEM: cannot read the tarball: {error}", file=out)
                    return 2
                problems += found
                built[DOCS_DIR] = {"source": DOC_URL if pinned else "local tarball",
                                   "tarball_sha256": actual, "tarball_size": size,
                                   "layout": "flat, by base name", "class_pages": count}
        if not args.skip_examples and not problems:
            repo = args.examples_repo or EXAMPLES_REPO
            commit = (args.examples_commit or EXAMPLES_COMMIT).lower()
            try:
                count, found = fetch_examples(repo, commit, args.examples_ref, staging / EXAMPLES_DIR)
            except Fetch2 as error:
                print(f"PROBLEM: {error}", file=out)
                return 2
            problems += found
            built[EXAMPLES_DIR] = {"source": EXAMPLES_REPO if not args.examples_repo else "local repository",
                                   "commit": commit, "folder": EXAMPLES_FOLDER, "files": count}
        for line in problems:
            print(f"PROBLEM: {line}", file=out)
        if problems:
            print(f"RESULT: {len(problems)} problem(s), nothing usable was written", file=out)
            return 1
        if not built:
            print("RESULT: nothing to do (both parts skipped)", file=out)
            return 0
        manifest = {}
        old_manifest = data_dir / MANIFEST
        if old_manifest.is_file():
            try:
                manifest = json.loads(old_manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
        manifest.update(built)
        data_dir.mkdir(parents=True, exist_ok=True)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            swap_in(staging, data_dir, [*built, MANIFEST])
        except OSError as error:
            print(f"PROBLEM: cannot put the corpus in place: {error}", file=out)
            return 2
        if DOCS_DIR in built:
            print(f"class reference: {built[DOCS_DIR]['source']}", file=out)
            print(f"  tarball SHA-256 {built[DOCS_DIR]['tarball_sha256']}", file=out)
        if EXAMPLES_DIR in built:
            print(f"examples: {built[EXAMPLES_DIR]['source']} commit {built[EXAMPLES_DIR]['commit']}", file=out)
        pages = manifest.get(DOCS_DIR, {}).get("class_pages", 0)
        files = manifest.get(EXAMPLES_DIR, {}).get("files", 0)
        total = sum(disk_bytes(data_dir / name) for name in (DOCS_DIR, EXAMPLES_DIR) if (data_dir / name).is_dir())
        print(f"class pages: {pages}; example files: {files}; bytes on disk: {total}", file=out)
        print(f"RESULT: no problems found, corpus is in {data_dir}", file=out)
        return 0
    finally:
        if dl_dir:
            shutil.rmtree(dl_dir, ignore_errors=True)
        if staging.exists():
            force_rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch the pinned RAG corpus (class reference pages and Python examples).")
    parser.add_argument("--data-dir", default=str(HERE / "data" / "corpus"), help="target folder (default eval/data/corpus)")
    parser.add_argument("--skip-docs", action="store_true", help="do not fetch the class reference")
    parser.add_argument("--skip-examples", action="store_true", help="do not fetch the examples")
    parser.add_argument("--from-tar", help="use this local tarball instead of downloading")
    parser.add_argument("--expected-sha256", help="replace the pinned tarball SHA-256 (for tests)")
    parser.add_argument("--examples-repo", help="replace the examples repository (path or URL, for tests)")
    parser.add_argument("--examples-commit", help="replace the pinned examples commit (for tests)")
    parser.add_argument("--examples-ref", help="what to fetch instead of the commit itself (for tests)")
    return run(parser.parse_args(argv), sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
