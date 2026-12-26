#!/usr/bin/env python3
"""Download the SimJEB sample and extract the two files the base project needs.

Standard library only. See eval/DATA.md for what the data is.

Usage:
    python eval/fetch_data.py [--data-dir DIR] [--from-zip PATH] [--expected-sha256 HEX]

The zip (Harvard Dataverse, DOI 10.7910/DVN/XFUWJG, version 4.0) is checked against
a pinned SHA-256 (and, for the pinned file, its size) before anything is written.
Only 148.vtk and 148field.csv are extracted, by exact member name; no other
member and no path from the archive is used. Both files are checked after
extraction (VTK header line, CSV header line).

--from-zip uses a local zip instead of the network. --expected-sha256 replaces
the pin (for tests); the size check applies to the pinned file only.

Exit code: 0 when both files are in place, 1 when the content is wrong (hash,
size, missing member, bad file), 2 when the zip cannot be fetched or read.
"PROBLEM:" starts one problem, "RESULT:" ends the run (same lines as check_tasks.py).
"""
import argparse
import hashlib
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://dataverse.harvard.edu/api/access/datafile/4640735"
PINNED_SHA256 = "ce91d436cc29f6c1e51aa7ee7ec6174d054f7d8370006ad15eae97da37c1c62f"
PINNED_SIZE = 31361550
USER_AGENT = "Mozilla/5.0 (data fetch script)"
MEMBERS = {"148.vtk": b"# vtk DataFile", "148field.csv": b"id,surf,x,y,z,"}
HERE = Path(__file__).resolve().parent


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(target):
    """Download with urllib. When Python cannot verify the server certificate chain
    (seen on Windows, where the server omits an intermediate certificate), use curl,
    which verifies it too. Certificate checks are never switched off."""
    request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
    except urllib.error.URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError) or not shutil.which("curl"):
            raise
        done = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                               "--user-agent", USER_AGENT, "--output", str(target), URL],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise OSError(f"curl failed: {done.stderr.strip()}")


def extract(archive, data_dir):
    """Extract the two named members. Returns a list of problem texts (empty when fine)."""
    with zipfile.ZipFile(archive) as zf:
        names = {info.filename for info in zf.infolist() if not info.is_dir()}
        missing = [name for name in MEMBERS if name not in names]
        if missing:
            return [f"the zip has no member named {', '.join(missing)}"]
        data_dir.mkdir(parents=True, exist_ok=True)
        for name, start in MEMBERS.items():
            part = data_dir / (name + ".part")
            with zf.open(name) as source, open(part, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            with open(part, "rb") as check:
                head = check.read(len(start))
            if head != start:
                part.unlink()
                return [f"{name} does not look like the expected file type"]
            os.replace(part, data_dir / name)
    return []


def run(args, out):
    expected = (args.expected_sha256 or PINNED_SHA256).lower()
    pinned = expected == PINNED_SHA256
    temp_dir = None
    try:
        if args.from_zip:
            archive = Path(args.from_zip)
            if not archive.is_file():
                print(f"PROBLEM: cannot read {archive}: no such file", file=out)
                return 2
        else:
            temp_dir = tempfile.mkdtemp(prefix="fetch_data_")
            archive = Path(temp_dir) / "download.zip"
            try:
                download(archive)
            except OSError as error:
                print(f"PROBLEM: download failed: {error}", file=out)
                return 2
        problems = []
        size = archive.stat().st_size
        if pinned and size != PINNED_SIZE:
            problems.append(f"zip size is {size} bytes, expected {PINNED_SIZE}")
        actual = sha256_of(archive)
        if actual != expected:
            problems.append(f"zip SHA-256 is {actual}, expected {expected}")
        if not problems:
            try:
                problems = extract(archive, Path(args.data_dir))
            except (OSError, zipfile.BadZipFile) as error:
                print(f"PROBLEM: cannot read the zip: {error}", file=out)
                return 2
        for line in problems:
            print(f"PROBLEM: {line}", file=out)
        if problems:
            print(f"RESULT: {len(problems)} problem(s), nothing usable was written", file=out)
            return 1
        print(f"RESULT: no problems found, {', '.join(MEMBERS)} are in {Path(args.data_dir)}", file=out)
        return 0
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch the SimJEB sample files for the eval base project.")
    parser.add_argument("--data-dir", default=str(HERE / "data"), help="target folder (default eval/data)")
    parser.add_argument("--from-zip", help="use this local zip instead of downloading")
    parser.add_argument("--expected-sha256", help="replace the pinned SHA-256 (for tests)")
    return run(parser.parse_args(argv), sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
