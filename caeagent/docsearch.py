"""Plain keyword search over the documentation corpus.

No BM25 and no vectors: this is the baseline vector search is measured against.
The corpus is stripped to plain text once, kept in an index file, and each
query scans that index.
"""

import ast
import hashlib
import html
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

from caeagent.doxypage import is_nested_type_file, parse_class_page

# Page types that go into the index. Class pages are HTML; the
# examples are Python files and Markdown descriptions.
INDEXED_SUFFIXES = {".html", ".md", ".py"}

# Where the index is stored: a folder in the repository root, never inside
# the corpus or the tests. It is not committed (.gitignore).
# CAEAGENT_INDEX_DIR moves the index file elsewhere (the tests use it).
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "caeagent"

TOP_N = 5
SNIPPET_CHARS = 150
# Words too common to tell pages apart; they are dropped from the query.
STOP_WORDS = {"the", "and", "for", "with", "that", "this", "from", "which",
              "what", "how", "its", "are", "can", "does", "into", "only",
              "each", "all", "any", "one", "need", "class", "give", "gives"}

# Scoring weights (see search()).
COUNT_CAP = 10    # text hits of one word that still add to the score
NAME_BONUS = 50   # the word is in the class name or file name
HEAD_BONUS = 20   # the word is in the first HEAD_CHARS characters
HEAD_CHARS = 400

# The last words of the menu text at the top of a doxygen class page.
NAV_END = "List of all members"

# Part of the cache file name; change it when the index content changes
# (v2: pages of nested types are left out).
INDEX_FORMAT = "-v2"

# What a VTK class name looks like: "vtk" and a capital, or "vtk", a
# digit and a capital (vtk3DLinearGridPlaneCutter). Lowercase words such as
# vtkmodules or vtk9 are not class names. The one definition, used by the
# example map (units), the scorer (eval/run_agent.py) and anything else that
# has to tell a class name from other text.
CLASS_NAME_PATTERN = r"vtk(?:[A-Z]|[0-9][A-Z])\w*"
CLASS_NAME_RE = re.compile(CLASS_NAME_PATTERN)                 # search
CLASS_NAME_WORD_RE = re.compile(r"\b" + CLASS_NAME_PATTERN)    # at a word start
CLASS_NAME_FULL_RE = re.compile("^" + CLASS_NAME_PATTERN + "$")  # whole string
MODULE_IMPORT_RE = re.compile(r"\bvtkmodules\.(" + CLASS_NAME_PATTERN + ")")

# Regexes of the stripper, in the order they are applied.
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_SCRIPT_STYLE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.S | re.I)
_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")


def strip_html(raw):
    """Page markup to plain text: no tags, scripts, styles or entities."""
    raw = _COMMENT.sub(" ", raw)
    raw = _SCRIPT_STYLE.sub(" ", raw)
    # A tag becomes a space so that neighbouring words do not stick together.
    raw = _TAG.sub(" ", raw)
    text = _SPACE.sub(" ", html.unescape(raw)).strip()
    # Every doxygen page starts with the same menu text. Cut it, so that the
    # page begins with its own title and one-line description.
    cut = text.find(NAV_END, 0, 1500)
    return text[cut + len(NAV_END):].lstrip() if cut >= 0 else text


def class_name(path):
    """Class name of a doxygen page ("classvtkFoo.html" gives "vtkFoo"),
    or "" for any other file."""
    stem = path.stem
    if path.suffix == ".html" and stem.startswith("classvtk"):
        return stem[len("class"):]
    return ""


def name_words(name):
    """Lowercase words of a class or file name: vtkCellDataToPointData gives
    vtk, cell, data, to, point, data. Splits at capitals, digits and _ - ."""
    parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", name)
    return {w.lower() for w in parts}


def _corpus_files(root):
    files = [p for p in root.rglob("*")
             if p.suffix in INDEXED_SUFFIXES and p.is_file()]
    return sorted(files)


def signature(root, files):
    """Changes whenever the corpus changes: the sorted relative paths and
    sizes of the indexed files, hashed (a rename changes it too)."""
    h = hashlib.sha256()
    entries = sorted((p.relative_to(root).as_posix(), p.stat().st_size)
                     for p in files)
    for rel, size in entries:
        h.update(("%s|%d;" % (rel, size)).encode("utf-8"))
    return "%d:%s" % (len(entries), h.hexdigest())


def index_folder():
    return Path(os.environ.get("CAEAGENT_INDEX_DIR") or CACHE_DIR)


def _cache_file(root):
    # One cache file per corpus location (the key is the resolved path).
    key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
    return index_folder() / ("index-" + key + INDEX_FORMAT + ".json")


def cache_path(corpus_root):
    """The cache file of a corpus (used to measure and to rebuild)."""
    return _cache_file(Path(corpus_root).resolve())


def _build(root, files):
    docs = []
    nested = 0
    for p in files:
        # Pages of nested types ("classA_1_1B.html") are not searched: they
        # are small helper types of their parent and crowd out the results.
        if p.suffix == ".html" and is_nested_type_file(p):
            nested += 1
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        text = strip_html(raw) if p.suffix == ".html" else _SPACE.sub(" ", raw)
        docs.append({"path": p.relative_to(root).as_posix(),
                     "name": class_name(p) or p.stem,
                     "text": text})
    print("index built: %d pages, %d nested-type pages left out"
          % (len(docs), nested), file=sys.stderr)
    return docs


_LOADED = {}  # resolved corpus path -> (signature, docs)


def load_index(corpus_root):
    """Return the list of documents, reading the cache when it is current.

    The cache is JSON: plain, safe to load (unlike pickle) and fast enough
    for this size.
    """
    root = Path(corpus_root).resolve()
    files = _corpus_files(root)
    sig = signature(root, files)
    held = _LOADED.get(str(root))
    if held and held[0] == sig:
        return held[1]  # read from the file once per process
    cache = _cache_file(root)
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("signature") == sig:
                _LOADED[str(root)] = (sig, data["docs"])
                return data["docs"]
        except (ValueError, OSError):
            pass  # unreadable cache: rebuild it below
    started = time.perf_counter()
    docs = _build(root, files)
    seconds = time.perf_counter() - started
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"signature": sig, "docs": docs,
                                     "build_seconds": round(seconds, 2)}),
                         encoding="utf-8")
    except OSError:
        pass  # no cache is slower but not wrong
    _LOADED[str(root)] = (sig, docs)
    return docs


def index_info(corpus_root):
    """Facts about the keyword index file: size and build time."""
    cache = cache_path(corpus_root)
    load_index(corpus_root)
    seconds = None
    try:
        seconds = json.loads(cache.read_text(encoding="utf-8")).get(
            "build_seconds")
    except (ValueError, OSError):
        pass
    return {"index_bytes": cache.stat().st_size if cache.is_file() else 0,
            "build_seconds": seconds}


def _snippet(text, lowered, words):
    """About SNIPPET_CHARS characters around the earliest matching word."""
    positions = [lowered.find(w) for w in words]
    positions = [i for i in positions if i >= 0]
    if not positions:
        return text[:SNIPPET_CHARS]
    start = max(0, min(positions) - SNIPPET_CHARS // 3)
    return text[start:start + SNIPPET_CHARS]


def ranked(corpus_root, query, k=TOP_N):
    """Return the top k hits, best first, as a list of (doc, lowered, words)
    tuples; empty when nothing matches. This is the ranking itself; search()
    only formats it."""
    words = [w for w in re.findall(r"[a-z0-9_]+", query.lower())
             if len(w) > 2 and w not in STOP_WORDS]
    # A repeated query word counts once (dict keeps the first-seen order).
    words = list(dict.fromkeys(words))
    if not words:
        return []
    scored = []
    for doc in load_index(corpus_root):
        lowered = doc["text"].lower()
        # Whole words of the class name or file stem only, so that "per"
        # does not match "HyperTreeGrid". The folder part of the path is out.
        name = name_words(doc["name"])
        # Ranking rule: for each query word a page scores its text hits
        # (at most COUNT_CAP, so long pages that list everything do not win),
        # plus NAME_BONUS if the word is a whole word of its class or file
        # name, plus
        # HEAD_BONUS if it is in the title and one-line description.
        score = 0
        head = lowered[:HEAD_CHARS]
        for w in words:
            score += min(lowered.count(w), COUNT_CAP)
            if w in name:
                score += NAME_BONUS
            if w in head:
                score += HEAD_BONUS
        if score:
            scored.append((score, doc, lowered))
    scored.sort(key=lambda item: -item[0])
    return [(doc, lowered, words) for _, doc, lowered in scored[:k]]


def search(corpus_root, query):
    """Return the top hits as plain text, one line per hit."""
    hits = ranked(corpus_root, query)
    if not hits:
        return "no matching pages"
    lines = []
    for doc, lowered, words in hits:
        label = doc["path"]
        if doc["path"].endswith(".html") and doc["name"].startswith("vtk"):
            label += " (class " + doc["name"] + ")"
        lines.append(label + ": " + _snippet(doc["text"], lowered, words))
    return "\n".join(lines)


BRIEF_CHARS = 120
_BRIEFS = {}  # (resolved corpus path, relative path) -> brief line


def _short(text):
    """One line of at most BRIEF_CHARS characters."""
    text = _SPACE.sub(" ", text).strip()
    if len(text) > BRIEF_CHARS:
        text = text[:BRIEF_CHARS - 3].rstrip() + "..."
    return text


def _first_line_of_example(path, raw):
    """The module docstring (Python) or the first line of an example file
    (a Markdown title loses its #; a shebang or an encoding line does not
    count)."""
    if path.suffix == ".py":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                doc = ast.get_docstring(ast.parse(raw))
        except (SyntaxError, ValueError, RecursionError):
            doc = None
        if doc and doc.strip():
            return _short(doc.strip().splitlines()[0])
    first_heading = ""
    for line in raw.splitlines():
        line = line.strip()
        if (not line or line.startswith("#!") or "coding" in line[:20]
                or "noinspection" in line):
            continue
        if path.suffix == ".md" and line.startswith("#"):
            # A heading such as "Description" says nothing: the first text
            # line after it is the brief; the heading is the last resort.
            title = line.lstrip("#").strip()
            if title.lower() not in ("description", "decription"):
                first_heading = first_heading or title
            continue
        return _short(line.lstrip("#").strip())
    return _short(first_heading)


def brief_line(corpus_root, rel_path):
    """The one-line summary of a result: the brief of a class card, the
    title or first line of an example file, the start of any other page."""
    root = Path(corpus_root).resolve()
    key = (str(root), rel_path)
    if key in _BRIEFS:
        return _BRIEFS[key]
    path = root / rel_path
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if path.suffix == ".html":
        page = parse_class_page(raw)
        if page is not None:
            brief = page.brief or page.description.strip().split("\n")[0]
        else:
            brief = strip_html(raw)
        brief = _short(brief)
    else:
        brief = ""
        # An example's code file takes the brief of the Markdown description
        # next to it.
        sibling = path.with_suffix(".md")
        if path.suffix == ".py" and sibling.is_file():
            brief = _first_line_of_example(
                sibling, sibling.read_text(encoding="utf-8",
                                           errors="replace"))
        brief = brief or _first_line_of_example(path, raw)
    _BRIEFS[key] = brief
    return brief


def format_hits(corpus_root, rel_paths):
    """Result text of search_docs: one line per hit with the path, the class
    name (or the example file name) and the brief line; no page text."""
    if not rel_paths:
        return "no matching pages"
    lines = []
    for rel in rel_paths:
        path = Path(rel)
        name = class_name(path)
        if name:
            label = rel + " (class " + name + ")"
        elif path.suffix in (".md", ".py"):
            label = rel + " (example " + path.name + ")"
        else:
            label = rel
        brief = brief_line(corpus_root, rel)
        lines.append(label + (": " + brief if brief else ""))
    return "\n".join(lines)


def drop_index(corpus_root):
    """Delete the keyword index (used to measure a fresh build)."""
    _LOADED.pop(str(Path(corpus_root).resolve()), None)
    cache = cache_path(corpus_root)
    if cache.is_file():
        cache.unlink()
