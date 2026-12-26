"""Searchable units of the corpus and a BM25 index over them.

The units are the class cards, one section per documented member (both from
caeagent.doxypage) and the example files. Every unit belongs to one document:
the class page or the example file. A search ranks units and reduces them to
documents: each document appears once, at the place of its best unit.

The BM25 index is a SQLite file with an FTS5 table. Ranking is the built-in
bm25() of FTS5 with its default parameters and equal column weights: nothing
is tuned. The text is split at non-alphanumeric characters, lowercased and
stemmed (FTS5 "porter unicode61"). The class name, split at capitals, is put
in front of the indexed text, so "threshold" also finds "vtkThreshold".

The same file keeps the unit texts, so the vector build of the "card" variant
reads its cards and example files from here. A second small file keeps the
example-to-class map (see example_map). Both are rebuilt when the corpus
signature changes (docsearch.signature: relative paths and sizes) or when
the code that builds the unit text changes (build_identity).

Standard library only.
"""

import ast
import hashlib
import inspect
import json
import re
import sqlite3
import sys
import time
import warnings
from pathlib import Path

from caeagent import docsearch, doxypage
from caeagent.doxypage import CARD_CAP_CHARS, is_nested_type_file, \
    parse_class_page

FORMAT = "-units-v1"      # part of the file names; change with the content
EXAMPLE_SUFFIXES = {".py", ".md"}
KINDS = ("card", "section", "example")
FIRST_QUERY_FACTOR = 10   # units asked per wanted document, at first

_WORD = re.compile(r"[^\W_]+")  # what FTS5 unicode61 treats as a word
_NAME_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
# The class-name pattern lives in docsearch (CLASS_NAME_PATTERN).
_CLASS = docsearch.CLASS_NAME_FULL_RE
_CLASS_ANY = docsearch.CLASS_NAME_WORD_RE
_MODULE = docsearch.MODULE_IMPORT_RE


def _folder():
    return docsearch.index_folder()


def _sources():
    """The source texts that decide what a unit contains: the whole files of
    the modules that build unit text, with their constants, patterns and
    helpers: caeagent.doxypage (parser, card, cap, cut note), caeagent.docsearch
    (page stripper, class-name rule, corpus file list) and this module. A
    whole file is hashed, not a list of functions, so nothing they use can
    fall outside the identity; an unrelated edit also forces a rebuild, which
    is accepted."""
    return [inspect.getsource(m) for m in (doxypage, docsearch,
                                           sys.modules[__name__])]


def build_identity():
    """A hash of the code that builds unit text. It is part of the
    identity of the units index and of the card vector store, so a change to
    the card text makes both stale without a hand-set tag."""
    h = hashlib.sha256()
    for text in _sources():
        text = text.replace("\r\n", "\n")  # same hash on any checkout
        h.update(hashlib.sha256(text.encode("utf-8")).digest())
    return h.hexdigest()[:16]


def _key(root):
    return hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]


def split_name(name):
    """vtkCellDataToPointData gives "vtk Cell Data To Point Data"."""
    return " ".join(_NAME_PART.findall(name))


# --- which classes does an example use? ------------------------------------

def scan_code(source):
    """Return (names, modules) of one Python source text.

    names: identifiers of the form vtkXxx that the code uses as names: a
    plain name, an attribute (vtk.vtkXxx) or a name imported from a module.
    Comments, docstrings and other strings are not code and count for
    nothing. modules: names that are VTK modules, taken from the import
    statements (vtkmodules.vtkXxx). Text that does not parse is scanned
    line by line, outside "#" comments.
    """
    names, modules = set(), set()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # old escapes in example text
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        for line in source.splitlines():
            code = line.split("#", 1)[0]
            names.update(_CLASS_ANY.findall(code))
            modules.update(_MODULE.findall(code))
        return names, modules
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "vtkmodules":
                modules.update(a.name for a in node.names)
            else:
                names.update(a.name for a in node.names)
                if mod.startswith("vtkmodules."):
                    modules.add(mod.split(".", 1)[1].split(".")[0])
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("vtkmodules."):
                    modules.add(a.name.split(".")[1])
    return names, modules


def _example_files(root):
    return [p for p in docsearch._corpus_files(root)
            if p.suffix in EXAMPLE_SUFFIXES]


def _build_example_map(root):
    scanned = {}
    modules = set()
    for p in _example_files(root):
        if p.suffix != ".py":
            continue
        names, mods = scan_code(p.read_text(encoding="utf-8",
                                            errors="replace"))
        scanned[p] = names
        modules |= mods
    result = {}
    for p, names in scanned.items():
        classes = sorted(n for n in names
                         if _CLASS.match(n) and n not in modules)
        if classes:
            result[p.relative_to(root).as_posix()] = classes
    # A description file (.md) takes the classes of the code file next to it.
    for p in _example_files(root):
        if p.suffix == ".md":
            sibling = p.with_suffix(".py")
            rel = sibling.relative_to(root).as_posix()
            if rel in result:
                result[p.relative_to(root).as_posix()] = result[rel]
    return result


def example_map(corpus):
    """{relative path of an example file: sorted classes its code uses}.
    Built once from the example files and saved next to the indexes."""
    root = Path(corpus).resolve()
    files = docsearch._corpus_files(root)
    signature = docsearch.signature(root, files)
    cache = _folder() / ("examples-%s%s.json" % (_key(root), FORMAT))
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if (data.get("signature") == signature
                    and data.get("code_identity") == build_identity()):
                return data["map"]
        except (ValueError, OSError):
            pass
    result = _build_example_map(root)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"signature": signature,
                                     "code_identity": build_identity(),
                                     "map": result}),
                         encoding="utf-8")
    except OSError:
        pass
    return result


# --- units ------------------------------------------------------------------

def _units_of_file(root, p):
    """Yield (kind, name, text) for one file; nothing for a nested type."""
    raw = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix != ".html":
        yield "example", p.stem, raw
        return
    name = docsearch.class_name(p) or p.stem
    page = parse_class_page(raw)
    if page is None:  # not a Doxygen class page: its plain text is the card
        yield "card", name, docsearch.strip_html(raw)
        return
    yield "card", name, page.card(CARD_CAP_CHARS)
    for title, variants in page.sections:
        yield "section", name + " " + title, (
            name + " " + title + "\n" + "\n\n".join(variants))


def _build(root, files, path, signature, log):
    started = time.perf_counter()
    tmp = path.with_name(path.name + ".building")
    if tmp.exists():
        tmp.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(tmp))
    db.executescript(
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);"
        "CREATE TABLE units(id INTEGER PRIMARY KEY, path TEXT, kind TEXT, "
        "name TEXT, text TEXT);"
        "CREATE VIRTUAL TABLE fts USING fts5(text, content='', "
        "tokenize='porter unicode61');")
    counts = {k: 0 for k in KINDS}
    nested = 0
    uid = 0
    for n, p in enumerate(files):
        if p.suffix == ".html" and is_nested_type_file(p):
            nested += 1
            continue
        rel = p.relative_to(root).as_posix()
        for kind, name, text in _units_of_file(root, p):
            uid += 1
            counts[kind] += 1
            db.execute("INSERT INTO units VALUES (?,?,?,?,?)",
                       (uid, rel, kind, name, text))
            db.execute("INSERT INTO fts(rowid, text) VALUES (?,?)",
                       (uid, split_name(name) + "\n" + text))
        if log and n and n % 500 == 0:
            log("  %d of %d files, %.0f s" % (n, len(files),
                                               time.perf_counter() - started))
    seconds = time.perf_counter() - started
    meta = {"signature": signature, "format": FORMAT,
            "code_identity": build_identity(),
            "counts": counts, "nested_left_out": nested,
            "build_seconds": round(seconds, 2)}
    db.executemany("INSERT INTO meta VALUES (?,?)",
                   [(k, json.dumps(v)) for k, v in meta.items()])
    db.commit()
    db.close()
    if path.exists():
        path.unlink()
    tmp.replace(path)
    return seconds


_OPEN = {}  # resolved corpus path -> (signature, connection)


def db_path(corpus):
    return _folder() / ("units-%s%s.sqlite" % (_key(Path(corpus).resolve()),
                                               FORMAT))


def _read_meta(db):
    return {k: json.loads(v) for k, v in db.execute("SELECT * FROM meta")}


def open_index(corpus, rebuild=False, log=None):
    """The SQLite connection of the units index, built when it is missing,
    stale (the corpus signature or the identity of the code that builds the
    unit text changed) or rebuild is set."""
    root = Path(corpus).resolve()
    files = docsearch._corpus_files(root)
    signature = docsearch.signature(root, files)
    identity = build_identity()
    stamp = (signature, identity)
    held = _OPEN.get(str(root))
    if held and held[0] == stamp and not rebuild:
        return held[1]
    path = db_path(root)
    if path.is_file() and not rebuild:
        try:
            db = sqlite3.connect(str(path))
            meta = _read_meta(db)
            if (meta.get("signature") == signature
                    and meta.get("code_identity") == identity):
                _OPEN[str(root)] = (stamp, db)
                return db
            db.close()
        except sqlite3.Error:
            pass  # unreadable: rebuild below
    if held:
        held[1].close()
        _OPEN.pop(str(root), None)
    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    seconds = _build(root, files, path, signature, log)
    log("units index built in %.1f s" % seconds)
    db = sqlite3.connect(str(path))
    _OPEN[str(root)] = (stamp, db)
    return db


def index_info(corpus):
    """Facts about the built index: file size, build time, unit counts."""
    db = open_index(corpus)
    meta = _read_meta(db)
    return {"index_bytes": db_path(corpus).stat().st_size,
            "build_seconds": meta.get("build_seconds"),
            "units": meta.get("counts"),
            "nested_left_out": meta.get("nested_left_out")}


def drop_index(corpus):
    """Delete the index file (used to measure a fresh build)."""
    root = str(Path(corpus).resolve())
    held = _OPEN.pop(root, None)
    if held:
        held[1].close()
    path = db_path(corpus)
    if path.exists():
        path.unlink()


def rows(corpus, kinds):
    """(path, kind, text) of every unit of the given kinds, in index order."""
    db = open_index(corpus)
    marks = ",".join("?" * len(kinds))
    cur = db.execute("SELECT path, kind, text FROM units WHERE kind IN (%s) "
                     "ORDER BY id" % marks, tuple(kinds))
    return cur


def match_expression(query):
    """FTS5 query of a prompt: every word, quoted, joined by OR. Words that
    look like FTS5 operators are plain words once quoted."""
    words = list(dict.fromkeys(_WORD.findall(query.lower())))
    return " OR ".join('"%s"' % w for w in words)


def search(corpus, query, k):
    """Ordered document paths (relative to the corpus), at most k, best
    first. Each document once; it stands at the rank of its best unit."""
    expression = match_expression(query)
    if not expression:
        return []
    db = open_index(corpus)
    n = k * FIRST_QUERY_FACTOR
    while True:
        found = db.execute(
            "SELECT units.path FROM fts JOIN units ON units.id = fts.rowid "
            "WHERE fts MATCH ? ORDER BY fts.rank, fts.rowid LIMIT ?",
            (expression, n)).fetchall()
        paths = list(dict.fromkeys(r[0] for r in found))
        if len(paths) >= k or len(found) < n:
            return paths[:k]
        n *= FIRST_QUERY_FACTOR
