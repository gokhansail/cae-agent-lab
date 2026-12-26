"""Vector index over the documentation corpus.

The store is a small interface: add(ids, texts, metadatas, embeddings),
query(embedding, k) and save(). Two implementations: Chroma (the real one,
persisted) and a JSON file with brute-force cosine search (used by the tests,
which need neither chromadb nor a model). Embeddings are always computed by
the embedder classes of caeagent.embedders, so Chroma is only the store.

Variants:
    head    one vector per document, from its first HEAD_CHARS characters
    chunks  chunks of CHUNK_CHARS characters, each starting CHUNK_STEP
            characters after the previous one (CHUNK_OVERLAP overlap); the
            documents are ranked by their best chunk
    card    one vector per class card (caeagent.doxypage) and one per example
            file, from the units of caeagent.units; member sections are not
            embedded

The index lives in CACHE_ROOT/<embedder>-<variant>/ and is rebuilt only when
the corpus signature (docsearch: relative paths and sizes), the parameters
(for "card" they include a hash of the code that builds the card text) or
the identity of the embedding model change (for nomic the digest Ollama
reports). A search never builds: a missing or stale store raises StoreError.
"""

import json
import os
import shutil
import time
from pathlib import Path

from caeagent import docsearch, units
from caeagent.doxypage import CARD_CAP_CHARS
from caeagent.embedders import get_embedder

HEAD_CHARS = 1000
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 200
CHUNK_STEP = CHUNK_CHARS - CHUNK_OVERLAP
FIRST_QUERY_FACTOR = 4   # chunk hits asked per wanted document, at first
STORE_KINDS = ("chroma", "json")
VARIANTS = ("head", "chunks", "card")
ONE_PER_DOCUMENT = ("head", "card")
META_FILE = "meta.json"
JSON_FILE = "vectors.json"


class StoreError(Exception):
    """The store is missing or stale; the message says what to run."""


def cache_root():
    env = os.environ.get("CAEAGENT_VECTOR_DIR")
    return Path(env) if env else docsearch.CACHE_DIR / "vectors"


def store_dir(embedder, variant):
    return cache_root() / ("%s-%s" % (embedder, variant))


def head_text(text):
    return text[:HEAD_CHARS]


def chunk_text(text):
    """Overlapping chunks that cover the whole text. A text of at most
    CHUNK_CHARS is one chunk; an empty text has none."""
    if not text:
        return []
    chunks, start = [], 0
    while True:
        chunks.append(text[start:start + CHUNK_CHARS])
        if start + CHUNK_CHARS >= len(text):
            return chunks
        start += CHUNK_STEP


def _cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if not na or not nb:
        return 1.0
    return 1.0 - dot / (na * nb)


class JsonStore:
    def __init__(self, path):
        self.path = Path(path) / JSON_FILE
        self.rows = []  # [id, metadata, embedding]
        if self.path.is_file():
            self.rows = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, ids, texts, metadatas, embeddings):
        self.rows.extend([i, m, e]
                         for i, m, e in zip(ids, metadatas, embeddings))

    def query(self, embedding, k):
        scored = [(_cosine_distance(embedding, e), i, m)
                  for i, m, e in self.rows]
        scored.sort(key=lambda item: (item[0], item[1]))  # ties: by id
        return [(i, m, d) for d, i, m in scored[:k]]

    def count(self):
        return len(self.rows)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.rows), encoding="utf-8")


class ChromaStore:
    """Chroma holds ids, metadata and vectors. The texts are not stored:
    they are already in the index file of caeagent.docsearch.

    query() is exact: Chroma's approximate HNSW index is not used.
    All vectors are read once per store object and ranked by cosine
    distance (1 - cosine similarity, float64), ties by id."""

    def __init__(self, path):
        import chromadb
        self._cache = None
        self.client = chromadb.PersistentClient(path=str(path))
        self.col = self.client.get_or_create_collection(
            "docs", metadata={"hnsw:space": "cosine"})

    def add(self, ids, texts, metadatas, embeddings):
        self._cache = None
        self.col.add(ids=list(ids), metadatas=list(metadatas),
                     embeddings=list(embeddings))

    def _load(self):
        if self._cache is None:
            import numpy as np
            r = self.col.get(include=["metadatas", "embeddings"])
            ids = list(r["ids"])
            order = sorted(range(len(ids)), key=lambda j: ids[j])
            mat = np.asarray(r["embeddings"], dtype=np.float64)
            if len(ids):
                mat = mat[order]
                norms = np.linalg.norm(mat, axis=1)
            else:
                mat, norms = mat.reshape(0, 0), np.zeros(0)
            self._cache = ([ids[j] for j in order],
                           [r["metadatas"][j] for j in order], mat, norms)
        return self._cache

    def query(self, embedding, k):
        import numpy as np
        ids, metas, mat, norms = self._load()
        n = min(k, len(ids))
        if n < 1:
            return []
        q = np.asarray(embedding, dtype=np.float64)
        qn = np.linalg.norm(q)
        denom = norms * qn
        dist = np.ones(len(ids))
        ok = denom > 0
        dist[ok] = 1.0 - (mat[ok] @ q) / denom[ok]
        # the rows are in id order, so a stable sort breaks ties by id
        top = np.argsort(dist, kind="stable")[:n]
        return [(ids[j], metas[j], float(dist[j])) for j in top]

    def count(self):
        return self.col.count()

    def save(self):
        pass  # Chroma persists on every write


def open_store(kind, path):
    if kind == "chroma":
        return ChromaStore(path)
    if kind == "json":
        return JsonStore(path)
    raise ValueError("unknown store %r" % kind)


def _signature(corpus):
    root = Path(corpus).resolve()
    return docsearch.signature(root, docsearch._corpus_files(root))


def _params(variant):
    p = {"head_chars": HEAD_CHARS, "chunk_chars": CHUNK_CHARS,
         "chunk_overlap": CHUNK_OVERLAP, "variant": variant}
    if variant == "card":
        p.update({"units": units.FORMAT, "card_cap": CARD_CAP_CHARS,
                  "unit_code": units.build_identity()})
    return p


def _dir_size(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def _items(corpus, variant):
    """(id, text, metadata) for every vector of the index."""
    if variant == "card":
        for n, (path, kind, text) in enumerate(
                units.rows(corpus, ("card", "example"))):
            if text.strip():
                yield "%d" % n, text, {"path": path, "kind": kind}
        return
    for n, doc in enumerate(docsearch.load_index(corpus)):
        if variant == "head":
            text = head_text(doc["text"])
            if text:
                yield "%d" % n, text, {"path": doc["path"], "chunk": 0}
        else:
            for c, text in enumerate(chunk_text(doc["text"])):
                yield "%d:%d" % (n, c), text, {"path": doc["path"],
                                               "chunk": c}


def build(corpus, embedder_name, variant, store_kind="chroma", force=False,
          log=None):
    """Build the store unless it is current. Returns a stats dict with the
    keys vectors, build_seconds, disk_bytes, up_to_date."""
    log = log or (lambda msg: None)
    embedder = get_embedder(embedder_name)
    path = store_dir(embedder_name, variant)
    signature = _signature(corpus)
    meta_path = path / META_FILE
    if meta_path.is_file() and not force:
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            old = {}
        if (old.get("signature") == signature
                and old.get("store") == store_kind
                and old.get("params") == _params(variant)
                and old.get("embedder_id") == embedder.identity()):
            return {"vectors": old["vectors"],
                    "build_seconds": old["build_seconds"],
                    "disk_bytes": _dir_size(path), "up_to_date": True,
                    "truncated": old.get("truncated"),
                    "limit_tokens": old.get("limit_tokens")}
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    identity = embedder.identity()
    store = open_store(store_kind, path)
    started = time.perf_counter()
    batch = []
    total = 0
    last_log = 0
    cut = {"units": 0, "by_kind": {}, "examples": []}

    def flush():
        nonlocal total, batch, last_log
        if not batch:
            return
        ids = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        metas = [b[2] for b in batch]
        store.add(ids, texts, metas, embedder.embed_documents(texts))
        for i in embedder.last_truncated:
            cut["units"] += 1
            kind = metas[i].get("kind", variant)
            cut["by_kind"][kind] = cut["by_kind"].get(kind, 0) + 1
            if len(cut["examples"]) < 5:
                cut["examples"].append(metas[i]["path"])
        total += len(batch)
        batch = []
        if total - last_log >= 2000:
            last_log = total
            log("  %d vectors, %.0f s" % (total,
                                           time.perf_counter() - started))

    for item in _items(corpus, variant):
        batch.append(item)
        if len(batch) >= embedder.batch_size:
            flush()
    flush()
    store.save()
    seconds = time.perf_counter() - started
    meta = {"signature": signature, "store": store_kind,
            "embedder": embedder_name, "embedder_id": identity,
            "params": _params(variant), "vectors": total,
            "build_seconds": round(seconds, 2), "truncated": cut,
            "limit_tokens": embedder.limit_tokens}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return {"vectors": total, "build_seconds": seconds,
            "disk_bytes": _dir_size(path), "up_to_date": False,
            "truncated": cut, "limit_tokens": embedder.limit_tokens}


def store_info(embedder_name, variant):
    """Facts a finished build wrote to meta.json (size on disk included)."""
    path = store_dir(embedder_name, variant)
    meta = json.loads((path / META_FILE).read_text(encoding="utf-8"))
    return {"index_bytes": _dir_size(path), "vectors": meta.get("vectors"),
            "build_seconds": meta.get("build_seconds"),
            "truncated": meta.get("truncated"),
            "limit_tokens": meta.get("limit_tokens")}


# The backends the agent can search with. "vector" is the backend
# vector-<embedder>-card of the retrieval table; the embedder is nomic unless
# CAEAGENT_EMBEDDER names another one (the tests use "hash").
SEARCH_BACKENDS = ("keyword", "bm25", "vector")
AGENT_EMBEDDER = "nomic"
AGENT_VARIANT = "card"


def agent_embedder():
    return os.environ.get("CAEAGENT_EMBEDDER") or AGENT_EMBEDDER


def search_paths(corpus, backend, query, k):
    """The ranking of one agent backend: ordered result paths (relative to
    the corpus), at most k, each document once. This is the same code the
    retrieval table calls for the backends keyword, bm25 and
    vector-<embedder>-card. Raises StoreError for a missing or stale vector
    store."""
    if backend == "keyword":
        return [doc["path"] for doc, _, _ in docsearch.ranked(corpus, query,
                                                              k)]
    if backend == "bm25":
        return units.search(corpus, query, k)
    if backend == "vector":
        return search(corpus, agent_embedder(), AGENT_VARIANT, query, k)
    raise ValueError("unknown search backend %r" % backend)


_OPEN = {}  # (embedder, variant, corpus) -> (store, embedder object)


def open_for_search(corpus, embedder_name, variant):
    key = (embedder_name, variant, str(Path(corpus).resolve()))
    if key in _OPEN:
        return _OPEN[key]
    path = store_dir(embedder_name, variant)
    hint = ("run: python eval/build_vectors.py --embedder %s --variant %s "
            "--corpus <corpus folder>" % (embedder_name, variant))
    meta_path = path / META_FILE
    if not meta_path.is_file():
        raise StoreError("no vector store for %s-%s (%s); %s"
                         % (embedder_name, variant, path, hint))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    embedder = get_embedder(embedder_name)
    if (meta.get("signature") != _signature(corpus)
            or meta.get("params") != _params(variant)
            or meta.get("embedder_id") != embedder.identity()):
        raise StoreError("the vector store %s-%s was built for another "
                         "corpus, other parameters or another model "
                         "version; rebuild it. %s"
                         % (embedder_name, variant, hint))
    _OPEN[key] = (open_store(meta["store"], path), embedder)
    return _OPEN[key]


def search(corpus, embedder_name, variant, query, k):
    """Ordered result paths (relative to the corpus), at most k, each
    document once. For chunks a document ranks by its best chunk."""
    store, embedder = open_for_search(corpus, embedder_name, variant)
    vec = embedder.embed_query(query)
    if variant in ONE_PER_DOCUMENT:
        return [m["path"] for _, m, _ in store.query(vec, k)]
    total = store.count()
    n = k * FIRST_QUERY_FACTOR
    while True:
        hits = store.query(vec, n)
        paths = list(dict.fromkeys(m["path"] for _, m, _ in hits))
        if len(paths) >= k or n >= total:
            return paths[:k]
        n = min(n * FIRST_QUERY_FACTOR, total)
