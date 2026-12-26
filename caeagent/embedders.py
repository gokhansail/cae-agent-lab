"""Text embedders for the vector backends.

An embedder has a name and two methods: embed_documents(texts) and
embed_query(text). Both return plain lists of floats. Heavy imports and the
network are touched only when an embedder is used.

    minilm  all-MiniLM-L6-v2 through the Chroma default embedding function
            (ONNX, runs on the CPU; the model is downloaded on first use)
    nomic   nomic-embed-text through a local Ollama server, with the prefixes
            the model was trained with
    hash    a hashed bag of words; no model, for tests only

Every embedder also has identity(), a small dict that names the model it
runs (for nomic: the digest Ollama reports); a vector store built with
another identity is stale. After embed_documents, last_truncated
lists the positions of the texts that did not fit the model's context and
were cut; limit_tokens is that context in tokens (None when there is none).
"""

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
NOMIC_MODEL = "nomic-embed-text"
NOMIC_BATCH = 32
MINILM_BATCH = 64


class MiniLM:
    name = "minilm"
    batch_size = MINILM_BATCH
    limit_tokens = 256  # all-MiniLM-L6-v2 keeps the first 256 word pieces
    last_truncated = ()

    def identity(self):
        return {"model": "all-MiniLM-L6-v2"}

    def __init__(self):
        self._fn = None

    def _embed(self, texts):
        if self._fn is None:
            from chromadb.utils.embedding_functions import (
                DefaultEmbeddingFunction)
            self._fn = DefaultEmbeddingFunction()
        return [[float(x) for x in v] for v in self._fn(list(texts))]

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


class Nomic:
    name = "nomic"
    batch_size = NOMIC_BATCH

    def __init__(self):
        self.last_truncated = ()
        self._info = None

    def _get(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL + path, data=data,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _model_info(self):
        """Digest and context length of the model, as the Ollama server
        reports them."""
        if self._info is None:
            digest = None
            for m in self._get("/api/tags").get("models", []):
                if m.get("name", "").split(":")[0] == NOMIC_MODEL:
                    digest = m.get("digest")
            if digest is None:
                raise RuntimeError("the model %s is not available on the "
                                   "Ollama server" % NOMIC_MODEL)
            shown = self._get("/api/show", {"model": NOMIC_MODEL})
            context = None
            for key, value in shown.get("model_info", {}).items():
                if key.endswith(".context_length"):
                    context = value
            self._info = {"digest": digest, "context": context}
        return self._info

    def identity(self):
        return {"model": NOMIC_MODEL, "digest": self._model_info()["digest"]}

    @property
    def limit_tokens(self):
        return self._model_info()["context"]

    def _post(self, texts, truncate):
        return self._get("/api/embed", {"model": NOMIC_MODEL,
                                        "input": list(texts),
                                        "truncate": truncate})["embeddings"]

    @staticmethod
    def _too_long(error):
        return (error.code == 400 and b"context length" in error.read())

    def _embed(self, texts):
        """Embed without silent cutting: a batch is sent with truncate off;
        when the server refuses it as too long, the texts go one by one and
        only the refused ones are cut (and counted in last_truncated)."""
        self.last_truncated = ()
        try:
            return self._post(texts, False)
        except urllib.error.HTTPError as e:
            if not self._too_long(e):
                raise
        vectors, cut = [], []
        for i, text in enumerate(texts):
            try:
                vectors.append(self._post([text], False)[0])
            except urllib.error.HTTPError as e:
                if not self._too_long(e):
                    raise
                vectors.append(self._post([text], True)[0])
                cut.append(i)
        self.last_truncated = tuple(cut)
        return vectors

    def embed_documents(self, texts):
        return self._embed(["search_document: " + t for t in texts])

    def embed_query(self, text):
        return self._embed(["search_query: " + text])[0]


class Hash:
    """Deterministic bag of words: each word adds 1 to one of DIM slots."""
    name = "hash"
    batch_size = 256
    DIM = 256
    limit_tokens = None
    last_truncated = ()

    def identity(self):
        # CAEAGENT_HASH_DIGEST lets a test play a model that was replaced.
        return {"model": "hash", "digest": os.environ.get(
            "CAEAGENT_HASH_DIGEST", "")}

    def _vec(self, text):
        v = [0.0] * self.DIM
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
            v[h % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


EMBEDDERS = {"minilm": MiniLM, "nomic": Nomic, "hash": Hash}


def get_embedder(name):
    if name not in EMBEDDERS:
        raise KeyError("unknown embedder %r; known embedders: %s"
                       % (name, ", ".join(sorted(EMBEDDERS))))
    return EMBEDDERS[name]()
