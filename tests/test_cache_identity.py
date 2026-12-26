"""Tests for the cache identity of the units index and the vector store.

The identity must also cover the code that builds the text of a unit: when
that source changes, an existing index or store counts as stale, handled the
same way as a corpus-signature mismatch (the index is rebuilt; a vector store
raises StoreError, which asks for a rebuild). The input of the hash is
replaced here (monkeypatch); nothing is rebuilt outside a temporary folder
and no model is called (the "hash" embedder, JSON store).
"""

import inspect
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from caeagent import docsearch, doxypage, units, vectorstore  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "caeagent" / "corpus"


class CacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        tmp = Path(self._t.name)
        self.corpus = tmp / "corpus"
        shutil.copytree(FIXTURE, self.corpus)
        env = {"CAEAGENT_INDEX_DIR": str(tmp / "index"),
               "CAEAGENT_VECTOR_DIR": str(tmp / "vectors")}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        units._OPEN.clear()
        vectorstore._OPEN.clear()
        self.addCleanup(self.release)

    @staticmethod
    def release():
        for _, db in list(units._OPEN.values()):
            db.close()  # Windows cannot delete an open file
        units._OPEN.clear()
        vectorstore._OPEN.clear()

    @staticmethod
    def changed_sources():
        original = units._sources()
        return lambda: list(original) + ["a changed card text rule"]

    def test_identity_is_stable_and_follows_the_sources(self):
        first = units.build_identity()
        self.assertEqual(first, units.build_identity())
        with mock.patch.object(units, "_sources", self.changed_sources()):
            self.assertNotEqual(first, units.build_identity())

    def test_card_building_source_is_part_of_the_identity(self):
        joined = "\n".join(units._sources())
        self.assertIn(inspect.getsource(doxypage), joined)
        self.assertIn(inspect.getsource(docsearch), joined)
        self.assertIn(inspect.getsource(units._units_of_file), joined)

    def test_module_level_constants_are_part_of_the_identity(self):
        # A pattern or constant outside any function (the example-map
        # regexes, FORMAT, the suffix list) is in the hashed source too.
        joined = "\n".join(units._sources())
        for text in ("CLASS_NAME_PATTERN = ", "EXAMPLE_SUFFIXES = ",
                     "KINDS = ", "_NAME_PART = ", "CARD_CAP_CHARS"):
            self.assertIn(text, joined)
        original = units._sources()
        # The class-name pattern is defined once, in caeagent.docsearch.
        edited = [t.replace('CLASS_NAME_PATTERN = r"vtk(?:[A-Z]|[0-9][A-Z])',
                            'CLASS_NAME_PATTERN = r"vtk(?:[A-Z]|[0-9])')
                  for t in original]
        self.assertNotEqual(original, edited)
        before = units.build_identity()
        with mock.patch.object(units, "_sources", lambda: edited):
            self.assertNotEqual(before, units.build_identity())

    def test_units_index_is_rebuilt_when_the_source_changes(self):
        msgs = []
        units.open_index(self.corpus, log=msgs.append)
        self.assertEqual(len(msgs), 1, msgs)
        units.open_index(self.corpus, log=msgs.append)  # unchanged: reused
        self.assertEqual(len(msgs), 1, msgs)
        with mock.patch.object(units, "_sources", self.changed_sources()):
            units.open_index(self.corpus, log=msgs.append)
            self.assertEqual(len(msgs), 2, msgs)
            # The index file on disk is stale too, not only the open one.
            self.release()
            units.open_index(self.corpus, log=msgs.append)
            self.assertEqual(len(msgs), 2, msgs)

    def test_stale_units_file_on_disk_is_rebuilt_in_a_new_process_state(self):
        units.open_index(self.corpus, log=lambda m: None)
        self.release()  # a new process: only the file is left
        msgs = []
        with mock.patch.object(units, "_sources", self.changed_sources()):
            units.open_index(self.corpus, log=msgs.append)
        self.assertEqual(len(msgs), 1, msgs)

    def build_store(self):
        return vectorstore.build(self.corpus, "hash", "card",
                                 store_kind="json")

    def test_vector_store_is_stale_when_the_source_changes(self):
        self.assertFalse(self.build_store()["up_to_date"])
        self.assertTrue(self.build_store()["up_to_date"])
        vectorstore._OPEN.clear()
        vectorstore.search(self.corpus, "hash", "card", "sphere", 3)
        vectorstore._OPEN.clear()
        with mock.patch.object(units, "_sources", self.changed_sources()):
            with self.assertRaises(vectorstore.StoreError):
                vectorstore.search(self.corpus, "hash", "card", "sphere", 3)
            self.assertFalse(self.build_store()["up_to_date"])
            vectorstore._OPEN.clear()
            vectorstore.search(self.corpus, "hash", "card", "sphere", 3)

    def test_other_variants_do_not_depend_on_the_card_source(self):
        vectorstore.build(self.corpus, "hash", "head", store_kind="json")
        with mock.patch.object(units, "_sources", self.changed_sources()):
            again = vectorstore.build(self.corpus, "hash", "head",
                                      store_kind="json")
        self.assertTrue(again["up_to_date"])


if __name__ == "__main__":
    unittest.main()
