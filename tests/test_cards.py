"""Tests for class pages by section.

They check outside behaviour only: the `ask`
command with the fake provider (what `read_file` and `search_docs` hand back,
read from the run log) and the check script `eval/check_cards.py` (its printed
counts). Fixture pages live in tests/fixtures/cards/corpus; they are small
Doxygen class pages with own and inherited members, a nested-type page, and
pages without a description or without a docstring in the second source.

The second source is the class docstring of the installed vtk package. The
tests give the check script a fixture file of docstrings instead
(`--docstrings FILE`, a JSON object of class name to docstring), so they do
not import vtk. No test touches the network.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cards"
CORPUS = FIXTURES / "corpus"
DOCSTRINGS = FIXTURES / "docstrings.json"
CHECK = ROOT / "eval" / "check_cards.py"

WIDGET = "vtk-class-reference/classvtkWidget.html"
NESTED = "vtk-class-reference/classvtkWidget_1_1Inner.html"
BARE = "vtk-class-reference/classvtkBare.html"
EXAMPLE = "vtk-examples-python/FirstExample.py"


def tool_turn(name, **arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}],
            "text": "", "stop_reason": "tool_use",
            "input_tokens": 100, "output_tokens": 10}


END_TURN = {"tool_calls": [], "text": "done", "stop_reason": "end_turn",
            "input_tokens": 100, "output_tokens": 10}


class AskCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def ask(self, name, corpus=CORPUS, **arguments):
        """Run one tool call through the command; return the result text the
        model was shown. The index cache goes to the test's own folder."""
        script = self.tmp / "script.json"
        script.write_text(json.dumps(
            {"turns": [tool_turn(name, **arguments), END_TURN]}),
            encoding="utf-8")
        log = self.tmp / "run.jsonl"
        if log.exists():
            log.unlink()
        cmd = [sys.executable, "-m", "caeagent", "ask", "a question",
               "--provider", "fake", "--model", "test-model",
               "--effort", "medium", "--thinking", "off",
               "--corpus", str(corpus), "--log", str(log),
               "--fake-script", str(script), "--search", "keyword"]
        env = dict(os.environ)
        env["CAEAGENT_INDEX_DIR"] = str(self.tmp / "index")
        self.proc = subprocess.run(cmd, cwd=str(ROOT), env=env,
                                   capture_output=True, text=True,
                                   timeout=300)
        lines = [json.loads(ln) for ln in
                 log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return lines[0]["tool_calls"][0]["result"]

    def read(self, path, **kw):
        return self.ask("read_file", path=path, **kw)


class CardTests(AskCase):
    def test_card_has_brief_description_and_own_members(self):
        card = self.read(WIDGET)
        self.assertIn("vtkWidget", card)
        self.assertIn("makes a small test widget", card)
        self.assertIn("ZEBRA_DESCRIPTION_MARKER", card)
        self.assertIn("Do not call SetValue from two threads", card)
        for member in ("SetValue", "GetValue"):
            self.assertIn(member, card)
        self.assertIn("Get the stored value.", card)

    def test_card_names_the_linked_examples(self):
        card = self.read(WIDGET)
        self.assertIn("FirstExample", card)
        self.assertIn("SecondExample", card)

    def test_card_drops_inherited_members(self):
        card = self.read(WIDGET)
        self.assertNotIn("InheritedOnlyMethod", card)
        self.assertNotIn("INHERITED_BRIEF_MARKER", card)
        self.assertNotIn("AnotherInheritedThing", card)
        self.assertNotIn("inherited from", card)

    def test_card_drops_diagram_notice_and_boilerplate(self):
        card = self.read(WIDGET)
        self.assertNotIn("not able to show SVG", card)
        self.assertNotIn("Inheritance diagram", card)
        self.assertNotIn("Definition at line", card)
        self.assertNotIn("List of all members", card)
        for markup in ("<div", "<td", "<a ", "<p>", "&#160;", "&amp;"):
            self.assertNotIn(markup, card)

    def test_card_does_not_repeat_member_documentation(self):
        """Member documentation is in the sections, not in the card."""
        card = self.read(WIDGET)
        self.assertNotIn("SETVALUE_INT_DOC_MARKER", card)
        self.assertNotIn("GETVALUE_DOC_MARKER", card)

    def test_page_without_description_still_gives_a_card(self):
        card = self.read(BARE)
        self.assertIn("a class that has no detailed description", card)
        self.assertIn("Run", card)
        self.assertNotIn("Error", card)

    def test_non_class_files_behave_as_before(self):
        text = self.read(EXAMPLE)
        self.assertIn("EXAMPLE_FILE_MARKER", text)

    def test_non_class_file_is_still_cut_at_8000_characters(self):
        corpus = self.tmp / "plain"
        corpus.mkdir()
        (corpus / "long.txt").write_text("word " * 5000, encoding="utf-8")
        text = self.ask("read_file", corpus=corpus, path="long.txt")
        self.assertIn("Cut", text)
        self.assertLess(len(text), 8300)


class SectionTests(AskCase):
    def test_section_returns_that_members_documentation(self):
        text = self.read(WIDGET, section="GetValue")
        self.assertIn("GETVALUE_DOC_MARKER", text)
        self.assertNotIn("SETVALUE_INT_DOC_MARKER", text)
        self.assertNotIn("ZEBRA_DESCRIPTION_MARKER", text)

    def test_section_name_may_carry_the_brackets_and_any_case(self):
        for name in ("GetValue()", "getvalue", "vtkWidget::GetValue"):
            text = self.read(WIDGET, section=name)
            self.assertIn("GETVALUE_DOC_MARKER", text, name)

    def test_section_keeps_overloads_together(self):
        text = self.read(WIDGET, section="SetValue")
        self.assertIn("SETVALUE_INT_DOC_MARKER", text)
        self.assertIn("SETVALUE_DOUBLE_DOC_MARKER", text)
        self.assertNotIn("GETVALUE_DOC_MARKER", text)

    def test_section_shows_the_signature_and_not_the_definition_line(self):
        text = self.read(WIDGET, section="GetValue")
        self.assertIn("vtkWidget::GetValue", text)
        self.assertNotIn("Definition at line", text)

    def test_unknown_section_returns_the_card_with_a_note(self):
        """The card, preceded by one line saying the section is
        missing; the documentation of a member is not shown."""
        text = self.read(WIDGET, section="NoSuchMember")
        first = text.splitlines()[0]
        self.assertIn("NoSuchMember", first)
        self.assertIn("does not exist", first)
        for name in ("SetValue", "GetValue"):
            self.assertIn(name, text)
        self.assertIn("ZEBRA_DESCRIPTION_MARKER", text)
        self.assertNotIn("GETVALUE_DOC_MARKER", text)
        self.assertNotIn("InheritedOnlyMethod", text)

    def test_section_on_a_page_without_description(self):
        text = self.read(BARE, section="Run")
        self.assertIn("BARE_RUN_DOC_MARKER", text)

    def test_section_on_a_non_class_file_is_ignored(self):
        text = self.read(EXAMPLE, section="anything")
        self.assertIn("EXAMPLE_FILE_MARKER", text)


def class_page(name, description, member_count, brief_len=100,
               documented=0):
    """A generated Doxygen-like class page (own members only)."""
    rows = []
    for n in range(member_count):
        rows.append(
            '<tr class="memitem:a%d"><td class="memItemLeft">void&#160;'
            '</td><td class="memItemRight"><a href="#a%d">Method%d (int a)'
            '</a></td></tr>\n<tr class="memdesc:a%d"><td class="mdescLeft">'
            '&#160;</td><td class="mdescRight">%s</td></tr>\n'
            % (n, n, n, n, ("brief%d " % n) * (brief_len // 7)))
    return (
        '<html><body><div class="header"><div class="headertitle">'
        '<div class="title">%s Class Reference</div></div></div>'
        '<div class="contents"><p>generated class </p>'
        '<table class="memberdecls"><tr class="heading"><td colspan="2">'
        '<h2 class="groupheader">Public Member Functions</h2></td></tr>%s'
        '</table><h2 class="groupheader">Detailed Description</h2>'
        '<div class="textblock"><p>%s</p></div>%s</div></body></html>'
        % (name, "".join(rows), description, "".join(
            '<h2 class="memtitle">Documented%d()</h2><div class="memitem">'
            '<div class="memproto">void Documented%d ()</div>'
            '<div class="memdoc"><p>text %d</p></div></div>' % (n, n, n)
            for n in range(documented))))


class CardSizeTests(AskCase):
    def corpus_with(self, name, html):
        corpus = self.tmp / "big"
        corpus.mkdir(exist_ok=True)
        (corpus / name).write_text(html, encoding="utf-8")
        return corpus

    def test_card_of_a_page_with_many_members_fits_8000_characters(self):
        html = class_page("vtkBig", "DESC_START_MARKER " + "text " * 400
                          + "DESC_END_MARKER", 400)
        corpus = self.corpus_with("classvtkBig.html", html)
        card = self.ask("read_file", corpus=corpus, path="classvtkBig.html")
        self.assertLessEqual(len(card), 8000)
        # The description stays whole; the member list is what is shortened.
        self.assertIn("DESC_START_MARKER", card)
        self.assertIn("DESC_END_MARKER", card)
        self.assertIn("Method0", card)
        self.assertNotIn("Method399", card)
        self.assertIn("section", card)

    def test_card_of_a_page_with_a_very_long_description_fits_8000(self):
        html = class_page("vtkHuge", "DESC_START_MARKER " + "text " * 4000, 5)
        corpus = self.corpus_with("classvtkHuge.html", html)
        card = self.ask("read_file", corpus=corpus, path="classvtkHuge.html")
        self.assertLessEqual(len(card), 8000)
        self.assertIn("DESC_START_MARKER", card)


    def test_unknown_section_on_a_page_with_many_sections_gives_the_card(self):
        html = class_page("vtkMany", "text", 3, documented=900)
        corpus = self.corpus_with("classvtkMany.html", html)
        text = self.ask("read_file", corpus=corpus, path="classvtkMany.html",
                        section="NoSuchMember")
        self.assertIn("does not exist", text.splitlines()[0])
        self.assertIn("Method0", text)
        self.assertLessEqual(len(text), 8000)


class SearchTests(AskCase):
    def test_nested_type_page_is_not_in_search_results(self):
        result = self.ask("search_docs", query="NESTEDONLY_MARKER")
        self.assertNotIn("Inner", result)
        self.assertNotIn("_1_1", result)

    def test_other_pages_and_examples_are_still_found(self):
        result = self.ask("search_docs", query="ZEBRA_DESCRIPTION_MARKER")
        self.assertIn("classvtkWidget.html", result)
        result = self.ask("search_docs", query="EXAMPLE_FILE_MARKER")
        self.assertIn("FirstExample.py", result)

    def test_building_the_index_prints_the_nested_page_count(self):
        corpus = self.tmp / "copy"
        shutil.copytree(CORPUS, corpus)
        self.ask("search_docs", corpus=corpus, query="widget")
        self.assertRegex(self.proc.stderr, r"\b1 nested")


class CheckScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        proc = subprocess.run(
            [sys.executable, str(CHECK), "--corpus", str(CORPUS),
             "--docstrings", str(DOCSTRINGS)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        cls.proc = proc
        cls.out = proc.stdout

    def test_it_exits_cleanly(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_class_pages_and_nested_pages_are_counted(self):
        self.assertIn("class pages: 6", self.out)
        self.assertIn("nested-type pages left out: 1", self.out)

    def test_description_found_counts(self):
        # Widget, Odd and Plain have a description; Bare has none, and DefOnly
        # has the heading but only a "Definition at line" paragraph under it.
        self.assertIn("description found in the card: 3 of 3 (100.0%)",
                      self.out)

    def test_cards_under_8000_characters(self):
        self.assertIn("cards under 8000 characters: 5 of 5 (100.0%)",
                      self.out)

    def test_docstring_agreement_counts_and_names_the_mismatch(self):
        self.assertIn("docstring available: 3 of 5", self.out)
        self.assertIn("docstring agreement: 2 of 3 (66.7%)", self.out)
        self.assertIn("no docstring: 1", self.out)
        self.assertIn("docstring of another class: 1", self.out)
        self.assertRegex(self.out, r"docstring disagreement:.*vtkOdd")

    def test_size_spread_and_build_time_are_printed(self):
        match = re.search(r"card size.*min (\d+).*median (\d+).*p95 (\d+)"
                          r".*max (\d+)", self.out)
        self.assertIsNotNone(match, self.out)
        low, median, p95, high = (int(g) for g in match.groups())
        self.assertLessEqual(low, median)
        self.assertLessEqual(median, p95)
        self.assertLessEqual(p95, high)
        self.assertRegex(self.out, r"build time: [0-9.]+ s")


if __name__ == "__main__":
    unittest.main()
