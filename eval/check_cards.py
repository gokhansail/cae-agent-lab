"""Check the class cards against a second source.

    python eval/check_cards.py --corpus DIR [--docstrings FILE]
    uv run --python 3.12 python eval/check_cards.py --corpus eval/data/corpus

Builds the card of every class page under DIR (pages of nested types are left
out, as in the search index) and prints, as counts and percentages:

  - class pages and nested-type pages left out;
  - pages that have a description, and how many of those have it in the card.
    "Has a description" is read from the raw HTML by a separate, simple rule:
    text under the "Detailed Description" heading once the "Definition at
    line" paragraph, the example grid and the example-link sections are
    removed (Doxygen writes the heading for every class, even when the source
    has no comment). "Found" is read from the parsed card;
  - cards under 8000 characters;
  - docstring agreement, and the card size spread and the build time.

Second source: the class docstring of the installed vtk package (the same
source comments the Doxygen page was made from). With --docstrings FILE a
JSON object {"ClassName": "docstring"} is used instead of importing vtk; the
tests use it.

Agreement rule (one rule, no tuned weights). A docstring reads
"vtkX - brief\\n\\nSuperclass: vtkY\\n\\n<description with @warning/@sa
markers>". Both texts are reduced to the set of their lowercase words
(letters and digits); the "vtkX -" prefix, the "Superclass:" line and
Doxygen command words (@warning, \\sa, ...) are removed from the docstring
side, and so is the wrapper's "no description provided" placeholder. The
class agrees when at least 90 percent of the distinct docstring words occur
in the card's brief plus description (one direction only: the page may say
more than the docstring, as it also lists headings such as "Warning"). A
class page whose card has no description is compared on the brief alone.
Counted apart, outside the agreement denominator: classes with no docstring
(not wrapped for Python), and docstrings that do not start with the class's
own name (the wrapper attached another class's comment to it).
Known cause of the remaining disagreements: the Python wrapper adds text that
is not in the header comment (type lists of template classes, constructor
signatures, methods added by Python overrides).
"""

import argparse
import re
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from caeagent.doxypage import is_nested_type_file, parse_class_page  # noqa: E402

CARD_LIMIT = 8000
AGREE_RATIO = 0.9
SHOWN_DISAGREEMENTS = 15
HEADING = re.compile(r'<h2 class="groupheader">\s*Detailed Description'
                     r'\s*</h2>')
_DEFINITION = re.compile(r'<p class="definition">.*?</p>', re.S)
_GRID_ITEM = re.compile(r'<a href="[^"]*">\s*<div class="examplegrid_'
                        r'container">.*?</a>', re.S)
_LINK_SECTION = re.compile(r'<dl class="section user"><dt>(Online Examples|'
                           r'Examples|Tests):</dt>.*?</dl>', re.S)
_NO_DESCRIPTION = "no description provided"
_COMMAND = re.compile(r"[@\\][A-Za-z]+")
_WORD = re.compile(r"[a-z0-9]+")


def page_has_description(raw):
    """True when the page has real description text (see the module text)."""
    match = HEADING.search(raw)
    if not match:
        return False
    rest = raw[match.end():]
    end = min([i for i in (rest.find("<h2"), rest.find("<hr")) if i >= 0]
              or [len(rest)])
    block = rest[:end]
    for pattern in (_DEFINITION, _GRID_ITEM, _LINK_SECTION):
        block = pattern.sub(" ", block)
    block = re.sub(r"<[^>]*>", " ", block)
    return bool(block.strip())


def own_docstring(docstring, class_name):
    """The docstring starts "ClassName - ..." when it is the class's own."""
    return docstring.lstrip().startswith(class_name + " -")


def docstring_words(docstring, class_name):
    """Words of the docstring without its heading lines and markers."""
    text = docstring.strip()
    # "vtkX - brief" up to the first blank line: keep the brief, drop the name.
    head, _, rest = text.partition("\n\n")
    head = re.sub(r"^\s*" + re.escape(class_name) + r"\s*-\s*", "", head)
    # The "Superclass: ..." paragraph is metadata, not description.
    if rest.startswith("Superclass:"):
        _, _, rest = rest.partition("\n\n")
    body = (head + "\n" + _COMMAND.sub(" ", rest)).lower()
    body = body.replace(_NO_DESCRIPTION, " ")
    return set(_WORD.findall(body))


def card_words(page):
    return set(_WORD.findall((page.brief + "\n" + page.description).lower()))


def agrees(docstring, page):
    wanted = docstring_words(docstring, page.name)
    if not wanted:
        return True
    have = card_words(page)
    return len(wanted & have) / len(wanted) >= AGREE_RATIO


def load_docstrings(corpus_names, path):
    """Name to docstring, only for the names asked for."""
    if path:
        import json
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {n: data[n] for n in corpus_names if data.get(n)}
    try:
        import vtkmodules.all as vtk_all
    except ImportError as exc:
        sys.exit("vtk is not installed (%s); run with "
                 "`uv run --python 3.12 ...` or give --docstrings FILE" % exc)
    found = {}
    for name in corpus_names:
        doc = getattr(getattr(vtk_all, name, None), "__doc__", None)
        if doc:
            found[name] = doc
    return found


def percent(part, whole):
    return "%.1f%%" % (100.0 * part / whole) if whole else "n/a"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", required=True,
                        help="corpus folder (the one with vtk-class-reference)")
    parser.add_argument("--docstrings", help="JSON file of docstrings "
                        "instead of the installed vtk package")
    args = parser.parse_args(argv)

    root = Path(args.corpus)
    files = sorted(p for p in root.rglob("*.html") if p.is_file())
    started = time.perf_counter()
    cards = []          # (name, page, card text, page has a description)
    class_pages = 0
    nested = 0
    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        page = parse_class_page(raw)
        if page is None:
            continue
        class_pages += 1
        if is_nested_type_file(path):
            nested += 1
            continue
        cards.append((path.stem[len("class"):] if path.stem.startswith(
            "class") else path.stem, page, page.card(),
            page_has_description(raw)))
    build_seconds = time.perf_counter() - started

    sizes = [len(card) for _, _, card, _ in cards]
    with_desc = [c for c in cards if c[3]]
    found = [c for c in with_desc if c[1].description.strip()]
    small = [c for c in cards if len(c[2]) < CARD_LIMIT]
    docstrings = load_docstrings([c[0] for c in cards], args.docstrings)
    # A docstring that is not the class's own is counted apart.
    other = [c for c in cards if c[0] in docstrings
             and not own_docstring(docstrings[c[0]], c[0])]
    compared = [c for c in cards if c[0] in docstrings and c not in other]
    agree = [c for c in compared if agrees(docstrings[c[0]], c[1])]
    disagree = [c[0] for c in compared if c not in agree]

    n = len(cards)
    print("class pages: %d" % class_pages)
    print("nested-type pages left out: %d" % nested)
    print("cards built: %d" % n)
    print("pages with a description: %d" % len(with_desc))
    print("description found in the card: %d of %d (%s)"
          % (len(found), len(with_desc), percent(len(found), len(with_desc))))
    print("cards under %d characters: %d of %d (%s)"
          % (CARD_LIMIT, len(small), n, percent(len(small), n)))
    print("docstring available: %d of %d (%s), no docstring: %d, "
          "docstring of another class: %d"
          % (len(compared), n, percent(len(compared), n),
             n - len(docstrings), len(other)))
    print("docstring agreement: %d of %d (%s)"
          % (len(agree), len(compared), percent(len(agree), len(compared))))
    if disagree:
        shown = disagree[:SHOWN_DISAGREEMENTS]
        more = len(disagree) - len(shown)
        print("docstring disagreement: " + ", ".join(shown)
              + (" (and %d more)" % more if more else ""))
    if sizes:
        sizes.sort()
        p95 = sizes[min(len(sizes) - 1, int(0.95 * len(sizes)))]
        print("card size (characters): min %d, median %d, p95 %d, max %d"
              % (sizes[0], int(statistics.median(sizes)), p95, sizes[-1]))
    print("build time: %.1f s for %d class pages" % (build_seconds,
                                                      class_pages))
    return 0


if __name__ == "__main__":
    sys.exit(main())
