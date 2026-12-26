"""Doxygen class pages split into a card and one section per member.

A Doxygen class page lists every member, then every inherited member, and
only then the "Detailed Description": the useful text starts tens of
thousands of characters in. This module reads such a page by its HTML
markers (CSS classes Doxygen itself writes), never by names of any library:

  div.title                 "<Name> Class Reference"
  div.contents > p          the one-line brief
  table.memberdecls         member summary; rows tr.memitem:ID / tr.memdesc:ID;
                            a row with the class token "inherit" is inherited
  h2.groupheader            "Detailed Description" followed by div.textblock
  h2.memtitle + div.memitem one documented member (memproto and memdoc)
  div.examplegrid_text      the name of a linked example

The card is the part a reader needs first: name, brief, description, own
members with their one-line brief, linked examples. Inherited-member lists,
diagrams, image notices and "Definition at line" paragraphs are dropped.
Standard library only.
"""

import html.parser
import re

CARD_CAP_CHARS = 8000       # same cap as read_file for any other file
DESCRIPTION_MAX_CHARS = 5500  # a longer description is cut at a paragraph
MEMBER_LINE_MAX_CHARS = 200
EXAMPLES_MAX = 20

_VOID = {"br", "img", "hr", "meta", "link", "input", "col", "area", "base",
         "wbr", "source"}
# Tags that end a line, and tags that also leave a blank line around them.
_LINE = {"div", "dt", "dd", "tr", "li", "br", "center", "blockquote", "hr"}
_PARAGRAPH = {"p", "ul", "ol", "dl", "table", "h1", "h2", "h3", "h4", "h5",
              "h6", "pre"}
_SKIP_TAGS = {"script", "style", "iframe", "svg", "img", "map", "head"}
# Parts that are navigation, diagrams or links to galleries, not text.
_SKIP_CLASSES = {"examplegrid", "dynheader", "dyncontent", "permalink",
                 "definition", "legend"}
# Doxygen sections that only list links to example pages.
_LINK_SECTIONS = ("Examples:", "Online Examples:", "Tests:")
_TITLE = re.compile(r"\b(Class|Struct|Union|Interface)\b( Template)? "
                    r"Reference")
_OVERLOAD = re.compile(r"\s*\[\d+/\d+\]$")
_MORE = re.compile(r"\s*More\.\.\.\s*$")
_SPACE = re.compile(r"[ \t\r\f\v]+")


class _Node:
    __slots__ = ("tag", "classes", "children")

    def __init__(self, tag, classes):
        self.tag = tag
        self.classes = classes
        self.children = []


class _TreeBuilder(html.parser.HTMLParser):
    """A small, forgiving DOM: an end tag closes everything open below its
    start tag, an end tag nobody opened is ignored."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _Node("#root", frozenset())
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        classes = frozenset()
        for key, value in attrs:
            if key == "class" and value:
                classes = frozenset(value.split())
        node = _Node(tag, classes)
        self.stack[-1].children.append(node)
        if tag not in _VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        node = _Node(tag, frozenset())
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def _tree(raw):
    builder = _TreeBuilder()
    builder.feed(raw)
    builder.close()
    return builder.root


def _elements(node):
    return [c for c in node.children if isinstance(c, _Node)]


def _walk(node):
    """Every element below node, in document order."""
    stack = [node]
    while stack:
        current = stack.pop()
        for child in reversed(current.children):
            if isinstance(child, _Node):
                stack.append(child)
        if current is not node:
            yield current


def _walk_text(node):
    """All text below node, no separators; for short labels only."""
    parts = []
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            parts.append(current)
            continue
        if current.tag in _SKIP_TAGS or current.classes & _SKIP_CLASSES:
            continue
        stack.extend(reversed(current.children))
    return _SPACE.sub(" ", "".join(parts).replace("\xa0", " ")
                      .replace("\n", " ")).strip()


def _is_link_section(node):
    if node.tag != "dl" or "section" not in node.classes:
        return False
    for child in _elements(node):
        if child.tag == "dt":
            return _walk_text(child).startswith(_LINK_SECTIONS)
    return False


def _render(node):
    """Text of a node. Block tags end the line; paragraph tags leave a blank
    line; breaks next to each other merge into the larger one."""
    out = []
    pending = [0]

    def text(value):
        if value:
            if out and pending[0]:
                out.append("\n" * pending[0])
            pending[0] = 0
            out.append(value)

    def visit(current, in_pre):
        if isinstance(current, str):
            if in_pre:
                text(current)
            else:
                value = re.sub(r"\s+", " ", current)
                if value.strip():
                    text(value)
                elif out and pending[0] == 0:
                    out.append(" ")
            return
        if current.tag in _SKIP_TAGS or current.classes & _SKIP_CLASSES:
            return
        if _is_link_section(current):
            return
        level = (2 if current.tag in _PARAGRAPH
                 else 1 if current.tag in _LINE else 0)
        pending[0] = max(pending[0], level)
        if current.tag == "li":
            text("- ")
        elif current.tag in ("td", "th"):
            out.append(" ")
        pre = in_pre or current.tag == "pre" or "fragment" in current.classes
        for child in current.children:
            visit(child, pre)
        pending[0] = max(pending[0], level)
        if current.tag in ("td", "th"):
            out.append(" ")

    visit(node, False)
    return _clean("".join(out))


def _clean(text):
    text = text.replace("\xa0", " ")
    lines = [_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = []
    for line in lines:
        if line or (cleaned and cleaned[-1]):
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _one_line(node):
    return _SPACE.sub(" ", _render(node).replace("\n", " ")).strip()


def _drop_more(text):
    return _MORE.sub("", text).strip()


def is_nested_type_file(path):
    """Doxygen names a nested type's page after its parent: the C++ scope
    separator '::' is written '_1_1' ("classA_1_1B.html")."""
    return "_1_1" in getattr(path, "stem", str(path))


class Member:
    __slots__ = ("group", "signature", "brief")

    def __init__(self, group, signature, brief):
        self.group = group
        self.signature = signature
        self.brief = brief


class ClassPage:
    def __init__(self, name, brief, description, examples, members,
                 sections):
        self.name = name
        self.brief = brief
        self.description = description
        self.examples = examples
        self.members = members
        self.sections = sections  # list of (name, [text, ...])

    # --- sections ---------------------------------------------------------

    def section_names(self):
        return [name for name, _ in self.sections]

    def section(self, name):
        """Documentation of one member, or None if there is no such member.
        The match ignores case, a trailing "()" and a "Class::" prefix."""
        wanted = _section_key(name)
        for title, variants in self.sections:
            if title == name or _section_key(title) == wanted:
                return "\n\n".join(variants)
        return None

    def section_list_text(self):
        names = self.section_names()
        if not names:
            return (self.name + " has no documented members. "
                    "Read the card without a section.")
        return ("No such section in " + self.name + ". Sections: "
                + ", ".join(names))

    # --- card -------------------------------------------------------------

    def card(self, cap=CARD_CAP_CHARS):
        head = [self.name]
        if self.brief:
            head.append(self.brief)
        description = self.description
        # Doxygen repeats the brief as the first paragraph of the description.
        if self.brief and description.startswith(self.brief):
            description = description[len(self.brief):].lstrip()
        parts = ["\n".join(head)]
        if description:
            parts.append("Description:\n"
                         + _cut_paragraphs(description, DESCRIPTION_MAX_CHARS))
        if self.examples:
            shown = self.examples[:EXAMPLES_MAX]
            line = "Examples that use this class: " + ", ".join(shown)
            if len(self.examples) > len(shown):
                line += " (and %d more)" % (len(self.examples) - len(shown))
            parts.append(line)
        footer = ""
        if self.sections:
            footer = ("Documented members: %d. Call read_file again with "
                      "section=<member name> to read one member's "
                      "documentation." % len(self.sections))
        text = "\n\n".join(parts)
        budget = cap - len(text) - len(footer) - 4
        lines, shown = [], 0
        group = None
        previous_brief = None
        for i, member in enumerate(self.members):
            # Getters and setters share one brief; say it once.
            brief = member.brief if member.brief != previous_brief else ""
            previous_brief = member.brief or previous_brief
            line = ("- " + member.signature + (": " + brief if brief else ""))
            if len(line) > MEMBER_LINE_MAX_CHARS:
                line = line[:MEMBER_LINE_MAX_CHARS - 3] + "..."
            extra = line
            if member.group != group:
                extra = (member.group + ":\n" if member.group else "") + line
            # Unless this is the last member, keep room for the cut note.
            reserve = _NOTE_ROOM if i < len(self.members) - 1 else 0
            if budget - len(extra) - 1 < reserve:
                break
            lines.append(extra)
            budget -= len(extra) + 1
            group = member.group
            shown += 1
        if self.members:
            block = "Own members:\n" + "\n".join(lines) if lines else ""
            if shown < len(self.members):
                note = ("[Member list cut: %d of %d own members are shown. "
                        "Use section=<member name> for one member; a section "
                        "name that does not exist returns the card.]" % (shown, len(self.members)))
                block = (block + "\n" if block else "") + note
            text += "\n\n" + block
        if footer:
            text += "\n\n" + footer
        if len(text) > cap:  # only if the fixed parts alone are too long
            text = text[:cap - 40].rstrip() + "\n[Card cut at the limit.]"
        return text


_NOTE_ROOM = 330


def _section_key(name):
    key = name.strip()
    if "::" in key:
        key = key.rsplit("::", 1)[1]
    if key.endswith("()"):
        key = key[:-2]
    return key.strip().lower()


def _cut_paragraphs(text, limit):
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = limit
    return (text[:cut].rstrip()
            + "\n[Description cut: it has %d characters.]" % len(text))


def parse_class_page(raw):
    """Parse a Doxygen class page; None if the page is not one."""
    root = _tree(raw)
    title = None
    contents = None
    for node in _walk(root):
        if title is None and node.tag == "div" and "title" in node.classes:
            title = _one_line(node)
        if contents is None and node.tag == "div" and "contents" in node.classes:
            contents = node
        if title is not None and contents is not None:
            break
    if title is None or contents is None:
        return None
    match = _TITLE.search(title)
    if not match:
        return None
    name = title[:match.start()].strip()

    brief = ""
    for child in _elements(contents):
        if child.tag == "p":
            text = _drop_more(_one_line(child))
            if not text.startswith("#include"):
                brief = text
        break  # only the first element can be the brief

    description = ""
    examples = []
    sections = {}
    section_order = []
    group = ""
    rows = {}      # member id -> [group, item texts, brief]
    order = []
    empty_id = 0
    for parent in _walk_with_root(root):
        children = _elements(parent)
        for i, node in enumerate(children):
            classes = node.classes
            if node.tag == "tr":
                kind, row_id = None, None
                for token in classes:
                    if token.startswith("memitem:"):
                        kind, row_id = "item", token[len("memitem:"):]
                    elif token.startswith("memdesc:"):
                        kind, row_id = "desc", token[len("memdesc:"):]
                if "heading" in classes:
                    group = _one_line(node)
                elif kind and "inherit" not in classes:
                    if row_id == "":
                        empty_id += 1
                        row_id = "#%d" % empty_id
                    entry = rows.get(row_id)
                    if entry is None:
                        entry = rows[row_id] = [group, [], ""]
                        order.append(row_id)
                    if kind == "item":
                        entry[1].append(_one_line(node))
                    else:
                        entry[2] = _drop_more(_one_line(node))
            elif node.tag == "h2" and "groupheader" in classes:
                if not description and _one_line(node) == "Detailed Description":
                    block = _next_block(children, i, "textblock")
                    if block is not None:
                        description = _render(block)
            elif node.tag == "h2" and "memtitle" in classes:
                item = _next_block(children, i, "memitem")
                if item is not None:
                    # Overloads are titled "Name() [1/2]", "Name() [2/2]".
                    title = _OVERLOAD.sub("", _one_line(node))
                    if title not in sections:
                        sections[title] = []
                        section_order.append(title)
                    sections[title].append(_member_text(item))
            elif "examplegrid_text" in classes:
                text = _one_line(node)
                if text and text not in examples:
                    examples.append(text)
    members = []
    for row_id in order:
        group_name, item_texts, brief_text = rows[row_id]
        signature = " ".join(t for t in item_texts if t)
        if signature:
            members.append(Member(group_name, signature, brief_text))
    return ClassPage(name, brief, description, examples, members,
                     [(t, sections[t]) for t in section_order])


def _next_block(children, index, css_class):
    """The next sibling div with the class, stopping at the next heading."""
    for sibling in children[index + 1:]:
        if sibling.tag == "div" and css_class in sibling.classes:
            return sibling
        if sibling.tag == "h2":
            return None
    return None


def _walk_with_root(root):
    yield root
    yield from _walk(root)


def _member_text(item):
    proto = ""
    doc = ""
    for child in _elements(item):
        if child.tag == "div" and "memproto" in child.classes:
            proto = _one_line(child)
        elif child.tag == "div" and "memdoc" in child.classes:
            doc = _render(child)
    return proto + ("\n" + doc if doc else "")
