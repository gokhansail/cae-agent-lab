"""The two tools the model can call, and the code that runs them.

A tool never raises to the loop: every problem (bad arguments, missing file,
path outside the corpus) comes back as plain result text for the model.
"""

from pathlib import Path

from caeagent import vectorstore
from caeagent.doxypage import parse_class_page
from caeagent.docsearch import TOP_N, format_hits, strip_html

# The local model has an 8192-token context, and class pages are large HTML.
# 8000 characters is roughly 2000-3000 tokens: one page fits with room left
# for the prompt, the history and the answer.
READ_CAP_CHARS = 8000

# Tool descriptions sent to the model. They must not contain hints taken from
# any question (no class names as examples).
TOOL_SPECS = [
    {
        "name": "search_docs",
        "description": "Search the documentation for pages that match a "
                       "query. Returns the best pages, one line each: file "
                       "path, class or example name and a one-line "
                       "summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Words to search for."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read one file of the documentation corpus. A class "
                       "page returns a short card: the class description, "
                       "its own members with a one-line summary, and linked "
                       "examples. Pass section with a member name to read "
                       "the full documentation of that member (overloads "
                       "together); a section name that does not exist "
                       "returns the card after a note. Any other file "
                       "returns its text; long files are cut.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string",
                         "description": "File path relative to the corpus "
                                        "root."},
                "section": {"type": "string",
                            "description": "Optional. Member name on a "
                                           "class page."},
            },
            "required": ["path"],
        },
    },
]


def read_file(corpus_root, path, section=None):
    root = Path(corpus_root).resolve()
    # Refuse absolute paths up front (also "/x" and "C:x" forms on Windows).
    candidate = Path(path)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        return ("Error: absolute paths are not allowed. "
                "Use a path relative to the corpus root.")
    # resolve() collapses ".." parts, so a path that climbs out of the root
    # ends up outside it and is caught here.
    target = (root / candidate).resolve()
    if not target.is_relative_to(root):
        return "Error: the path is outside the corpus root."
    if not target.is_file():
        return "Error: no such file: " + str(path)
    text = target.read_text(encoding="utf-8", errors="replace")
    if target.suffix == ".html":
        # A class page comes back as its card (or one member's section).
        page = parse_class_page(text)
        if page is not None:
            if section:
                found = page.section(section)
                if found is not None:
                    return _cut(found)
                # No such member: give the card, which lists the members,
                # after one line that says so (the whole result stays
                # within the cap).
                note = ("Note: the section '" + _one_line(section)
                        + "' does not exist on " + page.name
                        + "; the card below lists the members.")
                return note + "\n\n" + page.card(READ_CAP_CHARS - len(note)
                                                  - 2)
            return page.card(READ_CAP_CHARS)
        # Any other page is mostly markup; the model only needs its text.
        text = strip_html(text)
    return _cut(text)


def _one_line(text, limit=60):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _cut(text):
    """Cap a result at READ_CAP_CHARS and say so."""
    if len(text) > READ_CAP_CHARS:
        return (text[:READ_CAP_CHARS]
                + "\n[Cut: the file has " + str(len(text))
                + " characters; only the first " + str(READ_CAP_CHARS)
                + " are shown.]")
    return text


def search_docs(corpus_root, query, backend="vector"):
    try:
        paths = vectorstore.search_paths(corpus_root, backend, query, TOP_N)
    except vectorstore.StoreError as exc:
        return ("Error: " + backend + " search is not available: " + str(exc))
    except ValueError as exc:  # an unknown backend name (e.g. over MCP)
        return ("Error: " + backend + " search is not available: " + str(exc))
    except OSError as exc:  # the embedding server does not answer
        return ("Error: " + backend + " search is not available: "
                + type(exc).__name__ + ": " + str(exc))
    return format_hits(corpus_root, paths)


def run_tool(corpus_root, name, arguments, search="vector"):
    """Run one tool call and return the result text. `search` is the
    backend search_docs uses."""
    if not isinstance(arguments, dict):
        return "Error: tool arguments must be an object."
    if name == "read_file":
        path = arguments.get("path")
        if not isinstance(path, str) or not path:
            return "Error: read_file needs a text argument 'path'."
        section = arguments.get("section")
        if section is not None and not isinstance(section, str):
            return "Error: read_file argument 'section' must be text."
        return read_file(corpus_root, path, section or None)
    if name == "search_docs":
        query = arguments.get("query")
        if not isinstance(query, str) or not query:
            return "Error: search_docs needs a text argument 'query'."
        return search_docs(corpus_root, query, search)
    return "Error: unknown tool: " + str(name)
