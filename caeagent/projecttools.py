"""The project tools of a code-task run: read_file, edit_file and run_test on
a working copy of a project.

A tool never raises to the loop: every problem comes back as result text that
starts with "Error". The one exception is projecttest.SandboxError (docker is
not usable), which ends the run. Every call also returns a small dict for the
run log.
"""

import time
from pathlib import Path

from caeagent import projecttest, tools

CODE_TURN_LIMIT = 15

PROJECT_SPECS = [
    {
        "name": "edit_file",
        "description": "Replace one piece of text in a project file. 'old' "
                       "must match exactly one place in the file; give "
                       "enough surrounding lines to make it unique. A match "
                       "that differs only in indentation is accepted and "
                       "the file's own indentation is used.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string",
                         "description": "File path relative to the "
                                        "project folder."},
                "old": {"type": "string",
                        "description": "The text to replace."},
                "new": {"type": "string",
                        "description": "The text that takes its place."},
            },
            "required": ["path", "old", "new"],
        },
    },
    {
        "name": "run_test",
        "description": "Run the behaviour test of this task on the current "
                       "state of the project. Returns pass, fail, too_slow "
                       "(the test passed its checks too slowly), broken (the "
                       "test could not run) or timeout, followed by the end "
                       "of the test output.",
        "parameters": {"type": "object", "properties": {}},
    },
]

PROJECT_READ_SPEC = {
    "name": "read_file",
    "description": "Read one file of the project. Long files are cut.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string",
                     "description": "File path relative to the project "
                                    "folder."},
        },
        "required": ["path"],
    },
}


def specs_for(search, project):
    """The tool specs offered to the model. Without a project: the two
    corpus tools, or none for search "none". With a project: the three
    project tools, plus search_docs unless search is "none"; read_file then
    reads project files and, with search, the documentation corpus too."""
    if project is None:
        return [] if search == "none" else tools.TOOL_SPECS
    if search == "none":
        return [PROJECT_READ_SPEC] + PROJECT_SPECS
    search_spec, corpus_read = tools.TOOL_SPECS
    read = dict(corpus_read)
    read["description"] = ("Read one file. A file of the project returns "
                           "its text (long files are cut). "
                           + corpus_read["description"])
    read["parameters"] = {
        "type": "object",
        "properties": dict(
            corpus_read["parameters"]["properties"],
            path={"type": "string",
                  "description": "Project file path relative to the "
                                 "project folder, or corpus file path "
                                 "relative to the corpus root."}),
        "required": ["path"],
    }
    return [search_spec, read] + PROJECT_SPECS


def _indent(line):
    return line[:len(line) - len(line.lstrip())]


def tolerant_edit(text, old, new):
    """Match 'old' line by line ignoring indentation. Returns (new text,
    None), or (None, "none" | "many") when it does not match exactly once."""
    old_lines = old.strip("\n").split("\n")
    if not any(line.strip() for line in old_lines):
        return None, "none"
    lines = text.split("\n")
    want = [line.strip() for line in old_lines]
    hits = [i for i in range(len(lines) - len(old_lines) + 1)
            if [line.strip() for line in lines[i:i + len(old_lines)]] == want]
    if not hits:
        return None, "none"
    if len(hits) > 1:
        return None, "many"
    start = hits[0]
    first = next(j for j, line in enumerate(old_lines) if line.strip())
    wanted_indent = _indent(old_lines[first])
    file_indent = _indent(lines[start + first])
    out = []
    for line in new.strip("\n").split("\n"):
        if not line.strip():
            out.append("")
        elif line.startswith(wanted_indent):
            out.append(file_indent + line[len(wanted_indent):])
        else:
            out.append(file_indent + line.lstrip())
    lines[start:start + len(old_lines)] = out
    return "\n".join(lines), None


class Project:
    """The state of one code-task run: the working copy, the named test and
    what the model did so far."""

    def __init__(self, project_dir, tests_dir, test_ref, data_dir=None,
                 test_timeout=180, sandbox=None):
        self.root = Path(project_dir).resolve()
        self.tests_dir = Path(tests_dir).resolve()
        self.test_ref = test_ref
        self.data_dir = data_dir
        self.test_timeout = test_timeout
        self.sandbox = sandbox  # a DockerSandbox, or None for the host
        self.last_test = None  # status of the last run_test, None = stale
        self.test_ever_run = False
        self.edit_calls = 0
        self.edits_applied = 0
        self.repeated_edits = 0
        self.test_runs = 0
        self._seen_edits = set()

    def copy_roots(self):
        """Folders whose paths the model must not see: the one that holds
        the project and the tests."""
        return {self.root.parent, self.tests_dir.parent}

    # -- paths -----------------------------------------------------------

    def resolve(self, path):
        """(file path, None) inside the project, or (None, error text)."""
        candidate = Path(path)
        if candidate.is_absolute() or candidate.drive or candidate.root:
            return None, ("Error: absolute paths are not allowed. Use a "
                          "path relative to the project folder.")
        target = (self.root / candidate).resolve()
        if not target.is_relative_to(self.root):
            return None, "Error: the path is outside the project folder."
        return target, None

    # -- tools -----------------------------------------------------------

    def call(self, name, arguments, corpus, search, doc_tool=None):
        """Run one tool call. Returns (result text, log dict or None).
        `doc_tool` (default tools.run_tool) runs the documentation tools."""
        doc_tool = doc_tool or tools.run_tool
        if not isinstance(arguments, dict):
            return "Error: tool arguments must be an object.", None
        if name == "read_file":
            return self.read_file(arguments, corpus, search, doc_tool), None
        if name == "edit_file":
            return self.edit_file(arguments)
        if name == "run_test":
            return self.run_test()
        if name == "search_docs" and search != "none":
            return doc_tool(corpus, name, arguments, search), None
        return "Error: unknown tool: " + str(name), None

    def read_file(self, arguments, corpus, search, doc_tool=None):
        path = arguments.get("path")
        if not isinstance(path, str) or not path:
            return "Error: read_file needs a text argument 'path'."
        target, error = self.resolve(path)
        if error:
            return error
        if target.is_file():
            text = target.read_text(encoding="utf-8", errors="replace")
            return tools._cut(text)
        if search != "none":  # a documentation page, read as in a run without a project
            return (doc_tool or tools.run_tool)(corpus, "read_file",
                                                arguments, search)
        return "Error: no such file: " + path

    def edit_file(self, arguments):
        path, old, new = (arguments.get(k) for k in ("path", "old", "new"))
        self.edit_calls += 1
        key = (path, old, new)
        repeated = key in self._seen_edits
        self._seen_edits.add(key)
        if repeated:
            self.repeated_edits += 1

        def done(status, text):
            return text, {"status": status, "repeated": repeated}

        if not (isinstance(path, str) and path and isinstance(old, str)
                and isinstance(new, str)):
            return done("error", "Error: edit_file needs the text arguments "
                                 "'path', 'old' and 'new'.")
        if old == "":
            return done("error", "Error: 'old' must not be empty.")
        target, error = self.resolve(path)
        if error:
            return done("refused", error)
        if not target.is_file():
            return done("error", "Error: no such file: " + path)
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        status = "applied"
        if count == 1:
            result = text.replace(old, new)
        elif count > 1:
            return done("ambiguous",
                        "Error: the text appears %d times in %s; nothing "
                        "was changed. Include more surrounding lines so "
                        "that it matches once." % (count, path))
        else:
            result, why = tolerant_edit(text, old, new)
            if why == "many":
                return done("ambiguous",
                            "Error: the text matches more than one place in "
                            "%s (ignoring indentation); nothing was "
                            "changed. Include more surrounding lines." % path)
            if why:
                return done("no_match",
                            "Error: the text was not found in %s; nothing "
                            "was changed. Read the file and copy the lines "
                            "exactly." % path)
            status = "applied_indent"
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(result)
        self.edits_applied += 1
        self.last_test = None  # the project changed since the last run
        note = ("" if status == "applied" else
                " (the indentation of the file was used)")
        return done(status, "OK: edited %s%s." % (path, note))

    def run_test(self):
        started = time.perf_counter()
        status, output = projecttest.run_named_test(
            self.test_ref, self.tests_dir, self.test_timeout, self.data_dir,
            self.sandbox)
        seconds = round(time.perf_counter() - started, 3)
        self.test_runs += 1
        self.test_ever_run = True
        self.last_test = status
        if status == projecttest.TIMEOUT:
            text = ("timeout\nThe test did not finish within %d seconds."
                    % self.test_timeout)
        else:
            text = status + "\n" + projecttest.short_output(
                projecttest.mask_paths(output, self.copy_roots()))
        return text, {"status": status, "seconds": seconds}

    # -- loop support ----------------------------------------------------

    def stop_message(self):
        """What to tell a model that stopped without a passing test, or None
        when it may stop."""
        if self.last_test == projecttest.PASS:
            return None
        if not self.test_ever_run:
            return ("You stopped, but you have not run the test. Call "
                    "run_test to check your work, and keep working until "
                    "it passes.")
        if self.last_test is None:
            return ("You changed a file after the last test run. Call "
                    "run_test again, and keep working until it passes.")
        return ("You stopped, but the last test run result was %s, so the "
                "task is not done. Read the output, change the code with "
                "edit_file, call run_test again, and keep working until it "
                "passes." % self.last_test)

    def summary(self):
        return {"edit_calls": self.edit_calls,
                "edits_applied": self.edits_applied,
                "repeated_edits": self.repeated_edits,
                "test_runs": self.test_runs,
                "last_test": self.last_test}
