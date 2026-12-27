"""The agent graph: one LangGraph graph for both task types.

    rewrite -> search -> work -> review -> work (on revise, at most 2 rounds)

    rewrite  the task text becomes at most 3 short queries (one model call)
    search   one search_docs call per query, through the MCP server (no model)
    work     search task: the model answers, with the documentation tools;
             code task: the edit / run_test loop, at most 15 model turns
    review   the same model reads the answer (code: the diff and the last
             test output too) and says `pass` or `revise` with a note; a program
             check can overrule it (see Run.review)

A last round that did not end with end_turn gives no answer: the outcome says
how it ended. A last round that leaves the project broken is undone.
An answer whose last review still says `revise` is returned with a warning
on stderr; the outcome line of the log holds the last verdict as "review".

A node gets only what it needs: the task text, the search result, the review
note, for code the last diff and test output. It never gets the turns of
another node or round. The state below holds exactly what the nodes pass on.

One JSON line per node execution goes to the log; the last line is the
outcome, as in the loop of caeagent.loop.
"""

import difflib
import re
import sys
import time
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from caeagent import projecttest
from caeagent.docclient import DocsServerError
from caeagent.docsearch import CLASS_NAME_RE
from caeagent.loop import TURN_LIMIT, write_line
from caeagent.projecttools import CODE_TURN_LIMIT, specs_for

MAX_QUERIES = 3
MAX_ROUNDS = 2     # review rounds, so also work rounds
DIFF_CAP = 3000    # characters of the diff a node gets (8K-token context)
WARNING_NOTE_CAP = 200  # characters of the review note in the warning line
# Ways a work round can end without an answer; each is an outcome kind.
UNFINISHED = ("turn_limit", "repeated_edit", "max_tokens", "refusal")
PROMPT_FILE = Path(__file__).parent / "graph_prompt.txt"


class State(TypedDict, total=False):
    task: str          # the task text
    queries: list      # from rewrite
    search_result: str  # from search
    answer: str        # the last answer of work
    diff: str          # code: changes against the start of the run
    test_output: str   # code: result text of the last run_test
    broken: bool       # code: the round ended with a broken project
    note: str          # the last review note
    verdict: str       # "pass" or "revise"
    round: int         # the current work / review round, 1 or 2
    end_reason: str    # how work ended: end_turn, turn_limit, ...


class RunError(Exception):
    """The run cannot go on (provider failure, documentation server gone)."""


def prompt_section(name):
    text = PROMPT_FILE.read_text(encoding="utf-8")
    parts = re.split(r"^\[(\w+)\]\s*$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], (p.strip() for p in parts[2::2])))[name]


# --- the project folder: snapshot, undo, diff ---------------------------------

def snapshot(root):
    """{relative path: bytes} of the project files."""
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(Path(root).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
            and p.suffix != ".pyc"}


def restore(root, files):
    """Put the project folder back to a snapshot."""
    for rel in set(snapshot(root)) - set(files):
        (Path(root) / rel).unlink()
    for rel, data in files.items():
        target = Path(root) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def diff_of(root, before):
    """Unified diff of the project now against a snapshot."""
    now = snapshot(root)
    out = []
    for rel in sorted(set(now) | set(before)):
        if now.get(rel) == before.get(rel):
            continue
        a = before.get(rel, b"").decode("utf-8", "replace").splitlines()
        b = now.get(rel, b"").decode("utf-8", "replace").splitlines()
        out.extend(difflib.unified_diff(a, b, "a/" + rel, "b/" + rel,
                                        lineterm=""))
    text = "\n".join(out) or "(no changes)"
    if len(text) > DIFF_CAP:
        text = text[:DIFF_CAP] + "\n[Cut: the diff is longer.]"
    return text


# --- the graph ------------------------------------------------------------------

class Run:
    """One run: the provider, the tools and the log, with a method per node."""

    def __init__(self, provider, system_prompt, corpus, model, thinking,
                 log_file, search, project, doc_tool):
        self.provider, self.system_prompt = provider, system_prompt
        self.corpus, self.model, self.thinking = corpus, model, thinking
        self.log_file, self.search, self.project = log_file, search, project
        self.doc_tool = doc_tool
        self.tools = specs_for(search, project)
        self.seen = []  # every tool result of this run (the search check)
        self.original = snapshot(project.root) if project else None
        self.round_start = None
        self.verdict, self.note = None, ""  # of the last review

    # -- helpers --

    def call_model(self, messages, tools=()):
        try:
            return self.provider.complete(messages, list(tools))
        except Exception as exc:
            raise RunError(type(exc).__name__ + ": " + str(exc)) from exc

    def log_node(self, node, rnd, started, tin, tout, calls, **extra):
        write_line(self.log_file, {
            "node": node, "round": rnd, "model": self.model,
            "thinking": self.thinking,
            "input_tokens": tin, "output_tokens": tout,
            "duration_s": round(time.perf_counter() - started, 3),
            "tool_calls": calls, **extra})

    def doc_call(self, name, arguments):
        try:
            return self.doc_tool(self.corpus, name, arguments, self.search)
        except DocsServerError as exc:
            raise RunError(str(exc)) from exc

    # -- nodes --

    def rewrite(self, state):
        started = time.perf_counter()
        reply = self.call_model([
            {"role": "system", "content": prompt_section("rewrite")},
            {"role": "user", "content": state["task"]}])
        lines = [ln.strip() for ln in (reply.text or "").splitlines()]
        queries = [ln for ln in lines if ln][:MAX_QUERIES] or [state["task"]]
        self.log_node("rewrite", 1, started, reply.input_tokens,
                      reply.output_tokens, [], queries=queries)
        return {"queries": queries}

    def search_node(self, state):
        started = time.perf_counter()
        calls, parts = [], []
        for query in state["queries"]:
            arguments = {"query": query}
            result = self.doc_call("search_docs", arguments)
            self.seen.append(result)
            calls.append({"name": "search_docs", "arguments": arguments,
                          "result": result})
            parts.append("Query: " + query + "\n" + result)
        self.log_node("search", 1, started, 0, 0, calls)
        return {"search_result": "\n\n".join(parts)}

    def work_input(self, state):
        parts = ["Task:\n" + state["task"]]
        if state.get("search_result"):
            parts.append("Documentation search result:\n"
                         + state["search_result"])
        if state.get("verdict"):  # a second round
            parts.append("Review note on the previous round:\n"
                         + state["note"])
            if self.project:
                parts.append("Changes made to the project so far (diff):\n"
                             + state["diff"])
                parts.append("Last test output:\n" + state["test_output"])
        return "\n\n".join(parts)

    def work(self, state):
        started = time.perf_counter()
        rnd = state["round"] + 1 if state.get("verdict") else 1
        update = {}
        if self.project:
            if state.get("broken"):  # undo the round that broke the project
                restore(self.project.root, self.round_start)
                update["test_output"] = (state["test_output"] + "\n(These "
                                         "changes were undone: the project "
                                         "was broken.)")
                update["diff"] = diff_of(self.project.root, self.original)
                update["broken"] = False
                self.project.last_test = None  # the project changed again
                state = dict(state, **update)
            self.round_start = snapshot(self.project.root)
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self.work_input(state)}]
        limit = CODE_TURN_LIMIT if self.project else TURN_LIMIT
        tin = tout = 0
        calls, edits = [], {}
        answer, end_reason, test_text, test_status = "", "turn_limit", None, None
        for _ in range(limit):
            reply = self.call_model(messages, self.tools)
            tin, tout = tin + reply.input_tokens, tout + reply.output_tokens
            answer = reply.text or ""
            if reply.stop_reason != "tool_use":
                end_reason = ("end_turn" if reply.stop_reason == "end_turn"
                              else str(reply.stop_reason))
                break
            repeated = False
            results = []
            for c in reply.tool_calls:
                entry = self.tool_call(c)
                calls.append(entry)
                results.append(entry)
                self.seen.append(entry["result"])
                if "test" in entry:
                    test_text, test_status = (entry["result"],
                                              entry["test"]["status"])
                if c.get("name") == "edit_file":
                    key = repr(sorted((c.get("arguments") or {}).items()))
                    edits[key] = edits.get(key, 0) + 1
                    if edits[key] >= 3:  # the third identical edit
                        repeated = True
                        break
            if repeated:
                end_reason = "repeated_edit"
                break
            messages.append({"role": "assistant", "content": reply.text,
                             "tool_calls": reply.tool_calls,
                             "raw": reply.raw})
            for c, r in zip(reply.tool_calls, results):
                messages.append({"role": "tool", "name": r["name"],
                                 "content": r["result"], "id": c.get("id")})
        if self.project:
            update["diff"] = diff_of(self.project.root, self.original)
            # A round without a test run keeps the last known test output.
            if test_text is not None:
                update["test_output"] = test_text
                update["broken"] = test_status == projecttest.BROKEN
            else:
                update.setdefault("test_output", state.get(
                    "test_output", "(the test was not run)"))
                update.setdefault("broken", state.get("broken", False))
        self.log_node("work", rnd, started, tin, tout, calls,
                      end_reason=end_reason)
        return dict(update, round=rnd, answer=answer, end_reason=end_reason)

    def tool_call(self, c):
        name, arguments = c.get("name"), c.get("arguments")
        meta = None
        try:
            if not self.tools:
                text = "Error: no tools are available."
            elif self.project:
                text, meta = self.project.call(name, arguments, self.corpus,
                                               self.search, self.doc_tool)
            else:
                text = self.doc_tool(self.corpus, name, arguments,
                                     self.search)
        except DocsServerError as exc:
            raise RunError(str(exc)) from exc
        except projecttest.SandboxError:  # infrastructure: ends the run (cli)
            raise
        except Exception as exc:  # any other tool failure goes to the model
            text, meta = "Error: " + type(exc).__name__ + ": " + str(exc), None
        entry = {"name": name, "arguments": arguments, "result": text}
        if meta is not None:
            entry["edit" if name == "edit_file" else "test"] = meta
        return entry

    def review(self, state):
        started = time.perf_counter()
        parts = ["Task:\n" + state["task"]]
        if self.project:
            parts.append("Changes made to the project (diff):\n"
                         + state["diff"])
            parts.append("Last test output:\n" + state["test_output"])
        parts.append("Answer of the worker:\n" + (state["answer"] or "(none)"))
        reply = self.call_model([
            {"role": "system", "content": prompt_section("review")},
            {"role": "user", "content": "\n\n".join(parts)}])
        text = (reply.text or "").strip()
        first, _, rest = text.partition("\n")
        words = first.split()
        verdict = ("pass" if words and words[0].strip(".:,;").lower() == "pass"
                   else "revise")
        note = (" ".join(words[1:]) + "\n" + rest).strip()
        if not text:
            note = "The review gave no verdict."
        if not self.project:
            missing = self.unseen_class(state["answer"])
            if missing:
                verdict = "revise"
                note = ("The answer names %s, which appears in no tool "
                        "result of this run. Look the class up in the "
                        "documentation before you name it." % missing)
        else:  # the rule of the loop: no pass without a current passing test
            failed = self.project.stop_message()
            if failed:
                keep = "\n" + note if verdict == "revise" and note else ""
                verdict, note = "revise", failed + keep
        self.log_node("review", state["round"], started, reply.input_tokens,
                      reply.output_tokens, [], verdict=verdict, note=note)
        self.verdict, self.note = verdict, note
        return {"verdict": verdict, "note": note}

    def unseen_class(self, answer):
        """The first class the answer names, if no tool result has it."""
        first = CLASS_NAME_RE.search(answer or "")
        if not first:
            return None
        known = {m.group() for text in self.seen
                 for m in CLASS_NAME_RE.finditer(text)}
        return None if first.group() in known else first.group()

    def undo_broken_end(self, final):
        """After the last round: take its changes back when they left the
        project broken. A round that began with a broken project keeps them.
        True when the changes were taken back."""
        if not (self.project and final.get("broken")):
            return False
        left = snapshot(self.project.root)
        if left == self.round_start:
            return False
        restore(self.project.root, self.round_start)
        # Run by the program, so not counted as a test run of the model.
        status, _ = projecttest.run_named_test(
            self.project.test_ref, self.project.tests_dir,
            self.project.test_timeout, self.project.data_dir,
            self.project.sandbox)
        if status == projecttest.BROKEN:
            restore(self.project.root, left)
            return False
        self.project.last_test = None
        return True


def again(state):
    """The edge after review: back to work on revise, within the rounds."""
    if state["verdict"] == "revise" and state["round"] < MAX_ROUNDS:
        return "work"
    return END


def build(run):
    graph = StateGraph(State)
    graph.add_node("work", run.work)
    graph.add_node("review", run.review)
    if run.search != "none":
        graph.add_node("rewrite", run.rewrite)
        graph.add_node("search", run.search_node)
        graph.add_edge(START, "rewrite")
        graph.add_edge("rewrite", "search")
        graph.add_edge("search", "work")
    else:  # no documentation tools: nothing to search for
        graph.add_edge(START, "work")
    graph.add_edge("work", "review")
    graph.add_conditional_edges("review", again, ["work", END])
    return graph.compile()


def run(provider, system_prompt, question, corpus, model, thinking, log_file,
        search="vector", project=None, doc_tool=None):
    """Run the graph. Returns (outcome, text, message) like caeagent.loop.run.
    `doc_tool` (signature of caeagent.tools.run_tool) reaches the
    documentation through the MCP server."""
    runner = Run(provider, system_prompt, corpus, model, thinking, log_file,
                 search, project, doc_tool)
    try:
        final = build(runner).invoke({"task": question})
        outcome, text, message = "answer", final["answer"], None
        end = final["end_reason"]
        if end in UNFINISHED:
            outcome, text = end, ""
            message = "the last work round ended with " + end
        elif end != "end_turn":
            outcome, text = "error", ""
            message = "unexpected stop reason: " + end
        if runner.undo_broken_end(final):
            undone = ("the last round broke the project; its changes were "
                      "undone")
            message = message + "; " + undone if message else undone
    except RunError as exc:
        outcome, text, message = "error", "", str(exc)
    except projecttest.SandboxError:
        raise
    except Exception as exc:  # a bug or a failing tool is an outcome, not a crash
        outcome, text, message = ("error", "",
                                  type(exc).__name__ + ": " + str(exc))
    line = {"outcome": outcome}
    if message:
        line["message"] = message
    if outcome == "answer":
        line["answer"] = text
    if runner.verdict:
        line["review"] = runner.verdict
    if project:
        line.update(project.summary())
    write_line(log_file, line)
    if outcome == "answer" and runner.verdict == "revise":
        note = " ".join(runner.note.split())
        if len(note) > WARNING_NOTE_CAP:
            note = note[:WARNING_NOTE_CAP] + "..."
        print("warning: the last review did not accept this answer"
              + (": " + note if note else ""), file=sys.stderr)
    return outcome, text, message
