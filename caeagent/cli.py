"""Command line: python -m caeagent ask|graph "QUESTION" --provider local|cloud|fake"""

import argparse
import contextlib
import hashlib
import sys
from pathlib import Path

from caeagent import projecttest
from caeagent.loop import run, write_line
from caeagent.projecttools import Project
from caeagent.providers import DEFAULT_MODELS, make_provider
from caeagent.vectorstore import SEARCH_BACKENDS

SYSTEM_PROMPT_FILE = Path(__file__).parent / "system_prompt.txt"


def add_run_options(ask):
    """The arguments `ask` and `graph` share (`--docs` is only for `ask`)."""
    ask.add_argument("question")
    ask.add_argument("--provider", choices=["local", "cloud", "fake"],
                     default="local")
    ask.add_argument("--model", help="default depends on the provider")
    ask.add_argument("--effort", default="medium",
                     help="reasoning effort (used by the cloud provider)")
    ask.add_argument("--thinking", choices=["on", "off"], default="off")
    ask.add_argument("--corpus", default="corpus",
                     help="corpus root directory")
    ask.add_argument("--search", default="vector",
                     help="search backend of search_docs: "
                          + ", ".join(SEARCH_BACKENDS)
                          + " (default vector); none = no documentation tools "
                          "(no tools at all without --project)")
    ask.add_argument("--seed", type=int, default=None,
                     help="sampling seed (local provider)")
    ask.add_argument("--temperature", type=float, default=None,
                     help="sampling temperature (local provider); unset = "
                          "the Ollama default")
    ask.add_argument("--system-prompt", help="file with the system prompt "
                     "(default: the generic prompt of the agent)")
    ask.add_argument("--project", help="working copy of a project: adds the "
                     "tools read_file (project files), edit_file and "
                     "run_test; needs --tests-dir and --test")
    ask.add_argument("--tests-dir", help="folder of the behaviour tests "
                     "(sibling of the project folder); the working folder of "
                     "the test runs")
    ask.add_argument("--test", help="the named test run_test runs, "
                     "module.Class.method")
    ask.add_argument("--data-dir", help="data folder for the tests "
                     "(environment variable BRACKET_DATA_DIR)")
    ask.add_argument("--test-timeout", type=float, default=180.0,
                     help="seconds allowed for one test run (default "
                     "%(default)s)")
    ask.add_argument("--sandbox", choices=list(projecttest.SANDBOXES),
                     default="host", help="where run_test runs the code of "
                     "the project: host (default) or a docker container "
                     "without network")
    ask.add_argument("--sandbox-image", help="docker image of the sandbox "
                     "(default %s)" % projecttest.IMAGE)
    ask.add_argument("--log", help="JSON-lines run log file")
    ask.add_argument("--fake-script", help="script file for --provider fake")


def build_parser():
    parser = argparse.ArgumentParser(prog="caeagent")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="ask one question")
    graph = sub.add_parser("graph", help="ask one question through the "
                           "graph (rewrite, search, work, review); the "
                           "documentation always goes through the MCP server")
    for parser_ in (ask, graph):
        add_run_options(parser_)
    ask.add_argument("--docs", choices=["local", "mcp"], default="local",
                     help="how the documentation tools run: local = direct "
                          "calls (default); mcp = through the docs-server "
                          "MCP process")
    server = sub.add_parser("docs-server", help="documentation tools as a "
                            "stdio MCP server")
    server.add_argument("--corpus", required=True,
                        help="corpus root directory")
    server.add_argument("--search", default="vector",
                        choices=list(SEARCH_BACKENDS),
                        help="backend of search_docs when a call names none "
                             "(default vector)")
    return parser


def start_docs(args, stack):
    """With --docs mcp: start the docs server (closed with `stack`) and
    return a function with the signature of caeagent.tools.run_tool that
    asks it. With --docs local, or without documentation tools: None."""
    if args.docs != "mcp" or args.search == "none":
        return None
    from caeagent.docclient import DocsClient
    client = stack.enter_context(DocsClient(args.corpus, search=args.search))
    # The server owns the corpus and the default backend, so those two
    # arguments of run_tool are not used.
    return lambda corpus, name, arguments, search: client.call(name,
                                                               arguments)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "docs-server":
        from caeagent import docserver
        return docserver.main(args)
    if args.command == "graph":
        args.docs = "mcp"  # the graph reaches the documentation only this way
    if args.search != "none" and args.search not in SEARCH_BACKENDS:
        print("unknown search backend '%s'; choose one of: %s, none"
              % (args.search, ", ".join(SEARCH_BACKENDS)), file=sys.stderr)
        return 2
    project = box = None
    if args.project:
        if not (args.tests_dir and args.test):
            print("--project needs --tests-dir and --test", file=sys.stderr)
            return 2
        for folder in (args.project, args.tests_dir):
            if not Path(folder).is_dir():
                print("directory '%s' does not exist" % folder,
                      file=sys.stderr)
                return 2
        if args.sandbox == "docker":
            box = projecttest.DockerSandbox(args.project, args.tests_dir,
                                            args.data_dir, args.sandbox_image)
        project = Project(args.project, args.tests_dir, args.test,
                          args.data_dir, args.test_timeout, box)
    if not args.model:
        args.model = DEFAULT_MODELS[args.provider]
    prompt_file = Path(args.system_prompt or SYSTEM_PROMPT_FILE)
    try:
        raw = prompt_file.read_bytes()
    except OSError as exc:
        print("cannot read the system prompt file '%s': %s"
              % (prompt_file, exc.strerror or exc), file=sys.stderr)
        return 2
    system_prompt = raw.decode("utf-8").strip()
    prompt_sha256 = hashlib.sha256(raw).hexdigest()

    log_file = open(args.log, "w", encoding="utf-8") if args.log else None
    exit_code = 1
    try:
        if box:
            box.check()  # before the first model call
        with contextlib.ExitStack() as stack:
            try:
                provider = make_provider(args)
                doc_tool = start_docs(args, stack)
            except Exception as exc:  # no ollama, bad script, no docs server
                outcome, text = "error", ""
                message = type(exc).__name__ + ": " + str(exc)
                write_line(log_file, {"outcome": outcome, "message": message})
            else:
                if args.command == "graph":
                    from caeagent import graph
                    outcome, text, message = graph.run(
                        provider, system_prompt, args.question, args.corpus,
                        args.model, args.thinking, log_file, args.search,
                        project=project, doc_tool=doc_tool)
                else:
                    outcome, text, message = run(
                        provider, system_prompt, args.question, args.corpus,
                        args.model, args.thinking, log_file, args.search,
                        prompt_sha256=prompt_sha256, project=project,
                        sampling={"seed": args.seed,
                                  "temperature": args.temperature}
                        if args.provider != "cloud"
                        else {"seed": None, "temperature": None},
                        doc_tool=doc_tool)
    except projecttest.SandboxError as exc:  # never a test result
        outcome, text, message = "error", "", str(exc)
        exit_code = projecttest.EXIT_SANDBOX
        write_line(log_file, {"outcome": outcome, "message": message,
                              **project.summary()})
    finally:
        if log_file:
            log_file.close()

    if outcome == "answer":
        print(text)
        return 0
    print("outcome: " + outcome + (" - " + message if message else ""),
          file=sys.stderr)
    return exit_code
