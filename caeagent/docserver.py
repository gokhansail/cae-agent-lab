"""The documentation tools as a stdio MCP server.

    python -m caeagent docs-server --corpus DIR [--search keyword|bm25|vector]

Two tools, with the names, arguments and result text of caeagent.tools:
`search_docs(query, backend)` and `read_file(path, section)`. Each call runs
caeagent.tools.run_tool, so the text is the one a direct call gives. The
process keeps the search indexes and the vector store open between calls
(caeagent.vectorstore holds them for the life of the process).

stdout belongs to the MCP protocol; messages go to stderr.
"""

import os
import sys
from pathlib import Path

from mcp.server import MCPServer

from caeagent.tools import run_tool
from caeagent.vectorstore import SEARCH_BACKENDS


def exit_gate():
    """Test-only hook, never set in a real run: with
    CAEAGENT_DOCS_SERVER_EXIT_AFTER=N the server answers N tool calls and
    exits at once, without an answer, on call N+1 (a server that dies)."""
    limit = os.environ.get("CAEAGENT_DOCS_SERVER_EXIT_AFTER")
    count = [0]

    def gate():
        count[0] += 1
        if limit is not None and count[0] > int(limit):
            os._exit(1)
    return gate


def build_server(corpus, search):
    server = MCPServer("caeagent-docs")
    gate = exit_gate()

    # An argument that is not given is "" (not None): the schema then says
    # type string, as the tool specs of caeagent.tools do.
    @server.tool()
    def search_docs(query: str, backend: str = "") -> str:
        """Search the documentation for pages that match a query. Returns
        the best pages, one line each: file path, class or example name and
        a one-line summary. `backend` is optional; without it the server's
        default backend is used."""
        gate()
        return run_tool(corpus, "search_docs", {"query": query},
                        backend or search)

    @server.tool()
    def read_file(path: str, section: str = "") -> str:
        """Read one file of the documentation corpus. A class page returns
        a short card; pass section with a member name to read the full
        documentation of that member. Any other file returns its text; long
        files are cut."""
        gate()
        arguments = {"path": path}
        if section:
            arguments["section"] = section
        return run_tool(corpus, "read_file", arguments, search)

    return server


def main(args):
    """Entry of `docs-server`. `args` has .corpus and .search."""
    corpus = Path(args.corpus)
    if not corpus.is_dir():
        print("docs-server: corpus folder '%s' does not exist" % args.corpus,
              file=sys.stderr)
        return 2
    build_server(str(corpus), args.search).run()  # stdio
    return 0
