"""A small synchronous client for the documentation MCP server.

    with DocsClient(corpus_root, search="keyword") as client:
        client.list_tools()   # {tool name: JSON input schema}
        client.call("search_docs", {"query": "..."})   # the result text

The MCP SDK is asynchronous. The client runs it in one background thread: a
single task starts the server process, keeps the session open and waits for
the end; calls from the caller's thread are handed to that thread and waited
for, at most `timeout` seconds. The start of the server (until it has answered
`initialize`) has its own, longer limit `start_timeout`: a fresh Python process
that imports the MCP package can take tens of seconds on a loaded machine.
Every failure (server does not start, exits, does not answer in time, an error
answer) raises DocsServerError.
"""

import asyncio
import concurrent.futures
import os
import sys
import threading
from pathlib import Path

from mcp import Client, StdioServerParameters

REPO = Path(__file__).resolve().parent.parent


class DocsServerError(Exception):
    pass


class DocsClient:
    def __init__(self, corpus_root, search="keyword", timeout=30,
                 command=None, start_timeout=120):
        self.timeout = timeout
        self.start_timeout = start_timeout
        self.command = list(command) if command else [
            sys.executable, "-m", "caeagent", "docs-server",
            "--corpus", str(Path(corpus_root).resolve()),
            "--search", search]
        self._client = None
        self._error = None
        self._ready = threading.Event()
        self._loop = None

    # --- background thread: one task owns the session ---------------------

    async def _session(self):
        self._stop = asyncio.Event()
        params = StdioServerParameters(
            command=self.command[0], args=self.command[1:],
            env=dict(os.environ),  # the SDK passes only a few variables
            cwd=REPO)              # unless told: the index folders etc.
        try:
            async with Client(params) as client:
                self._client = client
                self._ready.set()
                await self._stop.wait()
        except Exception as exc:  # does not start, or ends while open
            self._error = exc
        finally:
            self._client = None
            self._ready.set()

    def _ask(self, coroutine):
        """Run a coroutine in the background thread and wait for it."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(self.timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise DocsServerError("the docs server did not answer within "
                                  "%s s" % self.timeout) from None
        except Exception as exc:
            raise DocsServerError("docs server call failed: %s: %s"
                                  % (type(exc).__name__, exc)) from exc

    # --- caller's thread ---------------------------------------------------

    def __enter__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever,
                                        daemon=True)
        self._thread.start()
        self._main = asyncio.run_coroutine_threadsafe(self._session(),
                                                      self._loop)
        if not self._ready.wait(self.start_timeout) or self._client is None:
            reason = (str(self._error) if self._error else
                      "no answer within %s s" % self.start_timeout)
            self._close()
            raise DocsServerError("the docs server did not start: " + reason)
        return self

    def __exit__(self, *exc_info):
        self._close()

    def _close(self):
        if self._loop is None:
            return
        if self._client is not None:  # a working session: end it politely
            self._loop.call_soon_threadsafe(self._stop.set)
        else:                         # never came up: stop waiting for it
            self._loop.call_soon_threadsafe(self._main.cancel)
        try:
            self._main.result(10)
        except BaseException:  # cancelled, or an error while closing
            self._main.cancel()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(10)
        if not self._thread.is_alive():
            self._loop.close()
        self._loop = None

    def _live(self):
        if self._client is None:
            raise DocsServerError("the docs server is not running"
                                  + (": %s" % self._error
                                     if self._error else ""))
        return self._client

    def list_tools(self):
        result = self._ask(self._live().list_tools())
        return {t.name: t.input_schema for t in result.tools}

    def call(self, name, arguments):
        result = self._ask(self._live().call_tool(name, arguments))
        text = "".join(c.text for c in result.content
                       if getattr(c, "text", None) is not None)
        if result.is_error:
            raise DocsServerError("the docs server reported an error: "
                                  + text)
        return text
