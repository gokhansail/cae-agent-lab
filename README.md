# cae-agent-lab

A small agent system that answers questions about VTK (the Visualization Toolkit, used to post-process and visualize simulation results) and fixes or extends VTK code in Python. It measures one question: how far does a small local model get on VTK questions and code tasks, with and without documentation search, compared with a cloud model?

## Results

Correct answers or passing runs **out of 45 per cell** (15 tasks x 3 repeats), VTK 9.7.1. Local model: `qwen3:8b` on Ollama. Cloud model: `claude-haiku-5-5` on the Anthropic API.

**Search questions** (the first VTK class named in the answer must be an expected one):

| Condition | Run date | Local, thinking on | Local, thinking off | Cloud |
|---|---|---|---|---|
| No search | 2026-11-11 | 11 | 9 | – |
| Keyword search | 2026-11-11 | 18 | 19 | – |
| Vector search | 2026-11-11 | 23 (20) | 20 (17) | – |
| No search | 2026-11-14 | – | – | 42 |
| Keyword search | 2026-11-14 | – | – | 42 |
| Vector search | local 2026-11-13, cloud 2026-11-14 | 24 (21) | 19 (16) | 41 |
| Correct page given | local 2026-11-13, cloud 2026-11-14 | 45 | 45 | 45 |

**Code tasks** (5 defects to fix, 10 features to add; the behaviour tests must pass), 2026-11-28:

| Condition | Local, thinking on | Local, thinking off | Cloud |
|---|---|---|---|
| No search | 10 | 11 | 45 |
| Vector search | 12 | 14 | 45 |

The cloud model ran with thinking on only.

"Correct page given" puts the documentation page of an expected class into the prompt. That page names the answer class, so that row is an upper bound, not a result a search can be expected to reach.

**Answer key change.** After the search results were seen, the key of one task (`search-05`) was widened to accept two more classes. Numbers above use the widened key. Where the original key gives a different total, it is in brackets.

### What the numbers show

A comparison counts as shown only if it passes the threshold in the measurement plan: on the same task and repeat, the better condition wins at least 5 more pairs than it loses, and a two-sided sign test gives p < 0.05.

- **Passes:** keyword search beats no search for the local model with thinking off (either key). The correct page beats vector search for the local model at both thinking settings (either key).
- **Passes only with the widened key:** vector search beats no search for the local model, at both thinking settings. With the original key it is not shown.
- **Does not pass:** keyword search against no search with thinking on; vector search against keyword search; any tool condition against no search for the cloud model.
- **Code tasks, negative result:** vector search was not shown to help the local model, at either thinking setting.
- The local model knows which class to name far more often when it has the right page. Finding that page is the main loss on search questions.
- Code features are the hard part for the local model: it passes at most 8 of 30 feature runs in any condition.
- The cloud model is the ceiling here: it passes nearly every task without any tool. Cloud cost was 0.1234 USD for the search runs and 0.2585 USD for the code runs.

Per-task tables and all paired tests: [`docs/results/`](docs/results/README.md).

## Architecture

The agent exists in two forms: a hand-written tool-calling loop (`caeagent ask`) and a LangGraph graph (`caeagent graph`).

```mermaid
flowchart LR
    S([task]) --> R[rewrite: up to 3 queries]
    R --> Q[search: documentation via MCP server]
    Q --> W[work: answer, or edit and run tests]
    W --> V[review: pass or revise]
    V -->|revise, at most 2 rounds in total| W
    V -->|pass, or rounds used up| E([result])
```

- **Graph.** One model does the rewrite, work and review steps. Each step gets only what it needs, not the earlier turns. On search questions a program check overrules the review if the answer names a class that no tool result contains. With `--search none` the graph starts at the work step.
- **Loop.** Written directly on the Ollama and Anthropic SDKs, with no agent framework. At most 10 model turns for a question and 15 for a code task. It writes a JSON-lines run log.
- **Search.** Three backends: keyword, BM25 and vector (`nomic-embed-text` embeddings stored in Chroma, ranked exactly by cosine distance).
- **MCP server.** `caeagent docs-server` offers `search_docs` and `read_file` over stdio (Model Context Protocol). The graph always uses it; the loop can, with `--docs mcp`.
- **Code sandbox option.** `--sandbox docker` is meant to run the tests of a code task in a container without network. The default is `host`.

## Not measured or not done

- The graph runs but has not been measured.
- Container test execution (`--sandbox docker`) is written but was never run against a real Docker engine.
- There is no web service.
- All measured results used the hand-written loop, with tests run on the host.

## How to run

Needs [uv](https://docs.astral.sh/uv/) and git. Local runs and vector search need [Ollama](https://ollama.com) running. Cloud runs need `ANTHROPIC_API_KEY` and are billed.

**Warning:** in the default `host` mode, code tasks run model-written code on your own machine. Keys and tokens are removed from its environment, but it is not isolated.

```
# install (Python 3.12 and pinned packages)
uv sync --python 3.12

# data: VTK class reference and examples (210 MB download, about 725 MB of class pages), then the test mesh
uv run --python 3.12 python eval/fetch_corpus.py
uv run --no-project --python 3.12 python eval/fetch_data.py

# models and vector index
ollama pull qwen3:8b
ollama pull nomic-embed-text
uv run --python 3.12 python eval/build_vectors.py --embedder nomic --variant card --corpus eval/data/corpus

# ask with the loop, or with the graph
uv run --python 3.12 python -m caeagent ask "Which VTK class reads a legacy unstructured grid file?" --corpus eval/data/corpus
uv run --python 3.12 python -m caeagent graph "Which VTK class reads a legacy unstructured grid file?" --corpus eval/data/corpus

# tests (they need the test mesh fetched above)
uv run --python 3.12 python -m unittest discover -s tests
```

Add `--provider cloud` for the cloud model. For a code task, pass `--project`, `--tests-dir`, `--test` and `--data-dir`, and point `--project` at a copy: the agent edits its files.

## Evaluation method and limits

- Each measured run has a written plan with its question, conditions and threshold ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)). The plans of the 2026-11-13, 2026-11-14 and 2026-11-28 runs were committed before the runs. The plan of the 2026-11-11 run was committed shortly after it ended, so the version history does not prove that it came first. That history is in the private repository where the project was developed.
- Scoring is automatic, with 3 repeats per cell.
- 15 search questions and 15 code tasks, one local model, one cloud model, one documentation corpus. The task texts were written by AI agents from the author's ideas, and the author approved the set.
- Both models know VTK from training.
- On code tasks the agent may run the scored test itself, so pass counts are higher than with a hidden test. Some tasks can be solved by reading the project alone.
- In these runs the vector index was approximate, so the same query could return a different top 5 after a restart. The search has since been made exact.
- The 2026-11-11 run started from a working tree with uncommitted changes, so its exact code state was not recorded.
- Time limits depend on the machine. Raw run logs are not committed.

## Authorship

The code was written by AI coding agents (Claude Code) under the author's direction. A lead AI agent reviewed the diffs, and the author approved the changes.

## Files

| Path | Content |
|---|---|
| `caeagent/` | Loop, graph, model providers, tools, search backends, MCP server, test runner |
| `eval/` | Task set, data fetch, run and report scripts, base project and behaviour tests |
| `docs/` | Measurement plans and per-task result tables |
| `tests/` | Test suite |
| `docker_tests/` | Sandbox tests that need a real Docker engine, not part of the test suite |
| `.github/workflows/` | CI workflow: the test suite except `tests/test_task_fixes.py`, which needs the downloaded test mesh |

## License

MIT, see `LICENSE`. The downloaded data is not part of this repository and has its own terms: VTK class reference (BSD-3-Clause), VTK examples (Apache-2.0), and the SimJEB bracket data (see `eval/DATA.md`).
