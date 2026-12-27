# cae-agent-lab

A small agent system that answers questions about VTK (the Visualization Toolkit, used to post-process and visualize simulation results) and fixes or extends VTK code in Python. It measures one question: how far does a small local model get on VTK questions and code tasks, with and without documentation search, compared with a cloud model?

**Short answer.** The local model names the right VTK class in 45 of 45 runs when it is given the right documentation page, but in only about half of them when it has to search for that page. With 15 tasks, the gain from search itself is not shown. The cloud model passes nearly every task without search.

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

**Code tasks** (5 defects to fix, 10 features to add; the test of the task and the project's existing tests must pass), 2026-11-28:

| Condition | Local, thinking on | Local, thinking off | Cloud |
|---|---|---|---|
| No search | 10 | 11 | 45 |
| Vector search | 12 | 14 | 45 |

The cloud model ran with thinking on only.

Many local code runs did not fail on the code itself but stopped at a size limit (4,096 output tokens per call, or the 8,192-token context). Runs out of 45 that ended this way, with thinking on / off: no search 23 / 10, vector search 15 / 9. These numbers describe the model within these limits.

"Correct page given" puts the documentation page of an expected class into the prompt. That page names the answer class, so that row is an upper bound, not a result a search can be expected to reach.

**Answer key change.** After the search results were seen, the key of one task (`search-05`) was widened to accept two more classes. Numbers above use the widened key. Where the original key gives a different total, it is in brackets.

### What the numbers show

Two tests are reported. The **planned test** compares runs in pairs (same task, same repeat): the better condition must win at least 5 more pairs than it loses, with p < 0.05 in a two-sided sign test. It treats the 3 repeats of a task as independent, but they mostly agree with each other, so it overstates the evidence. The **test by task** was added after the runs. It counts each of the 15 tasks once and is the one to rely on.

| Local model, search questions | Thinking | Planned test | Test by task: better / worse, p |
|---|---|---|---|
| Correct page against vector search | on | shown | 9 / 0, p = 0.004 |
| Correct page against vector search | off | shown | 9 / 0, p = 0.004 |
| Keyword search against no search | on | not shown | 7 / 2, p = 0.180 |
| Keyword search against no search | off | shown | 6 / 1, p = 0.125 |
| Vector search against no search | on | shown with the widened key only | 7 / 2, p = 0.180 |
| Vector search against no search | off | shown with the widened key only | 5 / 2, p = 0.453 |

The counts in the last column use the widened key; with the original key none of these conclusions changes.

- **Holds in both tests:** the correct page beats vector search. Finding the page is the main loss on search questions, not reading it.
- **Not shown:** that search helps the local model on search questions. More tasks got better than worse, but 15 tasks are too few to tell. Vector search was not shown to beat keyword search either.
- **Code tasks:** vector search was not shown to help the local model in either test. Features are the hard part: at most 8 of 30 feature runs pass in any condition.
- **A passing test was not always enough:** in 10 of the 180 local code runs the test of the task passed but an existing test of the project failed, so the run counts as failed. All 10 were feature tasks with thinking on. The model is not shown the existing tests.
- **Cloud model:** it is the ceiling here, so these tasks cannot show whether search helps it. Estimated cost, computed from the logged tokens at 0.10 USD per million input tokens and 0.50 USD per million output tokens: 0.1234 USD for the search runs and 0.2585 USD for the code runs.

### Example: a search that misses

Question: "Which class converts values stored per node into values stored per element?" The expected answer is `vtkPointDataToCellData`. The local model, with thinking off, gave the same result in all 3 repeats:

| Condition | What happened | Answer |
|---|---|---|
| Vector search | Searched for "converts values stored per node into values stored per element". The expected class was not in the results; the first one was `vtkOBBNode`. | `vtkOBBNode` (wrong) |
| Correct page given | No search | `vtkPointDataToCellData` (correct) |

The question says "node" and "element"; VTK says "point" and "cell".

Per-task tables and all paired tests: [`docs/results/`](docs/results/README.md).

### Exploratory: the graph against the loop

On 2026-12-27 the LangGraph graph was compared with the hand-written loop, both with vector search and the local model. This run is exploratory: it had no approved plan, so it is weaker evidence than the tables above.

| Correct answers or passing runs | Loop | Graph | By task: graph better / worse, p |
|---|---|---|---|
| Search questions, thinking on | 20 of 45 | 18 of 45 | 2 / 5, p = 0.453 |
| Search questions, thinking off | 17 of 45 | 15 of 45 | 3 / 3, p = 1.000 |
| Code tasks, thinking on (1 repeat) | 5 of 15 | 2 of 15 | 0 / 3, p = 0.250 |
| Code tasks, thinking off (2 repeats) | 8 of 30 | 4 of 30 | 0 / 2, p = 0.500 |

The loop had more correct or passing runs in every row, but none of the differences is significant, so the graph was not shown to be better or worse. It used about twice as many tokens on search questions and on code tasks with thinking on, and about 10% more on code tasks with thinking off.

Limits of this run:

- The code part stopped at a fixed time, after 119 of 180 planned runs. Only complete repeats are in the table.
- The computer was busy with other programs, so the time limits of a whole run and of a single test were tripled. No run took longer than the original run limit. The 30-second limit of the documentation server was not changed.
- 7 graph runs (4 search, 3 code) ended with an error and count as failed: the documentation server did not answer in time. The loop did not use that server, so this counts against the graph only.
- The search code changed after the runs above (the vector search is now exact), so these numbers must not be compared with the earlier tables.
- The scripts that started and analysed these runs are not in the repository, and no per-task table is published for this run, so the numbers cannot be reproduced from the repository alone.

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

- **Graph.** One model does the rewrite, work and review steps. Each step gets only what it needs, not the earlier turns. Program checks can overrule the review: on search questions when the first class named in the answer appears in no tool result, on code tasks when the last test run did not pass. With `--search none` the graph starts at the work step.
- **Loop.** Written directly on the Ollama and Anthropic SDKs, with no agent framework. At most 10 model turns for a question and 15 for a code task. It writes a JSON-lines run log.
- **Search.** Three backends: keyword, BM25 and vector (`nomic-embed-text` embeddings stored in Chroma, ranked exactly by cosine distance).
- **MCP server.** `caeagent docs-server` offers `search_docs` and `read_file` over stdio (Model Context Protocol). The graph always uses it; the loop can, with `--docs mcp`.
- **Code sandbox option.** `--sandbox docker` is meant to run the tests of a code task in a container without network. The default is `host`.

## Not measured or not done

- The graph has only been compared with the loop in one exploratory run, with the local model. It has not been measured with the cloud model.
- BM25 search was not part of the measured agent runs.
- Container test execution (`--sandbox docker`) is written but was never run against a real Docker engine.
- There is no web service.
- All planned measurements used the hand-written loop. All runs, planned and exploratory, ran the tests on the host.

## How to run

Needs [uv](https://docs.astral.sh/uv/) and git. Local runs and vector search need [Ollama](https://ollama.com) running. Cloud runs need `ANTHROPIC_API_KEY` and are billed.

**Warning:** in the default `host` mode, code tasks run model-written code on your own machine. Environment variables whose names look like keys, tokens, secrets or passwords are removed, but the code is not isolated from your files or network.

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

On a busy desktop PC with an RTX 3060 Ti, the documentation download took 11 minutes and the vector index 20 minutes. If the server of the test mesh (Harvard Dataverse) does not answer, search questions still work; code tasks and `tests/test_task_fixes.py` need the mesh.

Add `--provider cloud` for the cloud model. For a code task, pass `--project`, `--tests-dir`, `--test` and `--data-dir`, and point `--project` at a copy: the agent edits its files.

## Evaluation method and limits

- Each planned measurement has a written plan with its question, conditions and threshold ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)). The plans of the 2026-11-13, 2026-11-14 and 2026-11-28 runs were committed before the runs. The plan of the 2026-11-11 run was committed shortly after it ended, so the version history does not prove that it came first. That history is in the private repository where the project was developed.
- Scoring is automatic, with 3 repeats per cell.
- 15 search questions and 15 code tasks, one local model, one cloud model, one documentation corpus. The task texts were written by AI agents from the author's ideas, and the author approved the set.
- Both models know VTK from training.
- On code tasks the agent may run the scored test itself, so pass counts are higher than with a hidden test. Some tasks can be solved by reading the project alone.
- In the planned runs the vector index was approximate, so the same query could return a different top 5 after a restart. The search has since been made exact.
- The 2026-11-11 run started from a working tree with uncommitted changes, so its exact code state was not recorded.
- Time limits depend on the machine. Raw run logs are not committed.

## Design decisions

The author made these decisions. AI agents often proposed the options.

| Decision | Why | What it costs |
|---|---|---|
| The local model is the main measure; the cloud model is the ceiling. | In an early trial a cloud model passed nearly every task without tools, so only the local model leaves room to measure an effect. The measured runs confirmed this. | The tasks cannot show whether search helps a strong model. |
| The tool-calling loop was written directly on the model SDKs first; LangGraph came later. | Building the loop once shows what a framework does for you. | There are two forms of the agent to maintain, and the graph was not shown to be better. |
| Code tasks work on a real engineering part: a jet engine bracket with a tetrahedral mesh and finite element results. | A synthetic grid is not close to real simulation work. | The data must be downloaded separately because its license statements disagree. All code tasks use this one part. |
| A code task passes when its own test and the project's existing tests pass after the agent has finished. The model's own claim does not count. | Code that runs without an error can still give a wrong result. | Every task needs its own test, and a pass is only as good as that test. |
| AI agents write the core code, against acceptance tests written first. A lead AI agent reviews it and the author approves it. | The author's time goes into the question, the task set, the evaluation and the decisions. | The code is not a sample of the author's own programming. |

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
