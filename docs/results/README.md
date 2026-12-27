# Per-task results

These files hold the per-task tables of the measured runs. They are tables of counts, not raw output: the raw run logs stay on the local machine and are not committed. Except for the exploratory run, every number was counted from those logs by a committed script, with no model call.

All runs used the VTK 9.7.1 class reference and the pinned vtk-examples corpus (`eval/fetch_corpus.py`). Measures are set by the plan of each run ([`PREREGISTRATION.md`](../PREREGISTRATION.md)). A table states its limits: 15 tasks per type, one local model (`qwen3:8b`) and one cloud model (`claude-haiku-5-5`), 3 repeats per cell.

| File | Run | What it holds |
|---|---|---|
| `R-01.md` | R-01 (search tasks, local model, tools none, keyword, vector) | totals, paired sign tests and every task, with the current answer key and with the original key of search-05 |
| `R-02.md` | R-02 (search tasks, local oracle and vector, cloud none, keyword, vector, oracle) | the same, for the local and the cloud run, both keys |
| `R-04.md` | R-04 (code tasks, local and cloud, tools none and vector) | totals, paired sign tests and every task; the answer key of search tasks plays no part |
| `graph-exploratory.md` | exploratory run of 2026-12-27 (local model, vector search, loop and graph) | totals, sign test by task and limits; not made by the script below, no per-task table |

## How the files were made

Script: `eval/report_runs.py` (scoring rules in `eval/run_agent.py`: the first VTK class named in the final answer for search tasks, the runner's own test run for code tasks). Each section is the unchanged Markdown output of one command, with its headings moved down two levels. Run from the repository root, with the local logs in `eval/data/runs/`:

```
uv run --python 3.12 python eval/report_runs.py eval/data/runs/R-01-20261111-2244
uv run --python 3.12 python eval/report_runs.py eval/data/runs/r02-local
uv run --python 3.12 python eval/report_runs.py eval/data/runs/r02-cloud
uv run --python 3.12 python eval/report_runs.py eval/data/runs/r04-local
uv run --python 3.12 python eval/report_runs.py eval/data/runs/r04-cloud
```

The sections with the original key add `--tasks-file <file>`: a copy of `eval/tasks.toml` in which search-05 has `expected_classes = ["vtkGradientFilter"]`. The current key also accepts `vtkCellDerivatives` and `vtkDataSetGradient`. The key was widened after the search results were seen. All other tasks are identical in both keys.

The pilot runs (4 cloud search runs, 2 cloud code runs) and the interrupted R-03 runs are not part of these tables.

The commit hashes in the reports belong to the private repository where the project was developed. They do not exist in this one.

Run dates: R-01 2026-11-11; R-02 local 2026-11-13, cloud 2026-11-14; R-04 local and cloud 2026-11-28.
