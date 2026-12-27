# Exploratory run: the graph against the loop

On 2026-12-27 the LangGraph graph was compared with the hand-written loop, both with vector search and the local model. This run is exploratory: it had no approved plan, so it is weaker evidence than the planned measurements in the [README](../../README.md).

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
- The search code changed after the planned runs (the vector search is now exact), so these numbers must not be compared with the planned results.
- The scripts that started and analysed these runs are not in the repository, and no per-task table is published for this run, so the numbers cannot be reproduced from the repository alone.
