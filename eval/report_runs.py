"""Report on a measured run directory: recounts everything from the
raw logs written by eval/run_agent.py.

    python eval/report_runs.py eval/data/runs/<run-id> [--tasks-file F] [--json]

Per task and in total, per cell (tool/thinking): correct out of n with a
Wilson 95% interval, runs where an expected class was in a search result
(grounded), outcome counts, mean input and output tokens, mean tool calls,
mean time, and the cost in USD from the logged tokens and the price of the
model (empty for a model without a price). Then the paired sign test: pairs on
(task, repeat) between
two tool conditions at the same thinking setting; exact two-sided binomial
test over the pairs that differ. A difference counts as shown when the better
condition wins at least 5 more pairs than it loses and p < 0.05.

Code runs (header task_type "code"): a run passes when the runner's own
test run passed (outcome "pass"; the model's answer is not read). The cells then
also show passes split by task type (defect, feature), mean applied edits, mean
repeated identical edits, mean test runs per run, and the runs whose project
does not import at the end. A separate section counts the runs whose task test
passed while the project's existing tests did not. All of it is recounted from the turn lines of a
loop log or the node lines of a graph log (the tool calls of the graph's search
node count too).

Only tasks with an answer key in the task file are scored. A log without an
outcome line is unfinished and left out (counted).
"""

import argparse
import json
import sys
import tomllib
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_agent as ra  # noqa: E402
from retrieval import wilson  # noqa: E402

TOOL_ORDER = ["none", "keyword", "bm25", "vector", "oracle"]
MIN_MARGIN = 5
ALPHA = 0.05


def code_facts(turns, last):
    """Counts of one code run, recounted from its turn or node lines."""
    calls = [c for t in turns for c in t.get("tool_calls") or ()]
    edits = [c["edit"] for c in calls if c.get("edit")]
    return {"edits": sum(e.get("status", "").startswith("applied")
                         for e in edits),
            "repeated_edits": sum(bool(e.get("repeated")) for e in edits),
            "test_runs": sum(1 for c in calls if c.get("test")),
            "project_broken": last.get("project_imports") is False}


def load_runs(run_dir, expected_by_task, code_expected=None):
    code_expected = code_expected or {}
    runs, unfinished, unscored = [], 0, 0
    for path in sorted(Path(run_dir).glob("*.jsonl")):
        lines = ra.read_lines(path)
        if not lines or "header" not in lines[0]:
            continue
        h = lines[0]["header"]
        if not ra.finished(lines):
            unfinished += 1
            continue
        is_code = ra.is_code_header(h)
        known = code_expected if is_code else expected_by_task
        if h["task"] not in known:
            unscored += 1
            continue
        expected = known[h["task"]]
        outcome = ra.classify(lines)
        turns = ra.model_lines(lines)
        last = lines[-1]
        calls = sum(len(t.get("tool_calls") or []) for t in turns)
        wall = last.get("wall_s")
        if wall is None:
            wall = sum(t.get("duration_s") or 0 for t in turns)
        runs.append({
            "task": h["task"], "tool": h["tool"], "thinking": h["thinking"],
            "repeat": h["repeat"], "outcome": outcome, "code": is_code,
            "kind": h.get("task_kind"),
            "counts": code_facts(turns, last) if is_code else None,
            "correct": (ra.is_pass(outcome) if is_code else
                        ra.is_correct(outcome, last.get("answer"), expected)),
            "grounded": ra.is_grounded(turns, expected),
            "existing_tests_failed": (
                is_code and last.get("final_test") == "pass"
                and last.get("baseline") not in (None, "pass")),
            "input_tokens": sum(t.get("input_tokens", 0) for t in turns),
            "output_tokens": sum(t.get("output_tokens", 0) for t in turns),
            "tool_calls": calls, "time_s": wall, "header": h,
            "cost_usd": ra.run_cost(h.get("model"), lines)})
    return runs, unfinished, unscored


def cell(runs):
    n = len(runs)
    correct = sum(r["correct"] for r in runs)
    outcomes = {k: 0 for k in ra.OUTCOMES}
    for r in runs:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1

    def mean(key):
        return sum(r[key] for r in runs) / n if n else None

    costs = [r["cost_usd"] for r in runs if r["cost_usd"] is not None]
    lo, hi = wilson(correct, n)
    extra = {}
    if any(r["code"] for r in runs):
        def mean_count(key):
            return (sum(r["counts"][key] for r in runs) / n if n else None)
        extra = {
            "by_type": {k: {"n": sum(r["kind"] == k for r in runs),
                            "correct": sum(r["kind"] == k and r["correct"]
                                           for r in runs)}
                        for k in ("defect", "feature")},
            "mean_edits": mean_count("edits"),
            "mean_repeated_edits": mean_count("repeated_edits"),
            "mean_test_runs": mean_count("test_runs"),
            "project_broken": sum(r["counts"]["project_broken"]
                                  for r in runs),
            "existing_tests_failed": {
                k: sum(r["existing_tests_failed"] and r["kind"] == k
                       for r in runs)
                for k in ("defect", "feature")}}
    return {**extra, "cost_usd": sum(costs) if costs else None,
            "n": n, "correct": correct, "wilson": [lo, hi],
            "grounded": sum(r["grounded"] for r in runs),
            "outcomes": outcomes,
            "mean_input_tokens": mean("input_tokens"),
            "mean_output_tokens": mean("output_tokens"),
            "mean_tool_calls": mean("tool_calls"),
            "mean_time_s": mean("time_s")}


def key_of(r):
    return "%s/%s" % (r["tool"], r["thinking"])


def sort_key(key):
    tool, thinking = key.split("/")
    order = TOOL_ORDER.index(tool) if tool in TOOL_ORDER else len(TOOL_ORDER)
    return (order, tool, thinking != "on")


def group(runs):
    cells = {}
    for r in runs:
        cells.setdefault(key_of(r), []).append(r)
    return {k: cell(cells[k]) for k in sorted(cells, key=sort_key)}


def sign_p(wins_a, wins_b):
    """Exact two-sided sign test over the pairs that differ."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(wins_a, wins_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sign_tests(runs):
    out = []
    by = {}
    for r in runs:
        by[(r["thinking"], r["tool"], r["task"], r["repeat"])] = r["correct"]
    tools = sorted({r["tool"] for r in runs},
                   key=lambda t: (TOOL_ORDER.index(t)
                                  if t in TOOL_ORDER else 99, t))
    for thinking in ("on", "off"):
        for i, a in enumerate(tools):
            for b in tools[i + 1:]:
                wa = wb = pairs = 0
                for (th, tool, task, rep), ok_a in by.items():
                    if th != thinking or tool != a:
                        continue
                    ok_b = by.get((thinking, b, task, rep))
                    if ok_b is None:
                        continue
                    pairs += 1
                    wa += ok_a and not ok_b
                    wb += ok_b and not ok_a
                if not pairs:
                    continue
                p = sign_p(wa, wb)
                shown = abs(wa - wb) >= MIN_MARGIN and p < ALPHA
                out.append({"thinking": thinking, "a": a, "b": b,
                            "pairs": pairs, "wins_a": wa, "wins_b": wb,
                            "p": p, "shown": shown,
                            "better": (a if wa > wb else b) if shown
                            else None})
    return out


def task_sign_tests(runs):
    """The same tool pairs, one sign test point per task: the right answers
    of each tool over the repeats both tools have."""
    by = {}
    for r in runs:
        by[(r["thinking"], r["tool"], r["task"], r["repeat"])] = r["correct"]
    tools = sorted({r["tool"] for r in runs},
                   key=lambda t: (TOOL_ORDER.index(t)
                                  if t in TOOL_ORDER else 99, t))
    out = []
    for thinking in ("on", "off"):
        for i, a in enumerate(tools):
            for b in tools[i + 1:]:
                counts = {}
                for (th, tool, task, rep), ok_a in by.items():
                    if th != thinking or tool != a:
                        continue
                    ok_b = by.get((thinking, b, task, rep))
                    if ok_b is None:
                        continue
                    right = counts.setdefault(task, [0, 0])
                    right[0] += ok_a
                    right[1] += ok_b
                if not counts:
                    continue
                wa = sum(x > y for x, y in counts.values())
                wb = sum(y > x for x, y in counts.values())
                out.append({"thinking": thinking, "a": a, "b": b,
                            "tasks": len(counts), "wins_a": wa, "wins_b": wb,
                            "ties": len(counts) - wa - wb,
                            "p": sign_p(wa, wb)})
    return out


def build(run_dir, tasks_file):
    with open(tasks_file, "rb") as f:
        tasks = tomllib.load(f)["task"]
    expected = {t["id"]: t["expected_classes"] for t in tasks
                if t.get("type") == "search" and t.get("expected_classes")}
    code_expected = {t["id"]: t.get("expected_classes") or [] for t in tasks
                     if t.get("type") == "code"}
    order = [t["id"] for t in tasks
             if t["id"] in expected or t["id"] in code_expected]
    runs, unfinished, unscored = load_runs(run_dir, expected, code_expected)
    first = runs[0]["header"] if runs else {}
    warmups = {}
    for p in sorted(Path(run_dir).glob("warmup*.json")):
        try:
            warmups[p.name] = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            pass
    per_task = {}
    for tid in order:
        sub = [r for r in runs if r["task"] == tid]
        if sub:
            per_task[tid] = group(sub)
    prompts = {}
    for r in runs:
        h = r["header"]
        prompts.setdefault(key_of(r), set()).add(
            (h.get("system_prompt"), h.get("system_prompt_sha256")))
    prompts = {k: sorted(prompts[k], key=str)
               for k in sorted(prompts, key=sort_key)}
    return {
        "prompts": {k: [{"file": f, "sha256": s} for f, s in v]
                    for k, v in prompts.items()},
        "mixed_prompts": sorted(k for k, v in prompts.items()
                                if len({s for _, s in v}) > 1),
        "run_dir": Path(run_dir).as_posix(),
        "run": {k: first.get(k) for k in (
            "run_id", "prereg", "git_commit", "git_dirty", "model",
            "model_digest", "ollama_version", "vtk_version", "temperature",
            "provider", "effort", "thinking_type", "task_type",
            "project_origin", "tests_origin", "turn_limit")},
        "run_type": "code" if any(r["code"] for r in runs) else "search",
        "warmup": warmups, "n_runs": len(runs),
        "outcome_kinds": list(ra.OUTCOMES),
        "total": group(runs),
        "total_cost_usd": (sum(r["cost_usd"] for r in runs
                               if r["cost_usd"] is not None)
                           if any(r["cost_usd"] is not None for r in runs)
                           else None),
        "per_task": per_task,
        "sign_tests": sign_tests(runs),
        "task_sign_tests": task_sign_tests(runs),
        "unfinished": unfinished, "unscored": unscored}


def fmt(x, spec="%.1f"):
    return "-" if x is None else spec % x


def row(label, key, c):
    o = c["outcomes"]
    other = sum(v for k, v in o.items() if k not in (
        "answer", "max_tokens", "context_full", "timeout", "too_slow",
        "error"))
    return "| %s | %s | %d | %d | %.0f%% (%.0f-%.0f%%) | %d | %d | %d | %d " \
        "| %d | %d | %d | %d | %s | %s | %s | %s | %s |" % (
            label, key, c["n"], c["correct"],
            100 * c["correct"] / c["n"] if c["n"] else 0,
            100 * c["wilson"][0], 100 * c["wilson"][1], c["grounded"],
            o["answer"], o["max_tokens"], o["context_full"], o["timeout"],
            o["too_slow"], o["error"], other,
            fmt(c["mean_input_tokens"], "%.0f"),
            fmt(c["mean_output_tokens"], "%.0f"),
            fmt(c["mean_tool_calls"], "%.2f"), fmt(c["mean_time_s"]),
            fmt(c["cost_usd"], "%.4f"))


def code_row(label, key, c):
    o = c["outcomes"]
    other = sum(v for k, v in o.items() if k not in (
        "pass", "fail", "max_tokens", "context_full", "timeout", "too_slow",
        "broken", "error"))
    d, f = c["by_type"]["defect"], c["by_type"]["feature"]
    return "| %s | %s | %d | %d | %.0f%% (%.0f-%.0f%%) | %d/%d | %d/%d " \
        "| %d | %d | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s | %d " \
        "| %s | %s | %s | %s | %s |" % (
            label, key, c["n"], c["correct"],
            100 * c["correct"] / c["n"] if c["n"] else 0,
            100 * c["wilson"][0], 100 * c["wilson"][1],
            d["correct"], d["n"], f["correct"], f["n"], c["grounded"],
            o["fail"], o["too_slow"], o["broken"], o["max_tokens"],
            o["context_full"], o["timeout"], o["error"], other,
            fmt(c["mean_edits"], "%.2f"),
            fmt(c["mean_repeated_edits"], "%.2f"),
            fmt(c["mean_test_runs"], "%.2f"), c["project_broken"],
            fmt(c["mean_input_tokens"], "%.0f"),
            fmt(c["mean_output_tokens"], "%.0f"),
            fmt(c["mean_tool_calls"], "%.2f"), fmt(c["mean_time_s"]),
            fmt(c["cost_usd"], "%.4f"))


CODE_HEAD = [
    "| task | cell | n | pass | pass % (Wilson 95%) | defect pass "
    "| feature pass | grounded | fail | too_slow | broken | max_tokens "
    "| context_full | timeout | error | other | edits | repeated edits "
    "| test runs | project broken | in tokens | out tokens | tool calls "
    "| time s | cost USD |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    "---|---|---|---|---|---|---|---|"]

HEAD = ["| task | cell | n | correct | correct % (Wilson 95%) | grounded "
        "| answer | max_tokens | context_full | timeout | too_slow | error "
        "| other | in tokens | out tokens | tool calls | time s | cost USD |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
        "---|---|"]


def existing_tests_section(total):
    out = ["", "## Task test passed, existing tests failed", "",
           "Runs whose task test passed while the project's existing tests "
           "did not; they are not counted as passes.", "",
           "| cell | n | defect | feature | total |",
           "|---|---|---|---|---|"]
    sums = [0, 0, 0]
    for key, c in total.items():
        f = c["existing_tests_failed"]
        counts = (c["n"], f["defect"], f["feature"])
        sums = [a + b for a, b in zip(sums, counts)]
        out.append("| %s | %d | %d | %d | %d |"
                   % (key, *counts, f["defect"] + f["feature"]))
    out.append("| all | %d | %d | %d | %d |" % (*sums, sums[1] + sums[2]))
    return out


def render(rep):
    r = rep["run"]
    out = ["# Run report: %s" % rep["run_dir"], "",
           "- Pre-registration: %s; model %s (digest %s); Ollama %s; VTK %s"
           % (r["prereg"], r["model"], r["model_digest"],
              r["ollama_version"], r["vtk_version"]),
           "- Commit %s (dirty: %s); temperature %s; seed = repeat number"
           % (r["git_commit"], r["git_dirty"], r["temperature"]),
           "- %d scored runs; %d unfinished logs left out; %d logs of "
           "unscored tasks left out" % (rep["n_runs"], rep["unfinished"],
                                        rep["unscored"])]
    if r.get("provider") == "cloud":
        out.append("- Cloud model %s: thinking %s, effort %s; no temperature "
                   "or seed sent" % (r["model"], r["thinking_type"],
                                     r["effort"]))
    code = rep["run_type"] == "code"
    if code:
        out.append("- Code tasks: project copied from %s, tests from %s; "
                   "turn limit %s; a run passes when the runner's own test "
                   "run passes and the baseline suite passes"
                   % (r.get("project_origin"), r.get("tests_origin"),
                      r.get("turn_limit")))
    head, make_row = (CODE_HEAD, code_row) if code else (HEAD, row)
    out.append("- Total cost: %s USD" % fmt(rep["total_cost_usd"], "%.4f"))
    for key, ps in rep["prompts"].items():
        out.append("- system prompt %s: %s" % (key, "; ".join(
            "%s sha256 %s" % (p["file"], (p["sha256"] or "none")[:12])
            for p in ps)))
    for key in rep["mixed_prompts"]:
        out.append("- WARNING: cell %s mixes more than one system prompt "
                   "hash" % key)
    for name, w in rep["warmup"].items():
        out.append("- %s: time %s s, load_duration %s ns" % (
            name, w.get("time_s"), w.get("load_duration_ns")))
    out += ["", "## Total", ""] + head
    for key, c in rep["total"].items():
        out.append(make_row("all", key, c))
    if code:
        out += existing_tests_section(rep["total"])
    out += ["", "## Paired sign test (pairs on task and repeat)", "",
            "| thinking | A | B | pairs | A wins | B wins | p | shown |",
            "|---|---|---|---|---|---|---|---|"]
    for s in rep["sign_tests"]:
        out.append("| %s | %s | %s | %d | %d | %d | %.4f | %s |" % (
            s["thinking"], s["a"], s["b"], s["pairs"], s["wins_a"],
            s["wins_b"], s["p"],
            ("yes, %s better" % s["better"]) if s["shown"] else "not shown"))
    out += ["", "## Paired sign test by task", "",
            "| thinking | A | B | tasks | A better | B better | ties | p |",
            "|---|---|---|---|---|---|---|---|"]
    for s in rep["task_sign_tests"]:
        out.append("| %s | %s | %s | %d | %d | %d | %d | %.4f |" % (
            s["thinking"], s["a"], s["b"], s["tasks"], s["wins_a"],
            s["wins_b"], s["ties"], s["p"]))
    out += ["", "Repeats of one task are not independent, so this test counts "
            "each task once; it was added after the runs."]
    out += ["", "## Per task", ""] + head
    for tid, cells in rep["per_task"].items():
        for key, c in cells.items():
            out.append(make_row(tid, key, c))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--tasks-file", default=str(ra.DEFAULT_TASKS))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not Path(args.run_dir).is_dir():
        print("run directory not found: " + args.run_dir, file=sys.stderr)
        return 2
    try:
        rep = build(args.run_dir, args.tasks_file)
    except (OSError, tomllib.TOMLDecodeError, KeyError) as e:
        print("cannot read the task file: %s" % e, file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(rep, indent=2) + "\n" if args.json
                     else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
