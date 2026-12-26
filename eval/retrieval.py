"""Retrieval table: score a search backend on every task, without a model.

    python eval/retrieval.py --backend keyword|bm25|vector-<embedder>-<variant>
        --corpus DIR [--tasks FILE] [--out FILE] [--k 5] [--depth 20]
        [--rebuild]

For each task the query is the task prompt. The backend returns an ordered
list of result paths (each document once); the top DEPTH are scored.

Hit rule: a result is a hit when it is an expected class page, or an
example file whose code uses an expected class (the map from example files to
the classes they use is built once, caeagent.units.example_map). The
expected classes are alternatives, one is enough. The rank is the 1-based
position of the first hit. Per task the table shows the rank within the top k
(default 5), the rank within the top DEPTH (default 20) and, as one more
column, the rank under the older rule (class page only, top k),
so that earlier numbers stay comparable.

Totals per group (search, code, all): hits in the top k and the top DEPTH,
each with its Wilson 95% interval, the mean reciprocal rank (1 / rank of the
first hit within DEPTH, 0 for none) and the old-rule hits.

Backends are looked up by name in BACKENDS. A backend has prepare(corpus,
rebuild), which loads (and when needed builds) its index and returns facts
about it, and search(corpus, query, k). The first search is made before the
timing starts, so the mean query time does not include loading.
"""

import argparse
import datetime
import json
import math
import re
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from caeagent import docsearch, embedders, units, vectorstore  # noqa: E402

DEFAULT_TASKS = REPO / "eval" / "tasks.toml"
DEFAULT_DEPTH = 20
SHOWN_RESULTS = 3  # results listed per task in the table
Z95 = 1.96


class KeywordBackend:
    """The old keyword search; its ranking code is unchanged."""

    def prepare(self, corpus, rebuild):
        if rebuild:
            docsearch.drop_index(corpus)
        return docsearch.index_info(corpus)

    def search(self, corpus, query, k):
        return [doc["path"]
                for doc, _, _ in docsearch.ranked(corpus, query, k)]


class Bm25Backend:
    """SQLite FTS5 bm25() over cards, member sections and example files."""

    def prepare(self, corpus, rebuild):
        if rebuild:
            units.drop_index(corpus)
        return units.index_info(corpus)

    def search(self, corpus, query, k):
        return units.search(corpus, query, k)


class VectorBackend:
    """A vector backend over a store built by eval/build_vectors.py."""

    def __init__(self, embedder, variant):
        self.embedder, self.variant = embedder, variant

    def prepare(self, corpus, rebuild):
        vectorstore.open_for_search(corpus, self.embedder, self.variant)
        return vectorstore.store_info(self.embedder, self.variant)

    def search(self, corpus, query, k):
        return vectorstore.search(corpus, self.embedder, self.variant,
                                  query, k)


BACKENDS = {"keyword": KeywordBackend(), "bm25": Bm25Backend()}
# vector-minilm-head, vector-minilm-chunks, vector-minilm-card,
# vector-nomic-... (and vector-hash-... with the test-only embedder)
for _e in embedders.EMBEDDERS:
    for _v in vectorstore.VARIANTS:
        BACKENDS["vector-%s-%s" % (_e, _v)] = VectorBackend(_e, _v)


def vtk_version(corpus):
    """VTK version from the corpus manifest (the tarball name in the class
    reference source), or "unknown"."""
    try:
        manifest = json.loads((Path(corpus) / "manifest.json")
                              .read_text(encoding="utf-8"))
        source = manifest["vtk-class-reference"]["source"]
        m = re.search(r"vtkDocHtml-(\d+(?:\.\d+)*)", source)
        return m.group(1) if m else "unknown"
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"


def wilson(hits, n, z=Z95):
    """Wilson score interval of hits out of n: (low, high)."""
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def result_classes(path, example_classes):
    """Classes a result stands for: its own class for a class page, the
    classes its code uses for an example file."""
    name = docsearch.class_name(Path(path))
    if name:
        return {name}
    return set(example_classes.get(Path(path).as_posix(), ()))


def label(path):
    return docsearch.class_name(Path(path)) or Path(path).as_posix()


def first_hit(paths, expected, limit, classes_of):
    for i, p in enumerate(paths[:limit], start=1):
        if classes_of(p) & expected:
            return i
    return None


def score_task(task, paths, k, depth, example_classes):
    """Ranks of one task from the ordered result paths: under the new rule
    within the top k and the top depth, under the old rule within the top k."""
    expected = set(task["expected_classes"])
    rank20 = first_hit(paths, expected, depth,
                       lambda p: result_classes(p, example_classes))
    rank = rank20 if rank20 is not None and rank20 <= k else None
    old_rank = first_hit(paths, expected, k,
                         lambda p: {docsearch.class_name(Path(p))})
    return {"rank": rank, "rank20": rank20, "old_rank": old_rank,
            "classes": [c for c in (docsearch.class_name(Path(p))
                                    for p in paths[:k]) if c],
            "results": [Path(p).as_posix() for p in paths[:k]]}


def run(backend, corpus, tasks, k, depth, rebuild=False):
    impl = BACKENDS[backend]
    info = impl.prepare(corpus, rebuild)
    example_classes = units.example_map(corpus)
    wanted = max(k, depth)
    # The first search loads whatever is still on disk (and warms a model);
    # it is not part of the query time.
    started = time.perf_counter()
    impl.search(corpus, tasks[0]["prompt"], wanted)
    load_ms = 1000 * (time.perf_counter() - started)
    rows = []
    spent = 0.0
    for task in tasks:
        started = time.perf_counter()
        paths = impl.search(corpus, task["prompt"], wanted)
        spent += time.perf_counter() - started
        row = {"id": task["id"], "type": task["type"]}
        row.update(score_task(task, paths, k, depth, example_classes))
        rows.append(row)
    totals = {}
    for name, kinds in (("search", ("search",)), ("code", ("code",)),
                        ("all", ("search", "code"))):
        sel = [r for r in rows if r["type"] in kinds]
        n = len(sel)
        hits = sum(1 for r in sel if r["rank"] is not None)
        hits20 = sum(1 for r in sel if r["rank20"] is not None)
        totals[name + "_hits"] = hits
        totals[name + "_total"] = n
        totals[name + "_hits_20"] = hits20
        totals[name + "_mrr"] = round(
            sum(1 / r["rank20"] for r in sel if r["rank20"]) / max(n, 1), 4)
        totals[name + "_old_hits"] = sum(1 for r in sel
                                         if r["old_rank"] is not None)
        totals[name + "_ci"] = [round(x, 4) for x in wilson(hits, n)]
        totals[name + "_ci_20"] = [round(x, 4) for x in wilson(hits20, n)]
    totals["mean_query_ms"] = round(1000 * spent / max(len(tasks), 1), 1)
    totals["load_ms"] = round(load_ms, 1)
    totals.update(info)
    return rows, totals


def _ci(pair):
    return "%.0f%%-%.0f%%" % (100 * pair[0], 100 * pair[1])


def _cell(value):
    return "-" if value is None else str(value)


def render(report):
    k, depth = report["k"], report["depth"]
    lines = ["# Retrieval table", "",
             "- backend: " + report["backend"],
             "- k: %d, depth: %d" % (k, depth),
             "- VTK version: " + report["vtk_version"],
             "- task file: " + report["tasks_file"],
             "- date: " + report["date"], "",
             "| id | type | rank (top %d) | rank (top %d) | old rule (top %d)"
             " | first results |" % (k, depth, k),
             "|---|---|---|---|---|---|"]
    for r in report["tasks"]:
        shown = ", ".join(label(p) for p in r["results"][:SHOWN_RESULTS])
        lines.append("| %s | %s | %s | %s | %s | %s |"
                     % (r["id"], r["type"], _cell(r["rank"]),
                        _cell(r["rank20"]), _cell(r["old_rank"]), shown))
    t = report["totals"]
    lines += ["",
              "| group | hits top %d | Wilson 95%% | hits top %d | Wilson 95%%"
              " | MRR | old rule top %d |" % (k, depth, k),
              "|---|---|---|---|---|---|---|"]
    for g in ("search", "code", "all"):
        n = t[g + "_total"]
        lines.append("| %s | %d of %d | %s | %d of %d | %s | %.3f | %d of %d |"
                     % (g, t[g + "_hits"], n, _ci(t[g + "_ci"]),
                        t[g + "_hits_20"], n, _ci(t[g + "_ci_20"]),
                        t[g + "_mrr"], t[g + "_old_hits"], n))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tasks", default=str(DEFAULT_TASKS))
    ap.add_argument("--out")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    ap.add_argument("--rebuild", action="store_true",
                    help="build the keyword or bm25 index again, to time it")
    args = ap.parse_args(argv)

    if args.backend not in BACKENDS:
        print("unknown backend %r; known backends: %s"
              % (args.backend, ", ".join(sorted(BACKENDS))), file=sys.stderr)
        return 2
    if args.k < 1 or args.depth < args.k:
        print("--k must be at least 1 and --depth at least --k",
              file=sys.stderr)
        return 2
    corpus = Path(args.corpus)
    if not corpus.is_dir():
        print("corpus folder not found: " + args.corpus, file=sys.stderr)
        return 2
    try:
        with open(args.tasks, "rb") as f:
            tasks = tomllib.load(f)["task"]
    except (OSError, tomllib.TOMLDecodeError, KeyError) as e:
        print("cannot read task file: %s" % e, file=sys.stderr)
        return 2

    try:
        rows, totals = run(args.backend, corpus, tasks, args.k, args.depth,
                           args.rebuild)
    except vectorstore.StoreError as e:
        print(str(e), file=sys.stderr)
        return 2
    report = {"backend": args.backend, "k": args.k, "depth": args.depth,
              "vtk_version": vtk_version(corpus),
              "tasks_file": Path(args.tasks).as_posix(),
              "date": datetime.date.today().isoformat(),
              "tasks": rows, "totals": totals}
    sys.stdout.write(render(report))
    # Timing and sizes vary from run to run, so they stay out of the table
    # (stdout).
    build = totals.get("build_seconds")
    print("index: %s build, %.1f MB; load + first query %.0f ms; "
          "mean query time: %.1f ms"
          % ("%.1f s" % build if build is not None else "unknown",
             (totals.get("index_bytes") or 0) / 1e6, totals["load_ms"],
             totals["mean_query_ms"]), file=sys.stderr)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n",
                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
