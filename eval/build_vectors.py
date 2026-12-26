"""Build the vector store of one embedder and variant.

    python eval/build_vectors.py --embedder minilm|nomic --variant head|chunks|card
        --corpus DIR [--store chroma|json] [--force]

Prints build time, vector count, disk size and how many texts the embedding
model had to cut because they were longer than its context (nomic only; the
count is not measured for the other embedders). The store is rebuilt only when
the corpus (paths and sizes), the parameters or the model version changed
(or with --force). The retrieval
backends never build; they ask for this script when the store is missing.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from caeagent import embedders, vectorstore  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embedder", required=True)
    ap.add_argument("--variant", required=True,
                    choices=vectorstore.VARIANTS)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--store", default="chroma",
                    choices=vectorstore.STORE_KINDS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    if args.embedder not in embedders.EMBEDDERS:
        print("unknown embedder %r; known embedders: %s"
              % (args.embedder, ", ".join(sorted(embedders.EMBEDDERS))),
              file=sys.stderr)
        return 2
    if not Path(args.corpus).is_dir():
        print("corpus folder not found: " + args.corpus, file=sys.stderr)
        return 2

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    stats = vectorstore.build(args.corpus, args.embedder, args.variant,
                              args.store, args.force, log)
    print("embedder: " + args.embedder)
    print("variant: " + args.variant)
    print("store: " + args.store)
    if stats["up_to_date"]:
        print("up to date: nothing rebuilt")
    print("vectors: %d" % stats["vectors"])
    print("build time: %.1f s" % stats["build_seconds"])
    print("disk size: %.1f MB" % (stats["disk_bytes"] / 1e6))
    cut = stats.get("truncated")
    if cut is not None:
        print("truncated: %d of %d units" % (cut["units"], stats["vectors"]))
        if cut["units"]:
            print("truncated by kind: " + ", ".join(
                "%s %d" % kv for kv in sorted(cut["by_kind"].items())))
    if stats.get("limit_tokens"):
        print("context limit: %d tokens" % stats["limit_tokens"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
