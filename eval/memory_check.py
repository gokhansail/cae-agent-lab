"""Memory check: do the chat model and the query embedder fit on the GPU together?

    python eval/memory_check.py [--chat-model qwen3:8b] [--embed-model
        nomic-embed-text] [--ctx 8192] [--repeats 3] [--also-cpu]

Steps, against a local Ollama server:
  1. unload every model, load the chat model with the context the agent uses
     (num_ctx 8192, thinking off) and measure the chat speed on one fixed
     short prompt (eval tokens per second, from the Ollama response; median
     of --repeats runs after one warm-up run);
  2. read /api/ps: size and size_vram of each loaded model;
  3. embed one query with the embedding model;
  4. read /api/ps again and measure the chat speed again.
If the chat model is no longer fully on the GPU after step 3, the whole
sequence is repeated with the query embedding on the CPU (the embed call gets
the option num_gpu 0); --also-cpu repeats it even when the chat model stayed
on the GPU. Results are printed; nothing is written.

Standard library only. Needs a running Ollama server (OLLAMA_HOST, default
127.0.0.1:11434).
"""

import argparse
import json
import os
import statistics
import sys
import urllib.request

URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not URL.startswith("http"):
    URL = "http://" + URL
PROMPT = "Name three colours of the rainbow, one per line."
QUERY = "search_query: which class reads a legacy VTK file"
NUM_PREDICT = 100


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        URL + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def loaded():
    """{model name: (size, size_vram)} of the models Ollama holds now."""
    return {m["name"]: (m["size"], m["size_vram"])
            for m in call("/api/ps").get("models", [])}


def unload_all():
    for name in loaded():
        call("/api/generate", {"model": name, "keep_alive": 0})


def chat_speed(model, ctx, repeats):
    """Median eval tokens per second over `repeats` runs, after a warm-up."""
    speeds = []
    for run in range(repeats + 1):
        r = call("/api/chat", {
            "model": model, "stream": False, "think": False,
            "messages": [{"role": "user", "content": PROMPT}],
            "options": {"num_ctx": ctx, "num_predict": NUM_PREDICT,
                        "temperature": 0}})
        if run:  # the first run only loads and warms the model
            speeds.append(r["eval_count"] / (r["eval_duration"] / 1e9))
    return statistics.median(speeds), speeds


def placement(snapshot):
    lines = []
    for name, (size, vram) in sorted(snapshot.items()):
        share = 100.0 * vram / size if size else 0.0
        lines.append("  %-24s size %8.1f MB  in GPU memory %8.1f MB  (%.0f%%)"
                     % (name, size / 1e6, vram / 1e6, share))
    return lines or ["  (no model loaded)"]


def fully_on_gpu(snapshot, model):
    for name, (size, vram) in snapshot.items():
        if name == model or name.split(":")[0] == model.split(":")[0]:
            return size > 0 and vram >= size
    return False


def sequence(args, embed_on_cpu):
    label = "CPU" if embed_on_cpu else "GPU (default)"
    print("\n== query embedding on %s ==" % label)
    unload_all()
    before, runs = chat_speed(args.chat_model, args.ctx, args.repeats)
    print("chat speed before embedding: %.1f tokens/s (runs: %s)"
          % (before, ", ".join("%.1f" % s for s in runs)))
    print("loaded after the chat runs:")
    print("\n".join(placement(loaded())))
    body = {"model": args.embed_model, "input": [QUERY]}
    if embed_on_cpu:
        body["options"] = {"num_gpu": 0}
    vector = call("/api/embed", body)["embeddings"][0]
    print("embedded one query: %d numbers" % len(vector))
    snapshot = loaded()
    print("loaded after the embedding:")
    print("\n".join(placement(snapshot)))
    still = fully_on_gpu(snapshot, args.chat_model)
    print("chat model fully on the GPU after the embedding: %s"
          % ("yes" if still else "no"))
    after, runs = chat_speed(args.chat_model, args.ctx, args.repeats)
    print("chat speed after embedding: %.1f tokens/s (runs: %s)"
          % (after, ", ".join("%.1f" % s for s in runs)))
    print("loaded after the second chat runs:")
    print("\n".join(placement(loaded())))
    return still


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chat-model", default="qwen3:8b")
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--also-cpu", action="store_true",
                    help="repeat with the embedding on the CPU even when the "
                         "chat model stayed on the GPU")
    args = ap.parse_args(argv)
    try:
        version = call("/api/version")["version"]
    except OSError as exc:
        print("no Ollama server at %s: %s" % (URL, exc), file=sys.stderr)
        return 2
    print("Ollama %s; chat model %s at context %d; embedding model %s"
          % (version, args.chat_model, args.ctx, args.embed_model))
    still = sequence(args, embed_on_cpu=False)
    if not still or args.also_cpu:
        sequence(args, embed_on_cpu=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
