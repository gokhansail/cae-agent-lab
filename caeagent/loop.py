"""The hand-written tool-calling loop and the JSON-lines run log."""

import json
import time

from caeagent.projecttest import SandboxError
from caeagent.projecttools import CODE_TURN_LIMIT, specs_for
from caeagent.tools import run_tool

TURN_LIMIT = 10  # search tasks; a project run has CODE_TURN_LIMIT


def write_line(log_file, obj):
    if log_file:
        log_file.write(json.dumps(obj) + "\n")
        log_file.flush()  # keep the log even if a later turn crashes


def run(provider, system_prompt, question, corpus, model, thinking, log_file,
        search="vector", sampling=None, prompt_sha256=None, project=None,
        doc_tool=None):
    """Run the loop. Returns (outcome, text, message).

    `text` is the answer and is set only when the outcome is "answer".
    `search` "none" gives the model no documentation tools (and no tools at
    all without a project). `sampling` ({"seed", "temperature"}) is only
    logged here; the provider applies it. `project` (a Project of
    caeagent.projecttools) adds the three project tools; when the model
    stops while the last test run is not a pass, the loop tells it so and
    goes on, up to the turn limit of code tasks. `doc_tool`
    (same signature as caeagent.tools.run_tool) runs the documentation
    tools instead of the direct call, e.g. through the MCP server.
    """
    sampling = sampling or {}
    doc_tool = doc_tool or run_tool
    tools = specs_for(search, project)
    limit = CODE_TURN_LIMIT if project else TURN_LIMIT
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question}]

    def finish(outcome, text="", message=None):
        line = {"outcome": outcome}
        if message:
            line["message"] = message
        if outcome == "answer":
            line["answer"] = text
        if project:
            line.update(project.summary())
        write_line(log_file, line)
        return outcome, text, message

    for turn in range(1, limit + 1):
        started = time.perf_counter()
        try:
            reply = provider.complete(messages, tools)
        except Exception as exc:  # a provider failure is an outcome, not a crash
            return finish("error",
                          message=type(exc).__name__ + ": " + str(exc))

        # Tool calls run only when the model asked for them (tool_use).
        results = []
        if reply.stop_reason == "tool_use":
            for c in reply.tool_calls:
                try:
                    meta = None
                    if not tools:
                        text = "Error: no tools are available."
                    elif project:
                        text, meta = project.call(
                            c.get("name"), c.get("arguments"), corpus,
                            search, doc_tool)
                    else:
                        text = doc_tool(corpus, c.get("name"),
                                        c.get("arguments"), search)
                except SandboxError:  # infrastructure: ends the run (cli)
                    raise
                except Exception as exc:  # a tool failure goes back to the model
                    text, meta = ("Error: " + type(exc).__name__ + ": "
                                  + str(exc)), None
                entry = {"name": c.get("name"),
                         "arguments": c.get("arguments"),
                         "result": text}
                if meta is not None:  # an edit or a test run, for the log
                    entry["edit" if c.get("name") == "edit_file"
                          else "test"] = meta
                results.append(entry)
        nudge = None
        if project and reply.stop_reason == "end_turn":
            nudge = project.stop_message()
        write_line(log_file, {
            "turn": turn,
            "stop_reason": reply.stop_reason,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "thinking": thinking,
            "model": model,
            **({"response_model": reply.model_id} if reply.model_id else {}),
            "search": search,
            "tools": [t["name"] for t in tools],
            "system_prompt_sha256": prompt_sha256,
            "seed": sampling.get("seed"),
            "temperature": sampling.get("temperature"),
            "duration_s": round(time.perf_counter() - started, 3),
            "tool_calls": results,
            "text": reply.text or "",
            **({"nudged": nudge is not None} if project else {}),
        })

        # One branch per stop reason.
        if reply.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": reply.text,
                             "tool_calls": reply.tool_calls,
                             "raw": reply.raw})
            for c, r in zip(reply.tool_calls, results):
                messages.append({"role": "tool", "name": r["name"],
                                 "content": r["result"], "id": c.get("id")})
        elif reply.stop_reason == "end_turn":
            if nudge is None:
                return finish("answer", text=reply.text)
            messages.append({"role": "assistant",
                             "content": reply.text or "(no text)",
                             "tool_calls": [], "raw": reply.raw})
            messages.append({"role": "user", "content": nudge})
        elif reply.stop_reason == "max_tokens":
            return finish("max_tokens",
                          message="the reply was cut at the output limit")
        elif reply.stop_reason == "refusal":
            return finish("refusal", message="the model refused")
        else:
            return finish("error", message="unexpected stop reason: "
                          + str(reply.stop_reason))

    return finish("turn_limit", message="no final answer after "
                  + str(limit) + " turns")
