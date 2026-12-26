"""Model providers. All share one shape:

    provider.complete(messages, tools) -> Reply

`messages` is the neutral history built by the loop:
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"name", "arguments",
        optional "id"}], "raw": provider-native content or None}
    {"role": "tool", "name": str, "content": str, optional "id": str}
`tools` is tools.TOOL_SPECS. Each provider converts to its own wire format.
`stop_reason` in a Reply is one of tool_use, end_turn, max_tokens, refusal.
Anything else is passed through and the loop treats it as an error.
"""

import json
import os
from dataclasses import dataclass, field

# Output limit per model call on the local model. Thinking tokens count
# against it, so it must leave room for them (1000 was seen to cut an answer).
LOCAL_NUM_PREDICT = 4096
LOCAL_NUM_CTX = 8192
# Output limit per cloud call (thinking counts against it).
CLOUD_MAX_TOKENS = 16000

DEFAULT_MODELS = {
    "local": "qwen3:8b",
    "cloud": "claude-haiku-5-5",
    "fake": "fake",
}


@dataclass
class Reply:
    text: str = ""
    # [{"name", "arguments"}]; a call may also carry an "id" (cloud).
    tool_calls: list = field(default_factory=list)
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0
    raw: object = None  # provider-native content, replayed unchanged
    # The model id the API answered with (cloud: response.model, a dated id
    # behind an alias); None when the provider does not report one.
    model_id: str = None


class FakeProvider:
    """Plays the turns of a JSON script in order (format: see the tests)."""

    def __init__(self, script_path):
        if not script_path:
            raise ValueError("the fake provider needs --fake-script")
        with open(script_path, encoding="utf-8") as f:
            self.turns = json.load(f)["turns"]
        self.next_turn = 0

    def complete(self, messages, tools):
        if self.next_turn >= len(self.turns):
            raise RuntimeError("the fake script has no more turns")
        t = self.turns[self.next_turn]
        self.next_turn += 1
        # Test-only hook, never set in a real run: CAEAGENT_FAKE_RECEIVED
        # names a file; each call appends what the model received.
        received = os.environ.get("CAEAGENT_FAKE_RECEIVED")
        if received:
            with open(received, "a", encoding="utf-8") as f:
                f.write(json.dumps({"messages": messages,
                                    "tools": [x["name"] for x in tools]},
                                   default=str) + "\n")
        return Reply(
            text=t.get("text", ""),
            tool_calls=list(t.get("tool_calls") or []),
            stop_reason=t["stop_reason"],
            input_tokens=t.get("input_tokens", 0),
            output_tokens=t.get("output_tokens", 0),
            model_id=t.get("response_model"),
        )


class LocalProvider:
    """Ollama through its Python SDK, native chat API with tools."""

    def __init__(self, model, thinking, seed=None, temperature=None):
        import ollama  # lazy: only the local provider needs the SDK
        self.ollama = ollama
        self.model = model
        self.thinking = thinking
        self.options = {"num_ctx": LOCAL_NUM_CTX,
                        "num_predict": LOCAL_NUM_PREDICT}
        if seed is not None:
            self.options["seed"] = seed
        if temperature is not None:  # unset = the Ollama default
            self.options["temperature"] = temperature

    def complete(self, messages, tools):
        response = self.ollama.chat(
            model=self.model,
            messages=[self._convert(m) for m in messages],
            tools=[{"type": "function", "function": spec} for spec in tools]
            or None,
            think=self.thinking,
            options=self.options,
        )
        message = response.message
        # Tool calls come from message.tool_calls (done_reason does not show
        # them).
        calls = [{"name": c.function.name,
                  "arguments": dict(c.function.arguments)}
                 for c in (message.tool_calls or [])]
        if calls:
            stop_reason = "tool_use"
        elif response.done_reason == "length":
            stop_reason = "max_tokens"
        elif response.done_reason == "stop":
            stop_reason = "end_turn"
        else:
            stop_reason = str(response.done_reason)
        return Reply(
            text=message.content or "",
            tool_calls=calls,
            stop_reason=stop_reason,
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
        )

    @staticmethod
    def _convert(m):
        if m["role"] == "assistant" and m.get("tool_calls"):
            return {"role": "assistant", "content": m["content"],
                    "tool_calls": [{"function": {"name": c["name"],
                                                 "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]}
        if m["role"] == "tool":
            # Ollama has no call ids: results are matched to calls by order.
            return {"role": "tool", "tool_name": m["name"],
                    "content": m["content"]}
        return {"role": m["role"], "content": m["content"]}


class CloudProvider:
    """Anthropic Messages API through the official SDK; the loop stays ours."""

    def __init__(self, model, thinking, effort):
        if not (os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            raise RuntimeError(
                "no Anthropic API key: set ANTHROPIC_API_KEY")
        import anthropic  # lazy: only the cloud provider needs the SDK
        self.client = anthropic.Anthropic()
        self.model = model
        self.thinking = {"type": "adaptive" if thinking else "disabled"}
        self.effort = effort

    def complete(self, messages, tools):
        system, wire = self._convert(messages)
        extra = {}
        if tools:  # no tools at all: leave the argument out
            extra["tools"] = [{"name": t["name"],
                               "description": t["description"],
                               "input_schema": t["parameters"]}
                              for t in tools]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=CLOUD_MAX_TOKENS,
            system=system,
            messages=wire,
            thinking=self.thinking,
            output_config={"effort": self.effort},
            **extra,
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [{"id": b.id, "name": b.name, "arguments": dict(b.input)}
                 for b in response.content if b.type == "tool_use"]
        return Reply(
            text=text,
            tool_calls=calls,
            stop_reason=str(response.stop_reason),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            raw=list(response.content),
            model_id=(response.model if isinstance(getattr(response, "model", None), str)
                      else None),
        )

    @staticmethod
    def _convert(messages):
        system = ""
        wire = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["id"],
                         "content": m["content"]}
                prev = wire[-1] if wire else None
                if prev and prev["role"] == "user" and prev.get("_results"):
                    prev["content"].append(block)  # same turn: one message
                else:
                    wire.append({"role": "user", "content": [block],
                                 "_results": True})
            elif m["role"] == "assistant":
                # Replay the original blocks (thinking included) unchanged.
                wire.append({"role": "assistant",
                             "content": m["raw"] or m["content"]})
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        for w in wire:
            w.pop("_results", None)
        return system, wire


def make_provider(args):
    if args.provider == "fake":
        return FakeProvider(args.fake_script)
    if args.provider == "local":
        return LocalProvider(args.model, args.thinking == "on",
                             getattr(args, "seed", None),
                             getattr(args, "temperature", None))
    return CloudProvider(args.model, args.thinking == "on", args.effort)
