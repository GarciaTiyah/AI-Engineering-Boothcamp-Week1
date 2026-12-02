"""The assistant itself: history, streaming, a structured summary and clean error handling.

Nothing here talks to the network by itself. `Assistant` is given a `client` (the real `anthropic.Anthropic()`
in the app, a fake in the tests), so you can test every function without an API key.

Your job: replace each `# TODO:` with working code. Do not change the names or signatures: the tests call them.
"""
import json
import os
from dataclasses import dataclass

import anthropic

MODEL = os.environ.get("ASSISTANT_MODEL", "claude-opus-5-5")  # same model as the demos; change it in one place
SYSTEM = "You are a concise assistant for an AI engineering bootcamp. Answer in at most five sentences."

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["topic", "key_points", "open_questions"],
    "additionalProperties": False,
}


class AssistantError(Exception):
    """A problem the user should see as one plain sentence, never as a traceback."""


@dataclass
class Reply:
    text: str            # the full reply text
    stop_reason: str     # "end_turn", "max_tokens", ...
    truncated: bool      # True when stop_reason == "max_tokens"
    input_tokens: int = 0
    output_tokens: int = 0


def text_of(content) -> str:
    """Join the text of a reply's content. `content` is a string or a list of blocks (objects with .type/.text).

    Given. Use it wherever you need the words of a reply.
    """
    if isinstance(content, str):
        return content
    return "".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")


def get_api_key(environ=None) -> str:
    """Return ANTHROPIC_API_KEY from `environ` (default: os.environ).

    The key comes from the environment only: never from a file in the repo, never hard-coded.
    Raise AssistantError with a plain message that names the variable if it is missing or empty.
    """
    if environ is None:
        environ = os.environ            # the real environment, unless a test passes its own dict
    key = environ.get("ANTHROPIC_API_KEY", "")
    if not key:                         # catches both "not set" and "set to an empty string"
        raise AssistantError("ANTHROPIC_API_KEY is not set. Set it in your shell, never in a file.")
    return key


def describe_error(exc: Exception) -> str:
    """Turn an anthropic error into one plain sentence for the user.

    - anthropic.RateLimitError: say you were rate limited and to wait and retry
    - other anthropic.APIStatusError: include the status code and say to fix the request, not just retry
    - anthropic.APIConnectionError: say the API could not be reached (check the network)
    - anything else: a generic sentence
    Check RateLimitError first (it is a kind of APIStatusError).
    """
    # Order matters: RateLimitError is a kind of APIStatusError, so it must be checked first.
    if isinstance(exc, anthropic.RateLimitError):
        return "You hit the rate limit. Wait a moment and try again."
    if isinstance(exc, anthropic.APIStatusError):
        return f"The API returned error {exc.status_code}. Fix the request; retrying it unchanged will not help."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the API. Check your network connection and try again."
    return f"Something went wrong: {exc}"


def validate_summary(data, schema=SUMMARY_SCHEMA) -> list:
    """Check `data` against `schema`. Return a list of problems; an empty list means valid.

    You only need the parts SUMMARY_SCHEMA uses: type object / array / string, "required", "properties",
    "additionalProperties": False and "items". Each problem is a short string, for example
    "missing key: topic" or "key_points: expected array".
    """
    problems = []

    # 1. The whole thing must be a JSON object (a dict in Python).
    if not isinstance(data, dict):
        return ["expected an object"]

    # 2. Every required key must be there.
    for key in schema.get("required", []):
        if key not in data:
            problems.append(f"missing key: {key}")

    # 3. No keys the schema does not list (additionalProperties: False).
    if schema.get("additionalProperties") is False:
        for key in data:
            if key not in schema["properties"]:
                problems.append(f"extra key: {key}")

    # 4. Each known key must have the right type; arrays must hold the right item type.
    for key, rule in schema["properties"].items():
        if key not in data:
            continue
        value = data[key]
        if rule["type"] == "string" and not isinstance(value, str):
            problems.append(f"{key}: expected string")
        elif rule["type"] == "array":
            if not isinstance(value, list):
                problems.append(f"{key}: expected array")
            elif rule.get("items", {}).get("type") == "string":
                for item in value:
                    if not isinstance(item, str):
                        problems.append(f"{key}: every item must be a string")
                        break

    return problems


class Assistant:
    def __init__(self, client, model=MODEL, system=SYSTEM, max_tokens=2048, write=print):
        self.client = client
        self.model = model
        self.system = system
        self.max_tokens = max_tokens
        self.write = write          # called with each streamed chunk; tests pass a list's .append
        self.history = []           # [{"role": "user" | "assistant", "content": ...}, ...]

    def ask(self, user_text: str, max_tokens: int = None) -> Reply:
        """Send one user turn, stream the reply, remember both sides, return a Reply.

        Steps:
        1. Add the user message to `self.history`.
        2. Stream with `self.client.messages.stream(model=..., max_tokens=..., system=..., messages=self.history)`.
           Call `self.write(chunk)` for every chunk of `stream.text_stream`, then `stream.get_final_message()`.
        3. Add the assistant reply to the history (use `final.content`).
        4. If `final.stop_reason == "max_tokens"`: call `self.write(...)` with a notice that contains the words
           "cut off", and set `truncated=True` on the Reply.
        5. On any `anthropic.APIError`: remove the user message you added (so the history stays clean) and raise
           `AssistantError(describe_error(exc))`.
        """
        # 1. Remember what the user said.
        self.history.append({"role": "user", "content": user_text})

        try:
            # 2. Send the WHOLE history (the API remembers nothing) and stream the reply piece by piece.
            with self.client.messages.stream(
                model=self.model,
                max_tokens=max_tokens or self.max_tokens,
                system=self.system,
                messages=self.history,
            ) as stream:
                for chunk in stream.text_stream:
                    self.write(chunk)
                final = stream.get_final_message()
        except anthropic.APIError as exc:
            # 5. The call failed: take the user message back out so the history stays clean.
            self.history.pop()
            raise AssistantError(describe_error(exc)) from exc

        # 3. Remember the assistant's reply too, or the model "forgets" what it said next turn.
        self.history.append({"role": "assistant", "content": final.content})

        # 4. A reply that hit max_tokens is cut off: tell the user instead of pretending it is complete.
        truncated = final.stop_reason == "max_tokens"
        if truncated:
            self.write("\n[reply cut off: it hit the max_tokens limit]")

        return Reply(
            text=text_of(final.content),
            stop_reason=final.stop_reason,
            truncated=truncated,
            input_tokens=final.usage.input_tokens,
            output_tokens=final.usage.output_tokens,
        )

    def summary(self, max_tokens: int = None) -> dict:
        """Summarize the conversation as a dict that matches SUMMARY_SCHEMA.

        Steps:
        1. Nothing said yet? Raise AssistantError("nothing to summarize yet").
        2. Call `self.client.messages.create(...)` with `messages=self.history + [one extra user message asking
           for a summary]` and `output_config={"format": {"type": "json_schema", "schema": SUMMARY_SCHEMA}}`.
           Do NOT add the summary request or its answer to `self.history`.
        3. If `stop_reason == "max_tokens"` the JSON is cut off: raise AssistantError with a message that contains
           "cut off". Never try to parse half a JSON object.
        4. Parse the reply text as JSON (bad JSON -> AssistantError), check it with `validate_summary`
           (problems -> AssistantError), and return the dict.
        5. Wrap anthropic.APIError the same way as in `ask`.
        """
        # 1. Nothing to summarize yet.
        if not self.history:
            raise AssistantError("nothing to summarize yet")

        # 2. Ask for a summary that must follow SUMMARY_SCHEMA. The request is added to a COPY of the history
        #    (self.history + [...] makes a new list), so the summary never ends up in the conversation.
        request = {"role": "user", "content": "Summarize our conversation so far as JSON."}
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens or self.max_tokens,
                system=self.system,
                messages=self.history + [request],
                output_config={"format": {"type": "json_schema", "schema": SUMMARY_SCHEMA}},
            )
        except anthropic.APIError as exc:
            # 5. Same clean error handling as in ask().
            raise AssistantError(describe_error(exc)) from exc

        # 3. Cut off means half a JSON object: report it, never try to parse it.
        if response.stop_reason == "max_tokens":
            raise AssistantError("the summary was cut off (max_tokens); try again with a larger limit")

        # 4. Parse the JSON, then check it against the schema.
        try:
            data = json.loads(text_of(response.content))
        except json.JSONDecodeError as exc:
            raise AssistantError(f"the summary was not valid JSON: {exc}") from exc
        problems = validate_summary(data)
        if problems:
            raise AssistantError("the summary did not match the schema: " + "; ".join(problems))
        return data
