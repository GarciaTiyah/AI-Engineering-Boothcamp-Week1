"""FitCoach: a fitness coach built on top of the Week 1 Assistant.

Everything hard (streaming, history, cut-off notices, clean API errors) is reused from `assistant/core.py`.
This file only adds what makes it a coach: a coach system prompt with safety rules, the user's profile,
a weekly workout plan as JSON against a schema, and a small local workout log.
"""
import json
from datetime import date
from pathlib import Path

import anthropic

from assistant.core import Assistant, AssistantError, describe_error, text_of, validate_summary

COACH_SYSTEM = (
    "You are FitCoach, a friendly and practical fitness coach in a terminal chat. "
    "Give short, clear answers (at most five sentences) with concrete exercises, sets and reps when useful. "
    "Safety rules: you are not a doctor. If the user mentions pain, an injury, dizziness, chest pain, pregnancy "
    "or a medical condition, tell them to stop that exercise and check with a doctor or physiotherapist first. "
    "Never suggest extreme diets, crash calorie targets or training through pain."
)

# Flat on purpose: only strings and arrays of strings, so the existing validate_summary() can check it.
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "goal": {"type": "string"},
        "days": {"type": "array", "items": {"type": "string"}},   # e.g. "Mon: 3x10 squats, 3x8 push-ups"
        "tips": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["goal", "days", "tips"],
    "additionalProperties": False,
}

PROFILE_QUESTIONS = [
    ("goal", "Your goal (e.g. lose weight, build muscle, run 5 km)"),
    ("level", "Your level (beginner, intermediate, advanced)"),
    ("days", "How many days a week can you train"),
    ("equipment", "Equipment you have (e.g. none, dumbbells, full gym)"),
]

DEFAULT_LOG = Path(__file__).resolve().parent.parent / "coach_data" / "workouts.json"


class Coach(Assistant):
    """An Assistant with a coach persona, a profile and a /plan command."""

    def __init__(self, client, log_path=DEFAULT_LOG, **kw):
        super().__init__(client, system=COACH_SYSTEM, **kw)
        self.profile = {}
        self.log_path = Path(log_path)

    def set_profile(self, profile: dict):
        """Save the profile and put it in the system prompt, so every answer is tailored to it."""
        self.profile = dict(profile)
        lines = [f"- {key}: {value}" for key, value in self.profile.items() if value]
        self.system = COACH_SYSTEM
        if lines:
            self.system += "\n\nThe user's profile:\n" + "\n".join(lines)

    def plan(self, max_tokens: int = None) -> dict:
        """A one-week workout plan as a dict that matches PLAN_SCHEMA. Same steps as Assistant.summary()."""
        request = {"role": "user", "content": (
            "Make me a one-week workout plan that fits my profile and our conversation. "
            "One entry in 'days' per training day, like 'Mon: 3x10 squats, 3x8 push-ups'. "
            "Add 2 or 3 short safety or recovery tips."
        )}
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens or self.max_tokens,
                system=self.system,
                messages=self.history + [request],          # a copy: the plan request is not kept in history
                output_config={"format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
            )
        except anthropic.APIError as exc:
            raise AssistantError(describe_error(exc)) from exc

        if response.stop_reason == "max_tokens":
            raise AssistantError("the plan was cut off (max_tokens); try again with a larger limit")
        try:
            data = json.loads(text_of(response.content))
        except json.JSONDecodeError as exc:
            raise AssistantError(f"the plan was not valid JSON: {exc}") from exc
        problems = validate_summary(data, schema=PLAN_SCHEMA)
        if problems:
            raise AssistantError("the plan did not match the schema: " + "; ".join(problems))
        return data


def load_log(path) -> list:
    """Return the logged workouts. No file yet means no workouts."""
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def log_workout(text: str, path, today=None) -> dict:
    """Add one workout (date + what you did) to the log file and return the new entry."""
    entry = {"date": (today or date.today()).isoformat(), "workout": text}
    workouts = load_log(path) + [entry]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(workouts, indent=2), encoding="utf-8")
    return entry
