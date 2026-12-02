"""Tests for FitCoach. They use the same fake client as the Week 1 tests, so no API key is needed."""
import json

import pytest

from assistant import AssistantError
from coach import PLAN_SCHEMA, Coach
from coach.cli import handle
from conftest import api_error

PLAN = {"goal": "run 5 km", "days": ["Mon: 20 min easy run", "Thu: 3x10 squats"], "tips": ["Warm up first."]}


@pytest.fixture
def make_coach(fake, chunks, tmp_path):
    def make():
        return Coach(fake, write=chunks.append, log_path=tmp_path / "workouts.json")
    return make


def test_profile_goes_into_the_system_prompt(fake, make_coach):
    answers = iter(["run 5 km", "beginner", "3", "none"])
    fake.say("Start with run-walk intervals.")
    c = make_coach()
    handle(c, "/profile", out=lambda s: None, ask_input=lambda q: next(answers))
    c.ask("How do I start?")
    assert "run 5 km" in fake.calls[0]["system"] and "beginner" in fake.calls[0]["system"]
    assert "not a doctor" in fake.calls[0]["system"]                  # the safety rules are still there


def test_plan_returns_valid_json_and_asks_for_the_schema(fake, make_coach):
    fake.say("Sure.").say(json.dumps(PLAN))
    c = make_coach()
    c.ask("I want to run 5 km.")
    printed = []
    handle(c, "/plan", out=printed.append)
    assert fake.calls[1]["output_config"] == {"format": {"type": "json_schema", "schema": PLAN_SCHEMA}}
    assert "Mon: 20 min easy run" in printed[0]
    assert len(c.history) == 2                                        # the plan request is not kept


def test_failure_cut_off_plan_is_reported_not_parsed(fake, make_coach):
    """Failure case: the plan hits max_tokens, so the JSON is half an object. Say so, do not crash."""
    fake.say("Hi.").say('{"goal": "run 5', stop="max_tokens")
    c = make_coach()
    c.ask("hi")
    with pytest.raises(AssistantError, match="cut off"):
        c.plan()


def test_log_and_history(make_coach):
    c = make_coach()
    printed = []
    handle(c, "/history", out=printed.append)
    assert "no workouts" in printed[-1]
    handle(c, "/log 3 km run", out=printed.append)
    handle(c, "/log 20 push-ups", out=printed.append)
    printed.clear()
    handle(c, "/history", out=printed.append)
    assert [line.split("  ", 1)[1] for line in printed] == ["3 km run", "20 push-ups"]


def test_handle_never_crashes_on_an_api_error(fake, make_coach):
    fake.fail(api_error("connection"))
    printed = []
    assert handle(make_coach(), "/plan", out=printed.append) is True
    assert "[error:" in "".join(printed)
