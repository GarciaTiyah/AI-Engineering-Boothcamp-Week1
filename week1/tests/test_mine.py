"""My own three tests for the Week 1 build. They use the fake client from conftest.py, so no API key is needed."""
import pytest

from assistant import AssistantError, text_of
from assistant.cli import handle
from conftest import api_error


def test_turn_three_history_matches_my_lab(fake, make_assistant):
    """What is in the history on turn three? Both sides of turns 1 and 2, then the new question.

    This is the bug I caused in the lab (Step 3): without the assistant reply in the history,
    the model could not see the number it picked. Here the reply must be sent back on the next turn.
    """
    fake.say("I picked 738,214.").say("You picked nothing, I did.").say("I picked 738,214.")
    a = make_assistant()
    a.ask("Pick a random six-digit number.")
    a.ask("Did I pick a number?")
    a.ask("Which number did you pick?")

    sent = fake.calls[2]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert "738,214" in text_of(sent[1]["content"])          # the model's own first answer is sent back


def test_failure_cut_off_reply_then_chat_continues(fake, make_assistant, chunks):
    """Failure case: /short cuts the reply off. The app must say so, and the next turn must still work."""
    fake.say("A context window is", stop="max_tokens").say("It is everything the model can see at once.")
    a = make_assistant()

    assert handle(a, "/short What is a context window?", out=lambda s: None) is True
    assert "cut off" in "".join(chunks)

    reply = a.ask("Say it again, fully.")
    assert reply.truncated is False
    assert len(a.history) == 4                               # the cut-off turn is still part of the history


def test_failure_rate_limit_keeps_history_clean_and_next_turn_works(fake, make_assistant):
    """Failure case: the API rate-limits one turn. The user sees one clean line and nothing is lost."""
    fake.say("Hello!").fail(api_error("rate_limit")).say("Back again.")
    a = make_assistant()
    a.ask("hi")

    printed = []
    assert handle(a, "are you there?", out=printed.append) is True
    assert "[error:" in "".join(printed) and "rate limit" in "".join(printed).lower()
    assert len(a.history) == 2                               # the failed question was taken back out

    a.ask("are you there now?")
    assert len(a.history) == 4
