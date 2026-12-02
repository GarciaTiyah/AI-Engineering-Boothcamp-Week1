"""The FitCoach terminal loop. `handle` runs one line and is what the tests call; `main` wires it to a real client.

    python -m coach
"""
import json

import anthropic

from assistant.core import AssistantError, get_api_key
from .core import PROFILE_QUESTIONS, Coach, load_log, log_workout

HELP = """Commands:
  (just type)      ask your coach anything about training or food
  /profile         set your goal, level, training days and equipment
  /plan            get a one-week workout plan
  /log <workout>   save a workout, e.g. /log 3 km run + 20 push-ups
  /history         show your saved workouts
  /summary         the conversation as JSON
  /short <text>    ask with a tiny limit, to see the cut-off notice
  /help            this list
  /quit            leave"""

BANNER = "=" * 50 + "\n  FitCoach - your terminal fitness coach\n" + "=" * 50 + "\n" + HELP


def format_plan(plan: dict) -> str:
    """Turn the plan JSON into readable lines."""
    lines = [f"Goal: {plan['goal']}", ""]
    lines += [f"  {day}" for day in plan["days"]]
    lines += ["", "Tips:"] + [f"  - {tip}" for tip in plan["tips"]]
    return "\n".join(lines)


def handle(coach: Coach, line: str, out=print, ask_input=input) -> bool:
    """Run one line of input. Return False to stop, True to keep going. Never crashes on an AssistantError."""
    try:
        if line == "":
            return True
        if line == "/quit":
            return False
        if line == "/help":
            out(HELP)
        elif line == "/profile":
            answers = {key: ask_input(f"{question}: ").strip() for key, question in PROFILE_QUESTIONS}
            coach.set_profile(answers)
            out("[profile saved: your coach will use it from now on]")
        elif line == "/plan":
            out(format_plan(coach.plan()))
        elif line.startswith("/log"):
            text = line[len("/log"):].strip()
            if not text:
                out("[usage: /log <what you did>]")
            else:
                entry = log_workout(text, coach.log_path)
                out(f"[logged for {entry['date']}: {entry['workout']}]")
        elif line == "/history":
            workouts = load_log(coach.log_path)
            if not workouts:
                out("[no workouts logged yet: try /log 3 km run]")
            for w in workouts:
                out(f"{w['date']}  {w['workout']}")
        elif line == "/summary":
            out(json.dumps(coach.summary(), indent=2))
        elif line.startswith("/short"):
            coach.ask(line[len("/short"):].strip(), max_tokens=25)
        else:
            coach.ask(line)                       # the reply is streamed inside ask()
    except AssistantError as exc:
        out(f"[error: {exc}]")
    return True


def main():
    try:
        key = get_api_key()
    except AssistantError as exc:
        raise SystemExit(f"[error: {exc}]")
    coach = Coach(anthropic.Anthropic(api_key=key), write=lambda chunk: print(chunk, end="", flush=True))
    print(BANNER)
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not handle(coach, line):
            break
