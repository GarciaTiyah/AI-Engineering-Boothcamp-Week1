"""Week 1 progress update: AI Engineering Bootcamp (LLM Foundations).

Prints what I have done and finished this week: the lab (steps 1 to 6),
the quiz, and what is still open.

Run:
    python week1_progress.py            # readable report in the terminal
    python week1_progress.py --json     # the same data as JSON
    python week1_progress.py --open     # only the items still to do

Standard library only. No API key needed.
"""

import argparse
import json

# ---------------------------------------------------------------------------
# The data: one entry per lab step. Edit these lists as the week goes on.
# ---------------------------------------------------------------------------

LAB_STEPS = [
    {
        "step": 1,
        "name": "Setup",
        "status": "done",
        "did": "Activated the .venv, went into demos/ and ran pip install -r requirements.txt.",
        "learned": "Keep the API key in the environment, never in a file.",
    },
    {
        "step": 2,
        "name": "Run the chat",
        "status": "done",
        "did": "Ran stream_chat.py, chatted for several turns, then used /tokens and /summary.",
        "learned": "in= grew each turn (43 -> 147 -> 375 -> 577 -> 652) because the whole "
                   "history is resent on every call. /tokens showed 814 input tokens.",
    },
    {
        "step": 3,
        "name": "Break it on purpose",
        "status": "done",
        "did": "1) /short  2) commented out the line that saves the assistant reply  "
               "3) set max_tokens=5 in summary().",
        "learned": "/short stopped with stop_reason=max_tokens at out=25. Without the "
                   "assistant reply in history the model picked 583,214 then said 482,917; "
                   "after restoring it, 738,214 both times. max_tokens=5 cut the JSON and "
                   "/summary crashed with JSONDecodeError.",
    },
    {
        "step": 4,
        "name": "Change something",
        "status": "done",
        "did": "Changed the SYSTEM prompt to a friendly tutor for a first-year IT student "
               "(one real-life example, at most three sentences).",
        "learned": "Replies became simple analogies (concert wristband, taxi meter). "
                   "Dropping the bootcamp context made it guess 'login token' once.",
    },
    {
        "step": 5,
        "name": "Five-pass comparison",
        "status": "done",
        "did": "Ran prompting_examples.py: the same ticket through 5 prompts.",
        "learned": "Weak prompt gave long guessing bullets; goal + format gave two sentences; "
                   "examples gave a P1 label; the JSON schema gave valid JSON with all "
                   "required keys.",
    },
    {
        "step": 6,
        "name": "Prompt iteration against an eval set",
        "status": "done",
        "did": "Copied v3 to v5, made one change, added my own tickets T9 and T10, "
               "ran prompt_lab.py --versions v3,v5.",
        "learned": "v3 scored 8/10 (80%), v5 scored 9/10 (90%). v5 fixed T6; the injection "
                   "ticket T10 passed in both; T9 was wrong in both. 10 cases is small and noisy.",
    },
]

QUIZ = {
    "status": "done",
    "questions": 10,
    "topics": [
        "History bug (forgetting) and the fix",
        "Cut-off replies: check stop_reason first",
        "Which API errors to retry (429, 5xx, timeouts) and which not (400, 401/403, 404)",
        "Why long documents cost more per question",
        "The parts of a good prompt",
        "System prompt vs user message",
        "JSON schema vs regex, and what a schema does not guarantee",
        "Tokens per 2,000 characters (about 500)",
        "Untrusted input inside tags, and why it is not full protection",
        "Testing a prompt change on an eval set before shipping",
    ],
}

# Everything else the week asks for. status: "done", "next" or "todo".
OTHER_ITEMS = [
    {"item": "Lab notes (PDF with screenshots)", "status": "done"},
    {"item": "Week 1 quiz", "status": "done"},
    {"item": "Weekly build: streaming CLI assistant with 3 tests (week1/assistant)", "status": "next"},
    {"item": "Update the Week 0 role map", "status": "todo"},
    {"item": "Shortlist two capstone ideas for Week 2", "status": "todo"},
    {"item": "Post one question in the Discord channel", "status": "todo"},
]

KEY_TAKEAWAYS = [
    "The model remembers nothing: my app must resend the full history every turn.",
    "Cost and limits are counted in tokens, and input tokens grow with the history.",
    "Always check stop_reason before trusting a reply (max_tokens = cut off).",
    "Prompts are code: change one thing, measure it on an eval set, keep it only if it improves.",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MARKS = {"done": "[x]", "next": "[>]", "todo": "[ ]"}


def all_items():
    """Every trackable item as (name, status), lab steps first."""
    items = [(f"Lab step {s['step']}: {s['name']}", s["status"]) for s in LAB_STEPS]
    items += [(o["item"], o["status"]) for o in OTHER_ITEMS]
    return items


def progress():
    """Return (done, total) across all items."""
    items = all_items()
    done = sum(1 for _, status in items if status == "done")
    return done, len(items)


def print_report():
    done, total = progress()
    percent = round(100 * done / total)
    bar = "#" * (percent // 5) + "-" * (20 - percent // 5)

    print("=" * 70)
    print("  AI Engineering Bootcamp - Week 1: LLM Foundations")
    print("  Progress update")
    print("=" * 70)
    print(f"  Overall: [{bar}] {done}/{total} items ({percent}%)\n")

    print("LAB: Your first API app")
    print("-" * 70)
    for s in LAB_STEPS:
        print(f"{MARKS[s['status']]} Step {s['step']}: {s['name']}")
        print(f"    Did:     {s['did']}")
        print(f"    Learned: {s['learned']}\n")

    print(f"QUIZ: {MARKS[QUIZ['status']]} {QUIZ['questions']} questions answered")
    print("-" * 70)
    for topic in QUIZ["topics"]:
        print(f"    - {topic}")
    print()

    print("CHECKLIST")
    print("-" * 70)
    for o in OTHER_ITEMS:
        print(f"{MARKS[o['status']]} {o['item']}")
    print("    ([x] done   [>] next   [ ] to do)\n")

    print("KEY TAKEAWAYS")
    print("-" * 70)
    for t in KEY_TAKEAWAYS:
        print(f"    * {t}")
    print("=" * 70)


def print_open():
    open_items = [(name, status) for name, status in all_items() if status != "done"]
    if not open_items:
        print("Everything is done for Week 1.")
        return
    print("Still open for Week 1:")
    for name, status in open_items:
        print(f"{MARKS[status]} {name}")


def main():
    parser = argparse.ArgumentParser(description="Week 1 bootcamp progress update.")
    parser.add_argument("--json", action="store_true", help="print the data as JSON")
    parser.add_argument("--open", action="store_true", help="print only the open items")
    args = parser.parse_args()

    if args.json:
        done, total = progress()
        data = {
            "week": 1,
            "title": "LLM Foundations",
            "progress": {"done": done, "total": total},
            "lab": LAB_STEPS,
            "quiz": QUIZ,
            "checklist": OTHER_ITEMS,
            "takeaways": KEY_TAKEAWAYS,
        }
        print(json.dumps(data, indent=2))
    elif args.open:
        print_open()
    else:
        print_report()


if __name__ == "__main__":
    main()
