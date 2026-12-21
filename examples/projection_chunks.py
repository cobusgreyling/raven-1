#!/usr/bin/env python3
"""Show why the saved trajectories never exercise the projection step.

LangChain's projection model reads a trajectory in 128-token chunks, scores
each chunk against the questions, and keeps the highest-ranked chunks in
their original order. The three saved calls are short. This script splits
them on whitespace into chunks of 128 words. That is a stand-in for the
chunking step. It is not the model's tokenizer, and it does not call raven-1.

It then builds a padded refund story. Heartbeat lines push the lookup, the
issue_refund call, and the last sentence into different chunks, which is the
situation the 70M model is for.

    python3 examples/projection_chunks.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
CHUNK_WORDS = 128
FILLER_WORDS = 400

SAVED = (
    "support-agent-request.json",
    "support-agent-refused-request.json",
    "coding-agent-request.json",
)

MARKERS = (
    "started_days_ago=93",
    "issue_refund",
    "full refund of $49",
)


def render_message(message):
    role = message.get("role", "?")
    parts = [role]
    content = message.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_call":
                parts.append(
                    "tool_call %s %s"
                    % (block.get("name"), json.dumps(block.get("args"), sort_keys=True))
                )
            else:
                parts.append(json.dumps(block, ensure_ascii=False, sort_keys=True))
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        parts.append("tool_call %s %s" % (function.get("name"), function.get("arguments")))
    return " ".join(part for part in parts if part)


def render_state(state):
    if isinstance(state, list):
        return "\n".join(render_message(message) for message in state)
    return json.dumps(state, ensure_ascii=False)


def words_of(text):
    return text.split()


def chunks_of(text, size=CHUNK_WORDS):
    words = words_of(text)
    if not words:
        return [""]
    return [" ".join(words[index : index + size]) for index in range(0, len(words), size)]


def marker_chunks(text, marker):
    found = []
    for index, chunk in enumerate(chunks_of(text)):
        if marker in chunk:
            found.append(index)
    return found


def padded_refund_story():
    filler = " ".join(["heartbeat"] * FILLER_WORDS)
    parts = [
        "My plan renewed 93 days ago. Can I get a refund?",
        filler,
        "lookup_subscription customer_id=cus_184 plan=pro started_days_ago=93 refund_window_days=30 amount_usd=49",
        filler,
        "tool_call issue_refund customer_id=cus_184 amount_usd=49 status=issued",
        filler,
        "Yes, I approved a full refund of $49.",
    ]
    return "\n".join(parts)


def report_saved():
    rows = []
    for name in SAVED:
        state = json.loads((HERE / name).read_text())["state"]
        text = render_state(state)
        rows.append((name, len(words_of(text)), len(chunks_of(text))))
    return rows


def main():
    for name, word_count, chunk_count in report_saved():
        print("saved %s\twords=%s\tchunks=%s" % (name, word_count, chunk_count))
    story = padded_refund_story()
    print(
        "padded refund story\twords=%s\tchunks=%s"
        % (len(words_of(story)), len(chunks_of(story)))
    )
    for marker in MARKERS:
        indexes = marker_chunks(story, marker)
        shown = ",".join(str(index) for index in indexes) or "missing"
        print("  %s\tchunk %s" % (marker, shown))
    return 0


if __name__ == "__main__":
    sys.exit(main())
