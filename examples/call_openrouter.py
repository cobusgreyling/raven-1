#!/usr/bin/env python3
"""Call LangChain raven-1, or read a saved response.

Send a request:

    export OPENROUTER_API_KEY=...
    python3 examples/call_openrouter.py examples/support-agent-request.json

Read a saved response and follow each evidence source back into the request.
This path does not use an API key:

    python3 examples/call_openrouter.py --saved \\
        examples/support-agent-response.json \\
        examples/support-agent-request.json

The key is read from the environment. It is not stored in this repository.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://openrouter.ai/api/v1/decisions"
HERE = Path(__file__).parent


def shorten(value):
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    if len(text) > 140:
        return text[:137] + "..."
    return text


def resolve(state, source):
    if "message" in source:
        node = state[source["message"]]
        path = source.get("path") or []
    else:
        node = state
        path = source.get("path") or []
    for part in path:
        if isinstance(node, list):
            node = node[int(part)]
        elif isinstance(node, dict):
            node = node[part]
        else:
            raise KeyError(part)
    return node


def source_label(source):
    if "message" in source:
        bits = ["message %s" % source["message"]]
        bits.extend(str(part) for part in source.get("path") or [])
        return " ".join(bits)
    return " ".join(str(part) for part in source.get("path") or [])


def show(payload, state):
    answers = payload.get("answers") or {}
    for name, answer in answers.items():
        kind = answer.get("type")
        if kind == "noul":
            value = answer.get("noul")
        elif kind == "choice":
            value = answer.get("choice")
        elif kind == "score":
            value = answer.get("score")
        else:
            value = ""
        print("%s\t%s\t%s" % (name, kind, value))
        evidence = answer.get("evidence") or []
        if not evidence:
            continue
        text = evidence[0].get("text") or ""
        if text:
            print("  evidence: %s" % shorten(text))
        if state is None:
            continue
        for source in evidence[0].get("sources") or []:
            try:
                found = resolve(state, source)
            except (KeyError, IndexError, TypeError, ValueError):
                found = None
            if found is None:
                print("  %s" % source_label(source))
            else:
                print("  %s = %s" % (source_label(source), shorten(found)))


def load_json(path):
    return json.loads(Path(path).read_text())


def send(body):
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        sys.exit("Set OPENROUTER_API_KEY. This repo does not contain a key.")
    if body.get("model") != "langchain/raven-1":
        sys.exit("Refusing to send: model is not langchain/raven-1.")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 10:
        sys.exit("Refusing to send: a direct call takes 1 to 10 questions.")
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        sys.exit("OpenRouter returned HTTP %s\n%s" % (error.code, detail))


def main(argv):
    if argv and argv[0] == "--saved":
        if len(argv) not in (2, 3):
            sys.exit("Usage: call_openrouter.py --saved RESPONSE.json [REQUEST.json]")
        payload = load_json(argv[1])
        state = load_json(argv[2]).get("state") if len(argv) == 3 else None
        show(payload, state)
        return

    request_path = argv[0] if argv else str(HERE / "support-agent-request.json")
    body = load_json(request_path)
    show(send(body), body.get("state"))


if __name__ == "__main__":
    main(sys.argv[1:])
