#!/usr/bin/env python3
"""Call LangChain raven-1, or read a saved response.

Send a request:

    export OPENROUTER_API_KEY=...
    python3 examples/call_openrouter.py examples/support-agent-request.json

Read a saved response and follow each evidence source back into the request.
This path does not use an API key:

    python3 examples/call_openrouter.py --saved \
        examples/support-agent-response.json \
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


def step(node, part):
    if isinstance(node, list):
        return node[int(part)]
    if isinstance(node, dict):
        return node[part]
    raise KeyError(part)


def resolve(state, source):
    """Follow one evidence source into the trajectory that was sent.

    OpenRouter `sources` on a LangSmith trajectory use `message` plus a `path`
    that starts at that message. `native_sources` use `message` and `block`.
    `block` null means the message content is a string. A path on a native
    source is relative to that block, not to the message. OpenAI Chat
    Completions sources have no `message` field. Their `path` starts at the
    message index in `state`.
    """
    path = list(source.get("path") or [])
    if "message" in source:
        node = state[int(source["message"])]
        if "block" in source:
            content = node["content"] if isinstance(node, dict) else node
            block = source["block"]
            node = content if block is None else content[int(block)]
        for part in path:
            node = step(node, part)
        return node
    node = state
    for part in path:
        node = step(node, part)
    return node


def cited(value, source):
    """Return the start:end slice when it fits inside a string field.

    Offsets count characters in the field the path landed on. They are not
    offsets into the evidence text. A non-string field has no slice.
    """
    if not isinstance(value, str):
        return None
    if "start" not in source and "end" not in source:
        return value
    start = source.get("start")
    end = source.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if start < 0 or end < start or end > len(value):
        return None
    return value[start:end]


def source_label(source, sliced=False):
    bits = []
    if "message" in source:
        bits.append("message %s" % source["message"])
    if "block" in source:
        block = source["block"]
        bits.append("block %s" % ("string" if block is None else block))
    bits.extend(str(part) for part in source.get("path") or [])
    start = source.get("start")
    end = source.get("end")
    if sliced and isinstance(start, int) and isinstance(end, int):
        bits.append("[%s:%s]" % (start, end))
    return " ".join(bits)


def answer_value(answer):
    kind = answer.get("type")
    if kind == "noul":
        return answer.get("noul")
    if kind == "choice":
        return answer.get("choice")
    if kind == "score":
        return answer.get("score")
    return ""


def answer_extra(answer):
    extra = []
    kind = answer.get("type")
    if kind == "choice":
        chosen = answer.get("choice")
        probability = (answer.get("probabilities") or {}).get(chosen)
        if probability is not None:
            extra.append("p=%s" % probability)
        if "confidence" in answer:
            extra.append("confidence=%s" % answer["confidence"])
    elif kind == "score" and "confidence" in answer:
        extra.append("confidence=%s" % answer["confidence"])
    return extra


def unresolved(source):
    return source_label(source) + " (not in state)"


def show(payload, state):
    answers = payload.get("answers") or {}
    for name, answer in answers.items():
        extra = answer_extra(answer)
        line = "%s\t%s\t%s" % (name, answer.get("type"), answer_value(answer))
        if extra:
            line += "\t" + "\t".join(extra)
        print(line)
        evidence = answer.get("evidence") or []
        for index, span in enumerate(evidence, 1):
            text = span.get("text") or ""
            score = span.get("score")
            score_bit = "" if score is None else " score %s" % score
            if text:
                print("  evidence %s/%s%s: %s" % (index, len(evidence), score_bit, shorten(text)))
            if state is None:
                continue
            for kind in ("sources", "native_sources"):
                for source in span.get(kind) or []:
                    prefix = "source" if kind == "sources" else "native"
                    try:
                        found = resolve(state, source)
                    except (KeyError, IndexError, TypeError, ValueError):
                        print("  %s %s" % (prefix, unresolved(source)))
                        continue
                    quote = cited(found, source)
                    sliced = isinstance(quote, str)
                    if quote is None and isinstance(found, str) and (
                        "start" in source or "end" in source
                    ):
                        print("  %s %s (slice does not fit)" % (prefix, source_label(source)))
                        continue
                    shown = found if quote is None else quote
                    print("  %s %s = %s" % (prefix, source_label(source, sliced), shorten(shown)))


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
