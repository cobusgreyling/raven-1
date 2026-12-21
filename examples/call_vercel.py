#!/usr/bin/env python3
"""Build or send a Vercel AI Gateway Decisions request for raven-1.

Vercel does not use the OpenRouter body. The trajectory goes in one
input_json part. A yes/no question is type predicate. A choice question
lists choices. A score question lists levels, lowest first.

Turn an OpenRouter request into that shape and print it. This does not
send anything:

    python3 examples/call_vercel.py --from-openrouter \
        examples/support-agent-request.json

Check a Vercel body without sending it:

    python3 examples/call_vercel.py --dry-run examples/vercel-refund-request.json

Send one. The key is read from the environment. It is not in this repository.

    export AI_GATEWAY_API_KEY=...
    python3 examples/call_vercel.py examples/vercel-refund-request.json

examples/vercel-refund-request.json has not been sent. It adds a score
question. The three saved OpenRouter calls never asked one, and this
repository has no saved score answer.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://ai-gateway.vercel.sh/v1/decisions"
HERE = Path(__file__).parent


def levels_from_criteria(criteria):
    levels = []
    for item in criteria:
        if isinstance(item, str):
            levels.append({"label": item})
        elif isinstance(item, dict) and item.get("label"):
            levels.append(item)
        else:
            raise ValueError("A score criteria entry needs a label.")
    return levels


def to_vercel(body):
    """Map an OpenRouter direct call onto the Vercel Decisions body.

    noul becomes predicate. A criteria object becomes choices. A criteria
    list becomes levels. The trajectory is copied into input_json.data.
    """
    questions_in = body.get("questions")
    if not isinstance(questions_in, dict):
        raise ValueError("OpenRouter questions must be an object.")
    questions = []
    for name, question in questions_in.items():
        kind = question.get("type")
        item = {
            "type": kind,
            "name": name,
            "instructions": question.get("instructions") or "",
        }
        criteria = question.get("criteria")
        if kind == "noul":
            item["type"] = "predicate"
        elif kind == "choice":
            if not isinstance(criteria, dict) or not criteria:
                raise ValueError("A choice question needs a criteria object.")
            item["choices"] = [
                {"value": key, "description": text} for key, text in criteria.items()
            ]
        elif kind == "score":
            if not isinstance(criteria, list):
                raise ValueError("A score question needs criteria as a list, lowest first.")
            item["levels"] = levels_from_criteria(criteria)
        else:
            raise ValueError("Unknown question type %r." % kind)
        questions.append(item)
    if "state" not in body:
        raise ValueError("OpenRouter body has no state.")
    return {
        "model": "langchain/raven-1",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_json", "data": body["state"]},
                ],
            }
        ],
        "questions": questions,
    }


def problems(body):
    found = []
    if body.get("model") != "langchain/raven-1":
        found.append("model is not langchain/raven-1")
    inputs = body.get("input")
    if not isinstance(inputs, list) or not inputs:
        found.append("input must be a non-empty list")
    else:
        content = ((inputs[0] or {}).get("content")) or []
        parts = [part for part in content if isinstance(part, dict) and part.get("type") == "input_json"]
        if len(parts) != 1 or "data" not in parts[0]:
            found.append("the first message needs one input_json part with data")
    questions = body.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= 10:
        found.append("a Vercel call takes 1 to 10 questions")
        return found
    for question in questions:
        kind = question.get("type")
        if not question.get("name") or not question.get("instructions"):
            found.append("each question needs a name and instructions")
        if kind == "predicate":
            continue
        if kind == "choice":
            choices = question.get("choices") or []
            if not 2 <= len(choices) <= 16:
                found.append("%s needs 2 to 16 choices" % question.get("name"))
        elif kind == "score":
            levels = question.get("levels") or []
            if not 2 <= len(levels) <= 16:
                found.append("%s needs 2 to 16 levels, lowest first" % question.get("name"))
        else:
            found.append("unknown question type %r" % kind)
    return found


def load_json(path):
    return json.loads(Path(path).read_text())


def send(body):
    key = os.environ.get("AI_GATEWAY_API_KEY", "").strip()
    if not key:
        sys.exit("Set AI_GATEWAY_API_KEY. This repo does not contain a key.")
    found = problems(body)
    if found:
        sys.exit("Refusing to send:\n" + "\n".join(found))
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
        sys.exit("Vercel AI Gateway returned HTTP %s\n%s" % (error.code, detail))


def main(argv):
    if argv and argv[0] == "--from-openrouter":
        if len(argv) != 2:
            sys.exit("Usage: call_vercel.py --from-openrouter REQUEST.json")
        try:
            converted = to_vercel(load_json(argv[1]))
        except ValueError as error:
            sys.exit(str(error))
        json.dump(converted, sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
        return
    if argv and argv[0] == "--dry-run":
        if len(argv) != 2:
            sys.exit("Usage: call_vercel.py --dry-run REQUEST.json")
        body = load_json(argv[1])
        found = problems(body)
        if found:
            sys.exit("\n".join(found))
        print("dry-run ok: %s questions, model %s" % (len(body["questions"]), body["model"]))
        return

    request_path = argv[0] if argv else str(HERE / "vercel-refund-request.json")
    body = load_json(request_path)
    print(json.dumps(send(body), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
