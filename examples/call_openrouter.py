#!/usr/bin/env python3
"""Send the refund-agent trajectory to LangChain raven-1 on OpenRouter.

The request body is examples/support-agent-request.json. A saved response
from 19 December 2026 is examples/support-agent-response.json.

Set OPENROUTER_API_KEY in the environment. This script does not read a key
from the repo, and it does not print the key.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://openrouter.ai/api/v1/decisions"
REQUEST_PATH = Path(__file__).with_name("support-agent-request.json")


def main():
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        sys.exit("Set OPENROUTER_API_KEY. This repo does not contain a key.")

    body = json.loads(REQUEST_PATH.read_text())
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
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        sys.exit("OpenRouter returned HTTP %s\n%s" % (error.code, detail))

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


if __name__ == "__main__":
    main()
