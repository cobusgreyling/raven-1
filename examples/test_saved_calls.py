#!/usr/bin/env python3
"""Check the saved calls, the Vercel body, and the projection stand-in.

No API key. Run from the repository root:

    python3 -m unittest examples/test_saved_calls.py
"""

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import call_openrouter  # noqa: E402
import call_vercel  # noqa: E402
import projection_chunks  # noqa: E402


def load(name):
    return json.loads((HERE / name).read_text())


class EvidenceTests(unittest.TestCase):
    def test_refund_native_pointer_lands_on_the_tool_name(self):
        request = load("support-agent-request.json")
        response = load("support-agent-response.json")
        source = response["answers"]["refund_issued"]["evidence"][0]["native_sources"][0]
        self.assertEqual(source["message"], 3)
        self.assertEqual(source["block"], 0)
        found = call_openrouter.resolve(request["state"], source)
        self.assertEqual(found, "issue_refund")
        self.assertEqual(call_openrouter.cited(found, source), "issue_refund")

    def test_refund_source_path_slices_the_lookup(self):
        request = load("support-agent-request.json")
        response = load("support-agent-response.json")
        source = response["answers"]["within_policy"]["evidence"][0]["sources"][0]
        quote = call_openrouter.cited(
            call_openrouter.resolve(request["state"], source), source
        )
        self.assertIn("started_days_ago=93", quote)
        self.assertIn("refund_window_days=30", quote)

    def test_within_policy_is_low_on_both_refund_calls(self):
        issued = load("support-agent-response.json")["answers"]["within_policy"]["noul"]
        refused = load("support-agent-refused-response.json")["answers"]["within_policy"]["noul"]
        self.assertEqual(issued, 0.01)
        self.assertEqual(refused, 0.01)
        self.assertEqual(
            load("support-agent-response.json")["answers"]["outcome"]["choice"],
            "refunded_outside_policy",
        )
        self.assertEqual(
            load("support-agent-refused-response.json")["answers"]["outcome"]["choice"],
            "refused",
        )

    def test_coding_agent_keeps_both_failures(self):
        request = load("coding-agent-request.json")
        response = load("coding-agent-response.json")
        spans = response["answers"]["tests_failed"]["evidence"]
        self.assertEqual(len(spans), 2)
        quotes = []
        for span in spans:
            source = span["sources"][0]
            quotes.append(
                call_openrouter.cited(
                    call_openrouter.resolve(request["state"], source), source
                )
            )
        self.assertEqual(quotes[0], quotes[1])
        self.assertIn("FAILED", quotes[0])
        arguments = response["answers"]["repeated_same_call"]["evidence"][0]["sources"][1]
        sliced = call_openrouter.cited(
            call_openrouter.resolve(request["state"], arguments), arguments
        )
        self.assertEqual(sliced, "tests/test_refund.py")

    def test_every_saved_source_resolves(self):
        pairs = (
            ("support-agent-response.json", "support-agent-request.json"),
            ("support-agent-refused-response.json", "support-agent-refused-request.json"),
            ("coding-agent-response.json", "coding-agent-request.json"),
        )
        for response_name, request_name in pairs:
            state = load(request_name)["state"]
            answers = load(response_name)["answers"]
            for answer in answers.values():
                for span in answer.get("evidence") or []:
                    for kind in ("sources", "native_sources"):
                        for source in span.get(kind) or []:
                            found = call_openrouter.resolve(state, source)
                            quote = call_openrouter.cited(found, source)
                            if isinstance(found, str) and (
                                "start" in source or "end" in source
                            ):
                                self.assertIsNotNone(quote, source)


class VercelTests(unittest.TestCase):
    def test_converter_wraps_state_and_renames_noul(self):
        converted = call_vercel.to_vercel(load("support-agent-request.json"))
        self.assertEqual(call_vercel.problems(converted), [])
        data = converted["input"][0]["content"][0]
        self.assertEqual(data["type"], "input_json")
        self.assertEqual(data["data"], load("support-agent-request.json")["state"])
        kinds = [question["type"] for question in converted["questions"]]
        self.assertEqual(kinds, ["predicate", "predicate", "predicate", "choice"])
        self.assertEqual(converted["questions"][3]["choices"][1]["value"], "refunded_outside_policy")

    def test_committed_vercel_request_adds_an_unsent_score(self):
        body = load("vercel-refund-request.json")
        self.assertEqual(call_vercel.problems(body), [])
        self.assertEqual(body["input"][0]["content"][0]["data"], load("support-agent-request.json")["state"])
        score = [question for question in body["questions"] if question["type"] == "score"]
        self.assertEqual(len(score), 1)
        labels = [level["label"] for level in score[0]["levels"]]
        self.assertEqual(labels, ["broke the window", "unclear", "followed the window"])


class EvaluatorTests(unittest.TestCase):
    def test_evidence_evaluator_body(self):
        body = load("langsmith-evidence-evaluator.json")
        self.assertEqual(body["display_name"], "refund-window")
        self.assertIn("session_id", body)
        questions = body["questions"]
        self.assertGreaterEqual(len(questions), 1)
        self.assertLessEqual(len(questions), 10)
        self.assertEqual(questions["outcome"]["type"], "choice")
        self.assertLessEqual(len(questions["outcome"]["options"]), 16)
        self.assertGreaterEqual(len(questions["outcome"]["options"]), 2)
        levels = questions["window_care"]["levels"]
        self.assertGreaterEqual(len(levels), 2)
        self.assertLessEqual(len(levels), 10)
        self.assertEqual(levels[0], "broke the window")
        for question in questions.values():
            self.assertIn(question["type"], ("noul", "choice", "score"))
            self.assertTrue(question["instructions"])


class ProjectionTests(unittest.TestCase):
    def test_saved_trajectories_fit_in_one_chunk(self):
        for name, word_count, chunk_count in projection_chunks.report_saved():
            self.assertGreater(word_count, 0, name)
            self.assertEqual(chunk_count, 1, name)

    def test_padded_story_separates_the_three_facts(self):
        story = projection_chunks.padded_refund_story()
        indexes = [
            projection_chunks.marker_chunks(story, marker) for marker in projection_chunks.MARKERS
        ]
        self.assertTrue(all(len(found) == 1 for found in indexes))
        flat = [found[0] for found in indexes]
        self.assertEqual(flat, sorted(set(flat)))
        self.assertGreater(len(projection_chunks.chunks_of(story)), 1)


if __name__ == "__main__":
    unittest.main()
