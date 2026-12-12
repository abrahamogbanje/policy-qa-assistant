import json
import os
import time
import unittest
from unittest import mock

import requests

from app import llm, qa
from app.ingest import Chunk
from app.validate import REFUSAL_TEXT, InvalidOutput, normalize, validate

HOTEL = Chunk("04_business_travel_policy", "Business Travel Policy", "4", "Accommodation",
              "- Domestic hotels: maximum **NGN 80,000 per night**.\n- International hotels: maximum **USD 180 per night**.")
CHUNKS = [HOTEL]
GOOD = {"answered": True, "answer": "Yes, within NGN 80,000.",
        "citations": [{"doc_id": "04_business_travel_policy", "section": "4",
                       "quote": "Domestic hotels: maximum **NGN 80,000 per night**."}]}


def reply(**over):
    d = json.loads(json.dumps(GOOD))
    d.update(over)
    return json.dumps(d)


def bad_quote():
    d = json.loads(json.dumps(GOOD))
    d["citations"][0]["quote"] = "Domestic hotels: maximum NGN 90,000 per night."
    return json.dumps(d)


class ValidateTests(unittest.TestCase):
    def test_valid_answer(self):
        self.assertTrue(validate(reply(), CHUNKS)["answered"])

    def test_markdown_and_whitespace_ignored(self):
        q = "Domestic   hotels: maximum NGN 80,000 per night."
        d = json.loads(reply()); d["citations"][0]["quote"] = q
        self.assertTrue(validate(json.dumps(d), CHUNKS)["answered"])

    def test_fenced_json_accepted(self):
        self.assertTrue(validate("```json\n" + reply() + "\n```", CHUNKS)["answered"])

    def test_altered_quote_rejected(self):
        with self.assertRaises(InvalidOutput):
            validate(bad_quote(), CHUNKS)

    def test_wrong_section_or_unknown_doc_rejected(self):
        for field, value in (("section", "3"), ("doc_id", "99_fake")):
            d = json.loads(reply()); d["citations"][0][field] = value
            with self.assertRaises(InvalidOutput):
                validate(json.dumps(d), CHUNKS)

    def test_answered_without_citations_rejected(self):
        with self.assertRaises(InvalidOutput):
            validate(reply(citations=[]), CHUNKS)

    def test_malformed_replies_rejected(self):
        for raw in ("", "sorry", "{not json", "[1,2]", '{"answered": "yes"}'):
            with self.assertRaises(InvalidOutput):
                validate(raw, CHUNKS)

    def test_refusal_is_forced_to_fixed_text_without_citations(self):
        r = validate('{"answered": false, "answer": "maybe 5%", "citations": [{"x": 1}]}', CHUNKS)
        self.assertEqual(r, {"answered": False, "answer": REFUSAL_TEXT, "citations": []})

    def test_normalize(self):
        self.assertEqual(normalize("- a  **b**\n- c"), "a b c")


class FakeRetriever:
    def __init__(self, score):
        self.score = score

    def search(self, q, k):
        return [(HOTEL, self.score)]


class PipelineTests(unittest.TestCase):
    def test_answers_and_echoes_question(self):
        a = qa.Assistant(FakeRetriever(0.9), lambda m, d: reply()).ask("hotel?")
        self.assertTrue(a["answered"])
        self.assertEqual(a["question"], "hotel?")

    def test_low_score_refuses_without_calling_the_model(self):
        called = []
        a = qa.Assistant(FakeRetriever(0.05), lambda m, d: called.append(1) or reply()).ask("dog?")
        self.assertFalse(a["answered"])
        self.assertEqual(a["citations"], [])
        self.assertFalse(called)

    def test_one_retry_recovers_from_a_fabricated_quote(self):
        replies = iter([bad_quote(), reply()])
        seen = []
        def fake(messages, deadline):
            seen.append(messages)
            return next(replies)
        a = qa.Assistant(FakeRetriever(0.9), fake).ask("hotel?")
        self.assertTrue(a["answered"])
        self.assertEqual(len(seen), 2)
        self.assertIn("invalid", seen[1][-1]["content"])

    def test_two_invalid_replies_raise_after_exactly_two_calls(self):
        calls = []
        with self.assertRaises(InvalidOutput):
            qa.Assistant(FakeRetriever(0.9), lambda m, d: calls.append(1) or "nonsense").ask("x")
        self.assertEqual(len(calls), 2)


def resp(code, body=None, headers=None):
    r = mock.Mock()
    r.ok, r.status_code, r.text = code < 400, code, "err"
    r.headers = headers or {}
    r.json.return_value = body or {}
    return r


OK = {"choices": [{"message": {"content": "hi"}}]}


class LLMTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {"CHAT_MODEL": "m", "NVIDIA_API_KEY": "k"})
        p.start(); self.addCleanup(p.stop)
        self.deadline = time.monotonic() + 40

    def test_429_is_retried_and_retry_after_is_honoured(self):
        with mock.patch("app.llm.time.sleep") as sl, mock.patch(
                "app.llm.requests.post", side_effect=[resp(429, headers={"Retry-After": "3"}), resp(200, OK)]):
            self.assertEqual(llm.chat([], self.deadline), "hi")
            self.assertEqual(sl.call_args[0][0], 3.0)

    def test_5xx_gives_up_after_max_attempts(self):
        with mock.patch("app.llm.time.sleep"), mock.patch(
                "app.llm.requests.post", side_effect=[resp(503)] * llm.MAX_ATTEMPTS) as p:
            with self.assertRaises(llm.LLMError):
                llm.chat([], self.deadline)
            self.assertEqual(p.call_count, llm.MAX_ATTEMPTS)

    def test_404_and_401_are_never_retried(self):
        for code in (401, 404):
            with mock.patch("app.llm.requests.post", side_effect=[resp(code)]) as p:
                with self.assertRaises(llm.LLMError):
                    llm.chat([], self.deadline)
                self.assertEqual(p.call_count, 1)

    def test_timeout_is_retried(self):
        with mock.patch("app.llm.time.sleep"), mock.patch(
                "app.llm.requests.post", side_effect=[requests.Timeout(), resp(200, OK)]):
            self.assertEqual(llm.chat([], self.deadline), "hi")

    def test_default_chat_model_is_used_when_env_is_blank(self):
        with mock.patch.dict(os.environ, {"CHAT_MODEL": ""}), mock.patch(
                "app.llm.requests.post", return_value=resp(200, OK)) as p:
            llm.chat([], self.deadline)
            self.assertEqual(p.call_args.kwargs["json"]["model"], llm.DEFAULT_CHAT_MODEL)

    def test_expired_deadline_makes_no_request(self):
        with mock.patch("app.llm.requests.post") as p:
            with self.assertRaises(llm.LLMError):
                llm.chat([], time.monotonic() + 1)
            self.assertEqual(p.call_count, 0)

    def test_unexpected_response_shape_is_an_error(self):
        with mock.patch("app.llm.requests.post", return_value=resp(200, {"oops": 1})):
            with self.assertRaises(llm.LLMError):
                llm.chat([], self.deadline)


if __name__ == "__main__":
    unittest.main()
