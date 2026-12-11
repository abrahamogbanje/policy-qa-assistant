import unittest

from fastapi.testclient import TestClient

from app import main
from app.llm import LLMError
from app.validate import InvalidOutput


class FakeAssistant:
    def __init__(self, result=None, exc=None):
        self.result, self.exc = result, exc

    def ask(self, q):
        if self.exc:
            raise self.exc
        return {"question": q, **self.result}


ANSWER = {"answered": True, "answer": "10 days.",
          "citations": [{"doc_id": "08_parental_leave_policy", "section": "2", "quote": "10 working days"}]}


class ApiTests(unittest.TestCase):
    def setUp(self):
        # no `with`: the startup hook (which calls the embeddings API) is not run
        self.client = TestClient(main.app)
        main.state["assistant"] = FakeAssistant(ANSWER)

    def tearDown(self):
        main.state.clear()

    def post(self, payload):
        return self.client.post("/ask", json=payload)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual((r.status_code, r.json()), (200, {"status": "ok"}))

    def test_ask_ok_matches_contract_shape(self):
        r = self.post({"question": "paternity?"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(set(r.json()), {"question", "answered", "answer", "citations"})
        self.assertEqual(r.json()["question"], "paternity?")

    def test_bad_input_returns_422_with_error_body(self):
        for payload in ({}, {"question": ""}, {"question": "   "}, {"question": None},
                        {"question": "x" * 1001}):
            r = self.post(payload)
            self.assertEqual(r.status_code, 422, payload)
            self.assertIn("error", r.json())

    def test_1000_characters_is_allowed(self):
        self.assertEqual(self.post({"question": "x" * 1000}).status_code, 200)

    def test_provider_failure_is_500_not_a_fake_refusal(self):
        for exc in (LLMError("provider down"), InvalidOutput("bad"), RuntimeError("boom")):
            main.state["assistant"] = FakeAssistant(exc=exc)
            r = self.post({"question": "q"})
            self.assertEqual(r.status_code, 500)
            self.assertIn("error", r.json())
            self.assertNotIn("answered", r.json())


if __name__ == "__main__":
    unittest.main()
