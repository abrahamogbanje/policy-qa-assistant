import os
import unittest
from unittest import mock

import requests

from app import embed


def resp(code, body=None, headers=None):
    r = mock.Mock()
    r.ok, r.status_code, r.text = code < 400, code, "err"
    r.headers = headers or {}
    r.json.return_value = body or {}
    return r


OK = {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]}


class EmbedRetryTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"})
        p.start()
        self.addCleanup(p.stop)

    def test_results_come_back_in_input_order(self):
        with mock.patch("app.embed.requests.post", return_value=resp(200, OK)):
            self.assertEqual(embed._call(["a", "b"], "passage"), [[1.0, 0.0], [0.0, 1.0]])

    def test_429_is_retried_and_retry_after_is_honoured(self):
        with mock.patch("app.embed.time.sleep") as sl, mock.patch(
                "app.embed.requests.post", side_effect=[resp(429, headers={"Retry-After": "3"}), resp(200, OK)]):
            self.assertEqual(len(embed._call(["a", "b"], "query")), 2)
            self.assertEqual(sl.call_args[0][0], 3.0)

    def test_5xx_gives_up_after_max_attempts(self):
        with mock.patch("app.embed.time.sleep"), mock.patch(
                "app.embed.requests.post", side_effect=[resp(503)] * embed.MAX_ATTEMPTS) as p:
            with self.assertRaises(RuntimeError):
                embed._call(["a"], "query")
            self.assertEqual(p.call_count, embed.MAX_ATTEMPTS)

    def test_404_is_never_retried(self):
        with mock.patch("app.embed.requests.post", side_effect=[resp(404)]) as p:
            with self.assertRaises(RuntimeError):
                embed._call(["a"], "query")
            self.assertEqual(p.call_count, 1)

    def test_timeout_is_retried(self):
        with mock.patch("app.embed.time.sleep"), mock.patch(
                "app.embed.requests.post", side_effect=[requests.Timeout(), resp(200, OK)]):
            self.assertEqual(len(embed._call(["a", "b"], "query")), 2)

    def test_missing_key_raises(self):
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
            with self.assertRaises(RuntimeError):
                embed._call(["a"], "query")


if __name__ == "__main__":
    unittest.main()
