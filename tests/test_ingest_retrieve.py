import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from app.ingest import load_chunks
from app.retrieve import Retriever

DOC = """> FICTIONAL DOCUMENT - banner line

# Sample Policy
**meta line**

## 1. First
Alpha text.

## 2. Second
- bullet **bold**
- another
"""


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        Path(self.tmp.name, "01_sample_policy.md").write_text(DOC, encoding="utf-8")
        Path(self.tmp.name, "notes.txt").write_text("ignored")
        self.chunks = load_chunks(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_chunk_per_section_and_only_md_files(self):
        self.assertEqual(len(self.chunks), 2)

    def test_metadata(self):
        c = self.chunks[1]
        self.assertEqual((c.doc_id, c.section, c.heading, c.doc_title),
                         ("01_sample_policy", "2", "Second", "Sample Policy"))

    def test_banner_and_meta_line_are_not_in_any_chunk(self):
        for c in self.chunks:
            self.assertNotIn("banner", c.text)
            self.assertNotIn("meta line", c.text)

    def test_body_is_untouched_so_quotes_can_be_checked(self):
        self.assertEqual(self.chunks[1].text, "- bullet **bold**\n- another")

    def test_embed_text_carries_title_and_heading(self):
        self.assertTrue(self.chunks[0].embed_text.startswith("Sample Policy - First"))


class RetrieveTests(unittest.TestCase):
    def test_returns_most_similar_chunk_first_with_k_limit(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "01_sample_policy.md").write_text(DOC, encoding="utf-8")
            with mock.patch("app.retrieve.embed_passages",
                            return_value=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)), \
                 mock.patch("app.retrieve.embed_query",
                            return_value=np.array([0.1, 0.9], dtype=np.float32)):
                r = Retriever(d)
                hits = r.search("anything", k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0].section, "2")
        self.assertGreater(hits[0][1], 0.9)


if __name__ == "__main__":
    unittest.main()
