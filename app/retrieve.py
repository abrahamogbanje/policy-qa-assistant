import numpy as np

from app.embed import embed_passages, embed_query
from app.ingest import Chunk, load_chunks


class Retriever:
    def __init__(self, policy_dir: str = "policies"):
        self.chunks: list[Chunk] = load_chunks(policy_dir)
        m = embed_passages([c.embed_text for c in self.chunks])
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)

    def search(self, question: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = embed_query(question)
        scores = self.matrix @ (q / np.linalg.norm(q))  # cosine similarity
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]
