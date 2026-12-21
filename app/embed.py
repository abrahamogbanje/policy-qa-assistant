import app.config  # noqa: F401  (loads .env before settings are read)

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests

BASE = os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
MODEL = os.environ.get("EMBED_MODEL") or "nvidia/nemotron-3.5-embed-1b"
CACHE = Path(".cache/embeddings.json")


RETRYABLE = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5


def _call(texts: list[str], input_type: str) -> list[list[float]]:
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY is not set (put it in .env)")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = None
        try:
            r = requests.post(
                f"{BASE}/embeddings",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": MODEL, "input": texts, "input_type": input_type,
                      "encoding_format": "float", "truncate": "END"},
                timeout=30,
            )
        except (requests.Timeout, requests.ConnectionError) as e:
            problem = f"network problem ({type(e).__name__})"
        else:
            if r.ok:
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                return [d["embedding"] for d in data]
            if r.status_code not in RETRYABLE:  # 400/401/403/404: retrying cannot help
                raise RuntimeError(f"Embeddings API error {r.status_code}: {r.text[:300]}")
            problem = f"Embeddings API error {r.status_code}"
            try:
                wait = min(float(r.headers.get("Retry-After", "")), 10.0)
            except ValueError:
                pass
        if attempt == MAX_ATTEMPTS:
            raise RuntimeError(f"{problem}; gave up after {attempt} attempts")
        time.sleep(wait if wait is not None else min(2 ** attempt, 8))


# --- Offline fallback: EMBED_MODEL=local-tfidf (no API, no downloads) -----------------
# Lexical TF-IDF vectors. Weaker than a neural embedding model (matches words, not
# meaning), so the score floor (MIN_SCORE) must be re-calibrated when it is used.
_STOP = set("a an and are as at be by for from has have how i if in is it of on or that the "
            "to was what when where which who will with you your my me do does can".split())
_vocab: dict[str, int] = {}
_idf: np.ndarray | None = None


def _tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


def _tfidf(text: str) -> np.ndarray:
    v = np.zeros(len(_vocab), dtype=np.float32)
    for w, c in Counter(_tokens(text)).items():
        if w in _vocab:
            v[_vocab[w]] = (1 + math.log(c)) * _idf[_vocab[w]]
    return v


def _local_passages(texts: list[str]) -> np.ndarray:
    global _idf
    docs = [set(_tokens(t)) for t in texts]
    _vocab.clear()
    for d in docs:
        for w in d:
            _vocab.setdefault(w, len(_vocab))
    df = np.zeros(len(_vocab))
    for d in docs:
        for w in d:
            df[_vocab[w]] += 1
    _idf = (np.log((1 + len(texts)) / (1 + df)) + 1).astype(np.float32)
    return np.array([_tfidf(t) for t in texts], dtype=np.float32)


def embed_passages(texts: list[str], batch: int = 16) -> np.ndarray:
    if MODEL == "local-tfidf":
        return _local_passages(texts)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    keys = [hashlib.sha256(f"{MODEL}|{t}".encode()).hexdigest() for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    for s in range(0, len(missing), batch):
        idx = missing[s:s + batch]
        for i, vec in zip(idx, _call([texts[i] for i in idx], "passage")):
            cache[keys[i]] = vec
    if missing:
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    return np.array([cache[k] for k in keys], dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    if MODEL == "local-tfidf":
        q = _tfidf(text)
        return q if q.any() else np.full(len(_vocab), 1e-6, dtype=np.float32)
    return np.array(_call([text], "query")[0], dtype=np.float32)
