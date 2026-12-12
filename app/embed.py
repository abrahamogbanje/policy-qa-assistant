import app.config  # noqa: F401  (loads .env before settings are read)

import hashlib
import json
import os
import time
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


def embed_passages(texts: list[str], batch: int = 16) -> np.ndarray:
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
    return np.array(_call([text], "query")[0], dtype=np.float32)
