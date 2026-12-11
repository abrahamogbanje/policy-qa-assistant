import app.config  # noqa: F401  (loads .env before settings are read)

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import requests

BASE = os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
MODEL = os.environ.get("EMBED_MODEL") or "nvidia/nemotron-3.5-embed-1b"
CACHE = Path(".cache/embeddings.json")


def _call(texts: list[str], input_type: str) -> list[list[float]]:
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("NVIDIA_API_KEY is not set (put it in .env)")
    r = requests.post(
        f"{BASE}/embeddings",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": MODEL, "input": texts, "input_type": input_type,
              "encoding_format": "float", "truncate": "END"},
        timeout=30,
    )
    if not r.ok:
        # show the server's message, never the request headers (they hold the key)
        raise RuntimeError(f"Embeddings API error {r.status_code}: {r.text[:300]}")
    data = sorted(r.json()["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in data]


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
