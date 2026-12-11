"""Find which models your key can actually call. Prints statuses only, never the key."""
import app.config  # noqa: F401
import json
import os
import time

import requests

BASE = os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
KEY = os.environ.get("NVIDIA_API_KEY")
if not KEY:
    raise SystemExit("NVIDIA_API_KEY is not set (put it in .env)")
H = {"Authorization": f"Bearer {KEY}"}

EMBED = [
    "nvidia/llama-3.2-nv-embedqa-1b-v1",
    "nvidia/nv-embedqa-mistral-7b-v2",
    "nvidia/nemotron-3.5-embed-1b",
    "nvidia/nemotron-3.5-embed-8b",
    "nvidia/embed-qa-4",
    "snowflake/arctic-embed-l",
]
CHAT = [
    "google/gemma-3-12b-it",
    "mistralai/mistral-large-4-1t-a52b",
    "z-ai/glm-5.3-flash",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "minimaxai/minimax-m3.1-flash",
    "nvidia/nemotron-3.5-bolt-e4b",
]
VARIANTS = [  # extra fields some embedding models require or reject
    {"input_type": "query", "truncate": "END", "encoding_format": "float"},
    {"input_type": "query", "encoding_format": "float"},
    {"encoding_format": "float"},
]


def short(resp):
    return resp.text.replace("\n", " ")[:140]


print("== EMBEDDINGS ==")
for m in EMBED:
    outcome = None
    for i, extra in enumerate(VARIANTS):
        try:
            r = requests.post(f"{BASE}/embeddings", headers=H, timeout=30,
                              json={"model": m, "input": ["paternity leave"], **extra})
        except requests.RequestException as e:
            outcome = f"network error: {type(e).__name__}"
            break
        if r.ok:
            dim = len(r.json()["data"][0]["embedding"])
            outcome = f"OK dim={dim} variant={i} fields={sorted(extra)}"
            break
        outcome = f"{r.status_code} {short(r)}"
    print(f"{m}\n    {outcome}")

print("\n== CHAT (latency + JSON test) ==")
PROMPT = 'Reply with exactly this JSON and nothing else: {"ok": true}'
for m in CHAT:
    t = time.time()
    try:
        r = requests.post(f"{BASE}/chat/completions", headers=H, timeout=45, json={
            "model": m, "temperature": 0, "max_tokens": 100,
            "messages": [{"role": "user", "content": PROMPT}]})
    except requests.RequestException as e:
        print(f"{m}\n    network error: {type(e).__name__}")
        continue
    dt = time.time() - t
    if not r.ok:
        print(f"{m}\n    {r.status_code} {short(r)}")
        continue
    text = (r.json()["choices"][0]["message"].get("content") or "").strip()
    try:
        json.loads(text.removeprefix("```json").removesuffix("```").strip())
        valid = "valid JSON"
    except ValueError:
        valid = "NOT clean JSON"
    print(f"{m}\n    OK {dt:.1f}s  {valid}  reply={text[:60]!r}")
