"""Chat call with bounded retries. Retries only what can succeed on a second try."""
import app.config  # noqa: F401

import os
import time

import requests

DEFAULT_CHAT_MODEL = "minimaxai/minimax-m3.1-flash"
RETRYABLE = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5


class LLMError(RuntimeError):
    pass


def chat(messages: list[dict], deadline: float) -> str:
    """deadline is a time.monotonic() value; we never wait or retry past it."""
    base = os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
    model = os.environ.get("CHAT_MODEL") or DEFAULT_CHAT_MODEL
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise LLMError("NVIDIA_API_KEY is not set")
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining < 3:
            raise LLMError("time budget exhausted before the model answered")
        wait = None
        try:
            r = requests.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": messages,
                      "temperature": 0, "max_tokens": 1500},
                timeout=min(30, remaining),
            )
        except (requests.Timeout, requests.ConnectionError) as e:
            problem = f"network problem ({type(e).__name__})"
        else:
            if r.ok:
                try:
                    return r.json()["choices"][0]["message"].get("content") or ""
                except (KeyError, IndexError, ValueError):
                    raise LLMError("model API returned an unexpected response shape")
            if r.status_code not in RETRYABLE:  # 400/401/403/404: retrying cannot help
                raise LLMError(f"model API error {r.status_code}: {r.text[:200]}")
            problem = f"model API error {r.status_code}"
            try:
                wait = min(float(r.headers.get("Retry-After", "")), 10.0)
            except ValueError:
                pass
        attempt += 1
        if attempt >= MAX_ATTEMPTS:
            raise LLMError(f"{problem}; gave up after {attempt} attempts")
        delay = wait if wait is not None else min(2 ** attempt, 8)  # 2s, 4s
        if time.monotonic() + delay >= deadline:
            raise LLMError(f"{problem}; no time left to retry")
        time.sleep(delay)
