import app.config  # noqa: F401
import json
import os
import urllib.request

base = os.environ.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
req = urllib.request.Request(
    f"{base}/models",
    headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    ids = sorted(m["id"] for m in json.load(r)["data"])
print("\n".join(ids))
