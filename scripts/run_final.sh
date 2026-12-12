#!/usr/bin/env bash
# Starts the server with the model from .env, runs official + extra questions, stops it.
set -uo pipefail
[ -d .git ] || { echo "run from the project root" >&2; exit 1; }
mkdir -p eval
pkill -f "app.main" 2>/dev/null; sleep 1
python -m app.main > eval/server_final.log 2>&1 &
pid=$!
for _ in $(seq 1 40); do curl -sf localhost:8000/health >/dev/null && break; sleep 1; done
curl -sf localhost:8000/health >/dev/null || { echo "server did not start; see eval/server_final.log"; kill $pid 2>/dev/null; exit 1; }
echo "model in use: $(grep -m1 '^CHAT_MODEL=' .env)"
echo "=== OFFICIAL 15 ==="; python -m scripts.evaluate
echo; echo "=== EXTRA ==="; QUESTIONS=data/extra_questions.csv OUT_PREFIX=eval/final_extra_ python -m scripts.evaluate
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo; echo "=== server warnings (invalid replies / floor refusals) ==="
grep -E "invalid model output|score-floor" eval/server_final.log | cut -c1-400 || true
