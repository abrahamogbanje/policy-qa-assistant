#!/usr/bin/env bash
# Runs the official 15 + the extra 9 questions against several chat models, one at a time.
# Starts and stops the server itself. Needs the venv active and a valid .env.
set -uo pipefail
[ -d .git ] || { echo "run from the project root" >&2; exit 1; }
MODELS=("nvidia/nemotron-3.5-bolt-e4b" "mistralai/mistral-large-4-1t-a52b" "minimaxai/minimax-m3.1-flash")
mkdir -p eval
pkill -f "app.main" 2>/dev/null; sleep 1
for m in "${MODELS[@]}"; do
  tag=$(echo "$m" | tr '/.-' '___')
  echo "=== $m ==="
  CHAT_MODEL="$m" python -m app.main > "eval/server_$tag.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 40); do curl -sf localhost:8000/health >/dev/null && break; sleep 1; done
  if ! curl -sf localhost:8000/health >/dev/null; then
    echo "server did not start; see eval/server_$tag.log"; kill $pid 2>/dev/null; continue
  fi
  python -m scripts.evaluate > /dev/null
  cp results.csv "eval/official_${tag}_results.csv"
  cp results_detail.csv "eval/official_${tag}_results_detail.csv"
  QUESTIONS=data/extra_questions.csv OUT_PREFIX="eval/extra_${tag}_" python -m scripts.evaluate > /dev/null
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 1
  echo "done: $m"
done

python - << 'EOF' | tee eval/summary.txt
import csv, glob, collections
SHOW = {"10", "11", "12", "104", "105", "106", "107", "108", "109"}
for f in sorted(glob.glob("eval/*_results.csv")):
    if "_run" in f or "/run" in f:
        continue
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    det = list(csv.DictReader(open(f.replace("_results.csv", "_results_detail.csv"), encoding="utf-8")))
    counts = collections.Counter(r["outcome"] for r in rows)
    lat = max(float(d["latency_s"]) for d in det)
    print(f"\n## {f}\n{dict(counts)}  max latency {lat}s")
    for r in rows:
        if r["id"] in SHOW or r["outcome"] not in ("correct", "correct_refusal"):
            print(f"  Q{r['id']} [{r['outcome']}] {r['answer'][:260]}")
EOF
