# Company Policy Q&A Assistant (RAG with citations)

Answers employee questions using ONLY the 10 fictional policy documents in `policies/`.
Every answer carries citations (`doc_id`, `section`, exact `quote`); if the documents do not
cover the question, the service refuses. The policy documents are fictional, so they are
included in this public repo. See `API_CONTRACT.md` for the exact API.

## Demo

[Watch the 2-minute walkthrough](https://drive.google.com/file/d/1i1hez8q-SW40IlO64rRpBxUn-ZOs8_m7/view?usp=drivesdk)

## Run it

Needs Python 3.11+ and an NVIDIA API key (see "Getting an NVIDIA API key" below).

```bash
# Linux / macOS / WSL
python3 -m venv .venv && source .venv/bin/activate
# Windows (PowerShell): python -m venv .venv ; .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

Now open `.env` in any editor (`nano .env`, `notepad .env` or VS Code) and paste your key
right after `NVIDIA_API_KEY=` on the same line, with no spaces or quotes. Save, then start the service:

```bash
python -m app.main            # serves on http://localhost:8000
```

Common start-up errors:
- `NVIDIA_API_KEY is not set`: `.env` is missing, empty, or you are not in the repo folder.
- `401 Unauthorized ... Invalid JWT`: the key was pasted incorrectly (space, line break or partial) or was revoked. Re-paste it on one line, or create a new key. Also run `unset NVIDIA_API_KEY` if you exported an old one.
- `404` on a model: your key may not have access to that model. Run `python -m scripts.probe_models`, then set `CHAT_MODEL` and `EMBED_MODEL` in `.env`.

## Try it

Leave the service running in the first terminal. Open a **second terminal**
(in VS Code: Terminal, New Terminal, or the + button), go to the repo folder, and run:

```bash
curl localhost:8000/health
```
Checks that the service is up. Expected reply: `{"status":"ok"}`.

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}' | python3 -m json.tool --no-ensure-ascii
```
Sends one question. The reply is JSON with `answered`, `answer` and `citations`. 
The output is compact JSON and can be formatted with ` | python -m json.tool` added at the end of the command.
(`curl` sends a web request; `-X POST` is the method, `-H` sets the content type,
`-d` is the question.) On Windows, run these in WSL or Git Bash.

No terminal needed: open http://localhost:8000/docs in a browser, expand `POST /ask`,
click "Try it out", and edit the question.

Environment variables: `NVIDIA_API_KEY` (required, never commit it), `NVIDIA_BASE_URL`,
`CHAT_MODEL`, `EMBED_MODEL`, `PORT` (default 8000), `POLICIES_DIR`, `TOP_K` (5), `MIN_SCORE` (0.30).
Embeddings are cached in `.cache/` (git-ignored); the first start calls the embeddings API.

### Getting an NVIDIA API key

The service calls NVIDIA's hosted OpenAI-compatible API, so it needs a key.
Create one at https://build.nvidia.com (sign in, open your API keys page),
then put it in `.env` as `NVIDIA_API_KEY=...`. Never commit it.
Account verification or model access can vary; if startup returns a 404,
run `python3 -m scripts.probe_models` and set `CHAT_MODEL` / `EMBED_MODEL`
to models your key can call.

## How it works

1. **Ingest** (`app/ingest.py`): one chunk per `## N. Heading` section, keeping doc id, title, section number.
2. **Retrieve** (`app/retrieve.py`, `app/embed.py`): embed chunks once, in memory; cosine similarity for the top 5.
3. **Score floor** (`app/qa.py`): if the best score is below 0.30 the service refuses without calling the model. This is only a cheap pre-filter; the model makes the real "is it answered" decision.
4. **Generate** (`app/llm.py`): strict JSON-only prompt, temperature 0. Retries 429/5xx/timeouts with backoff, honours `Retry-After`, stays inside a 50 s budget.
5. **Validate** (`app/validate.py`): code checks the JSON shape, that each cited doc/section was actually retrieved, and that each quote appears word for word in that section (markdown and extra spaces ignored). A refusal is forced to the fixed text with no citations. One corrective retry, then HTTP 500 (never a fake refusal).

Errors: 422 for a missing/empty/too-long question, 500 for provider or validation failure.

## Tests

```bash
python3 -m unittest            # 37 tests, mocked, offline (last run: 37 passed)
```
These test the logic with the model mocked. They do not prove the live model behaves well.

Live evaluation (needs the server running and a key):
```bash
python3 -m scripts.evaluate                                                  # official 15 -> results.csv
QUESTIONS=data/extra_questions.csv OUT_PREFIX=eval/final_extra_ python -m scripts.evaluate
```
`outcome` in the CSV comes from a heuristic (expected facts + sections); I re-read every answered row against the policy text, and the heuristic grade matched my reading.

## Results

Chat model used: `minimaxai/minimax-m3.1-flash`.

**Official 15 questions (`results.csv`):** 12 correct, 3 correct refusals (Q13-Q15), 0 failures.

**Extra held-out questions (`eval/final_extra_results.csv`, 13 questions):**
5 correct, 7 correct refusals, 1 failure (Q112: model API returned 429 five times, so the service returned HTTP 500).

**Model comparison** (`eval/model_comparison/summary.txt`, official 15 + the first 9 extra questions; 4 near-miss refusal questions (Q110-Q113) were added afterwards, per the git history):
- minimax-m3.1-flash: in the comparison run, 10 correct, 3 correct refusals, 2 failures (Q7: HTTP 429 after only 3 retry attempts, an older setting; Q12: reply contained no JSON). `results.csv` above is the later final run.
- nemotron-3.5-bolt-e4b: fastest, but gave wrong answers (e.g. Q11 said 70,000 is above the 80,000 limit; its heuristic grade of "correct" was wrong).
- mistral-large-4-1t-a52b: failed almost everything with read timeouts and HTTP 400 in my tests.

## Score-floor evidence (MIN_SCORE = 0.30)

Server logs from the model-comparison run (logs are git-ignored, so recorded here) show 6 requests refused by the floor
without calling the model, with top retrieval scores 0.163, 0.177, 0.197, 0.207, 0.219 and 0.286. The scores were identical
for all three chat models because retrieval does not depend on the chat model. The highest, 0.286, is only 0.014 below the floor.
That run had 7 expected refusals (3 official + 4 extra) but 6 floor refusals, so one refusal was decided by the model.

Not measured: the top scores of the answerable questions were not logged, so I have not shown that a gap exists between
answerable and unanswerable questions. The 0.30 value is therefore unproven margin, not a tuned threshold.
`python3 -m scripts.retrieval_check` prints the top score per official question and can be used to check this.

## Write-up

A 2-page write-up covering results, failures, changes made after seeing results, and limitations: [`docs/WRITEUP.md`](docs/WRITEUP.md) ([PDF](docs/Policy-QA-Writeup.pdf)).

## Retrieval check

`scripts/retrieval_check.py` was run during development; its commit message records 12/12 gold sections in the top 5
(gold sections are my own reading of the policies). I did not re-run it for this README.

<!-- auto:risks -->
## Known risks and troubleshooting

- **Latency.** In the committed official run (`eval/final_official_results_detail.csv`) the mean was 10.0 s and the maximum 29.8 s per request, against the contract's 60 s limit. The service stops waiting at 50 s and returns HTTP 500, so a slow or rate-limited moment can fail a request.
- **Rate limits.** The hosted API can return HTTP 429. Chat and embedding calls retry up to 5 times with backoff (2, 4, 8, 8 s) and honour `Retry-After`; after that the service returns HTTP 500.
- **Model access differs by account.** Some models the API lists returned 404 for my key. If startup fails with a 404, run `python -m scripts.probe_models` to see which models your key can call, then set `CHAT_MODEL` and `EMBED_MODEL` in `.env`. Defaults: `minimaxai/minimax-m3.1-flash` and `nvidia/nemotron-3.5-embed-1b`.
- **Python version.** Developed and tested on Python 3.14.4. Python 3.11 to 3.13 untested.
- **First start.** Embeddings are cached in `.cache/` (git-ignored), so the first start calls the embeddings API for the 48 chunks.
- **Helper scripts.** `scripts/run_eval_matrix.sh` (model comparison) and `scripts/run_final.sh` (final run) were used to produce the files in `eval/`; run them from the repo root.
<!-- /auto:risks -->

## Known limitations

- Citation validation proves a quote is real, not that the answer is correct or complete.
- I picked the chat model after seeing results on the official questions, so the official score is not a held-out score; the extra questions are the fairer check, and they are small.
- Embedding calls retry rate limits and server errors (5 attempts); a persistent failure still stops startup.
- Rate limits (429) from the hosted API can still cause an occasional 500 (seen once in the final extra run).
- Retrieval is embeddings only (no keyword search); chunks are whole sections.
- Final answers vary slightly between runs even at temperature 0.
