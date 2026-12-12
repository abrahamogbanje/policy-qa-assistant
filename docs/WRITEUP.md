# Company Policy Q&A Assistant: Write-up

Ogbanje Abraham · Talent Nation AI Engineering Internship, practical project · https://github.com/abrahamogbanje/policy-qa-assistant

## 1. Results at a glance

| Question set | Questions | Correct answers | Correct refusals | Failures |
|---|---|---|---|---|
| Official (given) | 15 | 12 | 3 | 0 |
| Extra (written by me) | 13 | 5 | 7 | 1 |

No wrong refusals, no missed refusals, and no citation failed validation in either final run. The single failure is extra question Q112, an expected refusal: the hosted API returned HTTP 429 five times, so the service returned HTTP 500. I do not know whether it would have refused correctly, and I count it as a failure. Latency per request: official mean 10.0 s, median 9.3 s, max 29.8 s; extra mean 8.7 s, max 26.7 s, against the 60 s limit. Chat model: `minimaxai/minimax-m3.1-flash`.

## 2. How it works

Ten fictional policy files become 48 chunks, one per numbered section, each keeping its document id and section number. A question is embedded and compared with every chunk by cosine similarity, and the top five go to the model. If even the best chunk scores below 0.30, the service refuses without calling the model. Otherwise the model must reply with JSON only, quoting exactly. My code then checks that every cited section was actually retrieved and every quote appears word for word in it. One corrective retry is allowed; a second failure is HTTP 500, never a fake refusal.

## 3. Decisions I would defend

- **Citations are checked in code, not trusted to the prompt.** A prompt is a request. A string match is a guarantee.
- **A failed request is never reported as a refusal.** Otherwise a provider outage would look like correct behaviour.
- **The score floor is a speed-up, not the safety.** The model and the validator make the real refusal decision.
- **Retries are bounded.** Only 429, 5xx and timeouts are retried, with backoff, `Retry-After` honoured and a 50 s chat budget, so the 60 s limit holds.
- **Sections as chunks.** They match the contract's citation unit, so no overlap was needed.
- **The model was chosen on evidence.** Mistral mostly timed out or returned HTTP 400. Nemotron-bolt was fastest but answered Q11 wrongly (said NGN 70,000 is above an NGN 80,000 limit) while my heuristic still marked it correct. Minimax was the only one that was both fast enough and correct.

## 4. What failed, and what I changed

| Observed | Change |
|---|---|
| First run: Q4 returned invalid JSON twice (HTTP 500); Q12 never stated the computed repayment of NGN 150,000 | Prompt now tells the model to apply the policy to the employee's own numbers and to write plain-text answers; invalid replies are logged |
| Comparison run: minimax Q7 failed with 429 after 3 attempts; Q12 returned no JSON | Retry limit raised to 5; output limit raised (I did not prove the output limit was the cause) |
| Embedding calls had no retry | Added the same bounded retry |
| `.env.example` named a chat model as the embedding model | Found in review and corrected; a fresh clone must start from the README |

All of these changes were made after I had seen results on the official questions. The official score is therefore not a held-out score, and I did not hard-code any answers. The extra questions are the fairer test, but there are only 13 and I wrote them.

## 5. Evaluation, honestly

- **Grading.** A heuristic labels each answer by expected facts and cited sections. The heuristic is wrong sometimes (the Nemotron Q11 case), so I read the answers against the policy text myself.
- **Validation limits.** The validator proves a quote is real, not that the answer is right. In Q12 the figure 150,000 appears in no quote; it is the model's arithmetic (50% of 300,000), correct here, and I checked it by hand. Nothing in code verifies calculations.
- **Score floor.** Six requests were refused by the floor, with top scores from 0.163 to 0.286. The highest is only 0.014 under the floor, and I never logged the scores of answerable questions, so the margin is unproven and 0.30 is not a tuned value.
- **Tests.** 37 unit tests, all with the model mocked, so they prove logic, not live behaviour.
- **Variance.** Each question was run once; temperature 0 does not guarantee identical output.

## 6. Known limitations and next steps

Limitations: retrieval is embeddings only (no keyword search); a rule split across two sections can be missed; a rate-limit burst can still return HTTP 500; the 50 s budget covers the chat call, while embedding retries have their own timeouts and are not counted in it; tested on Python 3.14.4 only.

Next, in order: (1) log retrieval scores for every question and set the floor from the gap between answerable and unanswerable questions; (2) put the embedding retries under the same time budget; (3) add keyword search and check whether it fixes any miss; (4) grow a held-out question set and run each question several times; (5) verify numbers in answers against the quotes.

Reproduce: `python -m unittest`, then start the service and run `python -m scripts.evaluate`. Every result file is in the repo.
