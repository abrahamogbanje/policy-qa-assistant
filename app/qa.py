"""The pipeline: retrieve -> (score floor) -> LLM -> validate -> one retry -> result."""
import os
import logging
import time

from app.llm import chat
from app.validate import REFUSAL_TEXT, InvalidOutput, validate

log = logging.getLogger("uvicorn.error")

TOP_K = int(os.environ.get("TOP_K") or 5)
MIN_SCORE = float(os.environ.get("MIN_SCORE") or 0.30)  # cheap pre-filter only
TIME_BUDGET = 50.0  # seconds; the contract allows 60 per request

SYSTEM_PROMPT = """You are the policy assistant for Kestrel Nova Ltd. Answer the employee's question using ONLY the policy excerpts provided. Never use outside knowledge and never guess.

Rules:
1. If the excerpts do not contain the information needed, set "answered" to false.
2. If the question has several parts, answer every part the excerpts cover. If a part is not covered, say which part in the answer.
3. Apply the policy to the employee's own facts: if they give an amount, date or length of time, say explicitly whether it is within a limit, above a threshold or inside a deadline. If they ask how much they owe or receive, calculate the final figure from numbers in the excerpts and state it. Do not sound more certain than the excerpt: if the excerpt says someone else decides, say so.
4. Every fact in your answer, including every number, date and condition, must be backed by a citation. Each citation "quote" must be copied EXACTLY, character for character, from ONE excerpt (one sentence or bullet). Add one citation for each sentence or bullet your answer relies on. Never paraphrase inside a quote. If part of your answer is not backed by a quote, delete that part.
5. Use the doc_id and section number from the excerpt header. Cite every document you rely on, and only those.
6. The "answer" must be plain sentences for an employee. Never put quotation marks, square brackets, document ids or section numbers inside the answer text; sources belong only in "citations".
7. Reply with ONLY a JSON object, no markdown fences, in this shape:
{"answered": true, "answer": "...", "citations": [{"doc_id": "...", "section": "...", "quote": "..."}]}
When answered is false, use "answer": "" and "citations": []."""


def build_messages(question: str, chunks) -> list[dict]:
    blocks = [f"[doc_id: {c.doc_id} | section: {c.section} | heading: {c.heading}]\n{c.text}"
              for c in chunks]
    user = "Policy excerpts:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


class Assistant:
    def __init__(self, retriever, llm=chat):
        self.retriever, self.llm = retriever, llm

    def ask(self, question: str) -> dict:
        deadline = time.monotonic() + TIME_BUDGET
        hits = self.retriever.search(question, TOP_K)
        if not hits or hits[0][1] < MIN_SCORE:  # nothing even loosely relevant
            log.info("score-floor refusal (top score %.3f), model not called", hits[0][1] if hits else 0.0)
            return {"question": question, "answered": False,
                    "answer": REFUSAL_TEXT, "citations": []}
        chunks = [c for c, _ in hits]
        messages = build_messages(question, chunks)
        last_error = None
        for _ in range(2):  # first try + ONE controlled retry
            raw = self.llm(messages, deadline)
            try:
                return {"question": question, **validate(raw, chunks)}
            except InvalidOutput as e:
                last_error = e
                log.warning("invalid model output (%s): %r", e, (raw or "")[:600])
                messages = messages + [
                    {"role": "assistant", "content": raw or ""},
                    {"role": "user", "content":
                        f"Your reply was invalid: {e}. Reply again with ONLY the corrected "
                        "JSON object. Quotes must be copied exactly from the excerpts."}]
        raise InvalidOutput(f"model output failed validation twice: {last_error}")
