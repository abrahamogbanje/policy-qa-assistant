"""Deterministic checks on the model's output. The model is never trusted."""
import json
import re

REFUSAL_TEXT = "The policy documents do not contain information about this."


class InvalidOutput(ValueError):
    pass


_BULLET = re.compile(r"^\s*[-*]\s+", re.M)


def normalize(text: str) -> str:
    """Ignore markdown symbols and extra spaces, as the API contract says the grader does."""
    text = _BULLET.sub("", text)
    text = re.sub(r"[*#`]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_json(raw: str) -> dict:
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        raise InvalidOutput("reply contained no JSON object")
    try:
        obj = json.loads(s[start:end + 1], strict=False)
    except json.JSONDecodeError as e:
        raise InvalidOutput(f"reply was not valid JSON: {e}")
    if not isinstance(obj, dict):
        raise InvalidOutput("reply JSON was not an object")
    return obj


def validate(raw: str, chunks) -> dict:
    """Return {answered, answer, citations} or raise InvalidOutput."""
    obj = parse_json(raw)
    if not isinstance(obj.get("answered"), bool):
        raise InvalidOutput('"answered" must be true or false')
    if obj["answered"] is False:  # refusal: fixed text, no citations, no guesses
        return {"answered": False, "answer": REFUSAL_TEXT, "citations": []}

    answer = obj.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidOutput('"answer" must be a non-empty string when answered is true')
    cits = obj.get("citations")
    if not isinstance(cits, list) or not cits:
        raise InvalidOutput("answered=true requires at least one citation")

    source = {(c.doc_id, c.section): normalize(c.text) for c in chunks}
    clean = []
    for i, c in enumerate(cits):
        if not isinstance(c, dict):
            raise InvalidOutput(f"citation {i} is not an object")
        doc_id, section, quote = c.get("doc_id"), str(c.get("section")).strip(), c.get("quote")
        if not isinstance(doc_id, str) or not isinstance(quote, str):
            raise InvalidOutput(f"citation {i} needs string doc_id and quote")
        if (doc_id, section) not in source:
            raise InvalidOutput(f"citation {i}: {doc_id} section {section} was not among the excerpts")
        nq = normalize(quote)
        if len(nq) < 5:
            raise InvalidOutput(f"citation {i}: quote is too short")
        if nq not in source[(doc_id, section)]:
            raise InvalidOutput(f"citation {i}: quote does not appear word for word in {doc_id} section {section}")
        clean.append({"doc_id": doc_id, "section": section, "quote": quote.strip()})
    return {"answered": True, "answer": answer.strip(), "citations": clean}
